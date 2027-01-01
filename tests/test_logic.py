"""不需要 AI 模型就能執行的邏輯測試：python -m unittest discover tests"""

import json
import os
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sop_vision.config import ConfigError, ModelSettings, Station, load_config, samples_folder  # noqa: E402
from sop_vision.label_batch import (  # noqa: E402
    SURE, UNCONFIRMED, LabelBatch, LabelError, cvat_label, image_name, to_yolo_row,
)  # fmt: skip
from sop_vision.label_import import import_labels  # noqa: E402
from sop_vision.operator_lock import (  # noqa: E402
    AMBIGUOUS, CONFIRMING, EMPTY, HOLDING, LOCKED, OperatorLock, point_in_polygon,
)  # fmt: skip
from sop_vision.perception import PersonPerception  # noqa: E402
from sop_vision.person import KEYPOINT_NAMES, Person, locate_foot  # noqa: E402
from sop_vision.pose_dataset import check_dataset  # noqa: E402
from sop_vision.prelabel import PoseChangeFilter, to_labelled  # noqa: E402
from sop_vision.video import FrameSampler  # noqa: E402
from sop_vision.worker import run_station  # noqa: E402

SQUARE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def person(track_id, x=100.0, in_zone=True):
    return Person((x - 50, 0, x + 50, 400), 0.9, track_id, foot=(x, 400.0), in_zone=in_zone)


class ConfigTest(unittest.TestCase):
    PATH = ROOT / "config/stations.yaml"

    def test_only_selected_station_needs_its_variable(self):
        with mock.patch.dict(os.environ, {"STATION_1_SOURCE": "videos/a.mp4"}, clear=True):
            _, stations = load_config(self.PATH, ["station_1"])
            self.assertEqual([s.id for s in stations], ["station_1"])
            self.assertFalse(stations[0].is_live)
            with self.assertRaisesRegex(ConfigError, "STATION_2_SOURCE"):
                load_config(self.PATH)

    def test_live_sources(self):
        for source, live in (("rtsp://user:p@ss@host/1", True), ("0", True), (r"F:\a.mp4", False)):
            with mock.patch.dict(os.environ, {"STATION_1_SOURCE": source}, clear=True):
                self.assertEqual(load_config(self.PATH, ["station_1"])[1][0].is_live, live)

    def test_unknown_station(self):
        with self.assertRaisesRegex(ConfigError, "nope"):
            load_config(self.PATH, ["nope"])

    def test_samples_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "storage.yaml"
            self.assertEqual(samples_folder(path), Path(__file__).resolve().parent.parent / "labeling")
            path.write_text("samples: F:/factory-sop-samples", encoding="utf-8")
            self.assertEqual(samples_folder(path), Path("F:/factory-sop-samples"))
            for text in ("samples:", "samples: 5", "samples: F:", 'samples: "F:\\資料"', "F:/x"):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text), self.assertRaisesRegex(ConfigError, "storage.yaml"):
                    samples_folder(path)


class GeometryTest(unittest.TestCase):
    def test_polygon(self):
        slanted = ((0.2, 0.4), (0.8, 0.4), (1.0, 1.0), (0.0, 1.0))
        self.assertTrue(point_in_polygon(0.5, 0.7, slanted))
        self.assertTrue(point_in_polygon(0.05, 0.95, slanted))
        self.assertFalse(point_in_polygon(0.05, 0.5, slanted))
        self.assertFalse(point_in_polygon(0.5, 0.3, slanted))

    def test_foot_prefers_toe_then_ankle_then_box(self):
        points = np.zeros((21, 3))
        points[15], points[16] = (100, 380, 0.9), (200, 380, 0.9)
        points[19] = (90, 400, 0.9)
        someone = Person((50, 0, 250, 410), 0.9, keypoints=points)
        locate_foot(someone, 0.5)
        self.assertEqual((someone.foot, someone.foot_from), ((145.0, 390.0), "keypoints"))
        points[:, 2] = 0.1
        locate_foot(someone, 0.5)
        self.assertEqual((someone.foot, someone.foot_from), ((150.0, 410), "box"))

    def test_foot_with_official_17_points(self):
        points = np.zeros((17, 3))
        points[16] = (200, 380, 0.9)
        someone = Person((50, 0, 250, 410), 0.9, keypoints=points)
        locate_foot(someone, 0.5)
        self.assertEqual(someone.foot, (200.0, 380.0))


class OperatorLockTest(unittest.TestCase):
    def setUp(self):
        self.lock = OperatorLock(confirm_seconds=1.0, hold_seconds=2.0)

    def lock_operator(self):
        self.lock.update(0.0, [person(1)])
        self.assertEqual(self.lock.update(1.0, [person(1)]), LOCKED)

    def test_confirms_before_locking(self):
        self.assertEqual(self.lock.update(0.0, []), EMPTY)
        self.assertEqual(self.lock.update(0.5, [person(1)]), CONFIRMING)
        self.assertEqual(self.lock.update(1.5, [person(1)]), LOCKED)
        self.assertEqual(self.lock.operator_id, 1)

    def test_passer_by_does_not_take_over(self):
        self.lock_operator()
        self.assertEqual(self.lock.update(1.5, [person(1), person(2, 300)]), LOCKED)
        self.assertEqual(self.lock.update(2.0, [person(2, 120)]), HOLDING)  # 作業員被擋住，路人剛好走到附近
        self.assertEqual(self.lock.operator_id, 1)
        self.assertEqual(self.lock.update(2.5, [person(1), person(2, 120)]), LOCKED)
        self.assertEqual(self.lock.operator_id, 1)

    def test_new_id_at_same_place_is_the_same_person(self):
        self.lock_operator()
        self.assertEqual(self.lock.update(1.1, [person(7, 110)]), LOCKED)
        self.assertEqual(self.lock.operator_id, 7)

    def test_new_id_far_away_waits_for_hold(self):
        self.lock_operator()
        self.assertEqual(self.lock.update(1.1, [person(7, 900)]), HOLDING)
        self.assertEqual(self.lock.update(3.2, [person(7, 900)]), LOCKED)
        self.assertEqual(self.lock.operator_id, 7)

    def test_operator_outside_zone_is_released(self):
        self.lock_operator()
        self.assertEqual(self.lock.update(2.0, [person(1, in_zone=False)]), HOLDING)
        self.assertEqual(self.lock.update(3.5, [person(1, in_zone=False)]), EMPTY)
        self.assertIsNone(self.lock.operator_id)

    def test_two_people_are_ambiguous(self):
        both = [person(1), person(2, 500)]
        self.lock.update(0.0, both)
        self.assertEqual(self.lock.update(1.0, both), AMBIGUOUS)
        self.assertIsNone(self.lock.operator_id)

    def test_being_detected_one_frame_earlier_does_not_win(self):
        both = [person(1), person(2, 500)]
        self.lock.update(0.0, [person(1)])
        self.lock.update(0.1, both)
        self.assertEqual(self.lock.update(1.0, both), CONFIRMING)
        self.assertEqual(self.lock.update(1.1, both), AMBIGUOUS)
        self.assertEqual(self.lock.update(1.2, [person(1)]), LOCKED)  # 另一人離開後就能確定


class SamplerTest(unittest.TestCase):
    def count(self, source_fps, target_fps, seconds=10):
        sampler = FrameSampler(target_fps)
        return sum(sampler.accept(i / source_fps) for i in range(int(source_fps * seconds)))

    def test_rates(self):
        for source, target, expected in ((30, 15, 150), (25, 15, 150), (15, 15, 150), (10, 15, 100)):
            self.assertAlmostEqual(self.count(source, target), expected, delta=2)

    def test_recovers_after_gap(self):
        sampler = FrameSampler(10)
        self.assertTrue(sampler.accept(0.0))
        self.assertTrue(sampler.accept(5.0))
        self.assertFalse(sampler.accept(5.03))  # 中斷後不會一口氣補抽


class FakeArray:
    """模仿 torch.Tensor 用到的方法。"""

    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def int(self):
        return self

    def numpy(self):
        return self.values

    def tolist(self):
        return self.values.tolist()


class FakeBoxes:
    def __init__(self, ids):
        self.xyxy, self.conf = FakeArray([[10.0, 0.0, 90.0, 200.0]]), FakeArray([0.8])
        self.id = None if ids is None else FakeArray(ids)

    def __len__(self):
        return 1


def fake_perception(mode, task, keypoints=None, ids=None):
    """用假的 YOLO 類別建立 PersonPerception，並回傳假模型以便檢查呼叫參數。"""
    model = mock.Mock(task=task)
    result = types.SimpleNamespace(boxes=FakeBoxes(ids), keypoints=types.SimpleNamespace(data=FakeArray(keypoints)))
    model.predict.return_value = model.track.return_value = [result]
    with mock.patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=lambda weights: model)}):
        return PersonPerception(mode, ModelSettings()), model


class PerceptionTest(unittest.TestCase):
    def test_detect_has_no_track_id(self):
        perception, model = fake_perception("detect", "detect")
        people = perception.process(np.zeros((200, 100, 3), np.uint8), 0.1)
        self.assertIsNone(people[0].track_id)
        model.track.assert_not_called()

    def test_pose_returns_id_and_keypoints(self):
        perception, model = fake_perception("pose", "pose", np.ones((1, 21, 3)), [5])
        people = perception.process(np.zeros((200, 100, 3), np.uint8), 0.1)
        self.assertEqual((people[0].track_id, people[0].keypoints.shape), (5, (21, 3)))
        self.assertTrue(model.track.call_args.kwargs["persist"])

    def test_tracker_gets_real_frame_interval(self):
        perception, model = fake_perception("track", "detect", ids=[1])
        perception.process(np.zeros((200, 100, 3), np.uint8), 0.2)
        predictor = types.SimpleNamespace(dataset=types.SimpleNamespace())
        model.add_callback.call_args.args[1](predictor)
        self.assertAlmostEqual(predictor.dataset.fps, 5.0)

    def test_wrong_model_or_keypoint_count(self):
        with self.assertRaises(ConfigError):
            fake_perception("pose", "detect")
        perception, _ = fake_perception("pose", "pose", np.ones((1, 5, 3)), [1])
        with self.assertRaisesRegex(ConfigError, "17 或 21"):
            perception.process(np.zeros((200, 100, 3), np.uint8), 0.1)


class WorkerTest(unittest.TestCase):
    def test_writes_header_and_one_line_per_frame(self):
        station = Station("s1", "測試", "a.mp4", SQUARE, process_fps=10)
        frames = [(i / 10, np.zeros((200, 100, 3), np.uint8)) for i in range(30)]
        perception, _ = fake_perception("pose", "pose", np.ones((1, 17, 3)), [3])
        with tempfile.TemporaryDirectory() as folder:
            path = run_station(station, perception, frames, Path(folder), max_seconds=2.0)
            header, *lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual((header["type"], header["frame_size"]), ("header", [100, 200]))
        self.assertEqual(len(lines), 21)  # 0.0～2.0 秒
        self.assertEqual((lines[0]["status"], lines[-1]["status"]), (CONFIRMING, LOCKED))
        self.assertEqual(lines[-1]["operator_id"], 3)
        self.assertEqual(len(lines[-1]["persons"][0]["keypoints"]), 17)


class PoseDatasetTest(unittest.TestCase):
    def build(self, folder, row):
        text = (ROOT / "config/pose21.yaml").read_text(encoding="utf-8")
        for split in ("train", "val"):
            (folder / "images" / split).mkdir(parents=True)
            (folder / "labels" / split).mkdir(parents=True)
            (folder / "images" / split / "a.jpg").touch()
            (folder / "labels" / split / "a.txt").write_text(row, encoding="utf-8")
        config = folder / "data.yaml"
        config.write_text(text.replace("datasets/factory-pose", folder.as_posix()), encoding="utf-8")
        return check_dataset(config)

    def test_valid_and_invalid_rows(self):
        good = " ".join(["0", "0.5", "0.5", "0.2", "0.8"] + ["0.5", "0.5", "2"] * 21)
        seventeen = " ".join(["0", "0.5", "0.5", "0.2", "0.8"] + ["0.5", "0.5", "2"] * 17)
        for row, expected in ((good, []), (seventeen, ["應該是 68 個"]), (good.replace("0 0.5", "3 0.5", 1), ["類別"])):
            with tempfile.TemporaryDirectory() as folder:
                report = self.build(Path(folder), row)
                self.assertEqual(len(report.problems), 2 * len(expected), report.problems)
                for text in expected:
                    self.assertIn(text, report.problems[0])
                self.assertEqual(report.people, {"train": 1, "val": 1})


def pose_person(x=100.0, count=17, conf=0.9):
    """身高 400 像素的人，關節點散布在人框內。"""
    keypoints = np.zeros((count, 3))
    keypoints[:, 0] = x + np.linspace(-30, 30, count)
    keypoints[:, 1] = np.linspace(40, 380, count)
    keypoints[:, 2] = conf
    return Person((x - 50, 10, x + 50, 410), 0.9, keypoints=keypoints)


class PrelabelTest(unittest.TestCase):
    def test_extra_points_are_estimated_and_unconfirmed(self):
        someone = pose_person()
        someone.keypoints[7], someone.keypoints[9] = (100, 100, 0.9), (100, 200, 0.9)  # 左手肘、左手腕
        someone.keypoints[15], someone.keypoints[16] = (90, 380, 0.9), (110, 380, 0.2)
        points = to_labelled(someone, 640, 480, 0.5).points
        self.assertEqual(points[17].tolist(), [100, 235, UNCONFIRMED])
        self.assertEqual(points[19].tolist(), [90, 396, UNCONFIRMED])
        self.assertEqual((points[15, 2], points[16, 2]), (SURE, UNCONFIRMED))

    def test_21_point_model_is_used_as_is_and_clipped(self):
        someone = pose_person(count=21)
        someone.keypoints[20, :2] = (700, 500)
        points = to_labelled(someone, 640, 480, 0.5).points
        self.assertEqual(points[20].tolist(), [640, 480, SURE])

    def test_similar_poses_are_skipped(self):
        changes = PoseChangeFilter(0.03)
        self.assertTrue(changes.accept([pose_person(100)]))
        self.assertFalse(changes.accept([pose_person(105)]))  # 5 像素，約身高 1%
        self.assertTrue(changes.accept([pose_person(200)]))
        self.assertFalse(changes.accept([pose_person(102)]))  # 回到第一個姿勢
        self.assertTrue(changes.accept([pose_person(100), pose_person(300)]))

    def test_cvat_skeleton_definition(self):
        label = cvat_label()
        self.assertEqual([sub["name"] for sub in label["sublabels"]], list(KEYPOINT_NAMES))
        root = ElementTree.fromstring(f"<svg>{label['svg']}</svg>")
        nodes = {c.get("data-node-id"): c.get("data-label-name") for c in root.iter("circle")}
        self.assertEqual(list(nodes.values()), list(KEYPOINT_NAMES))
        for line in root.iter("line"):
            self.assertLessEqual({line.get("data-node-from"), line.get("data-node-to")}, set(nodes))


class LabelImportTest(unittest.TestCase):
    """模仿 CVAT 的匯出方式：人框只包住關節點、沒有標註的圖不產生 txt。"""

    SIZE = (640, 480)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.batch = LabelBatch.open(self.root, "b01", create=True)
        self.batch.images_dir.mkdir(parents=True)
        self.batch.clips = [{"id": code, "person": code} for code in ("op1", "op2")]
        self.stems = [image_name("station_1", code, "c1", 1.5) for code in ("op1", "op2")]
        for stem in self.stems:
            (self.batch.images_dir / f"{stem}.jpg").write_bytes(b"jpg")
            self.batch.add_image(stem, *self.SIZE, [to_labelled(pose_person(), *self.SIZE, 0.5)])
        self.batch.save()
        self.people = {stem: self.batch.people(stem) for stem in self.stems}
        for (person,) in self.people.values():
            person.points[17, :2] += 12  # 左手掌拖到正確位置

    def run_import(self, val=("op2",)):
        export = self.root / "export.zip"
        with zipfile.ZipFile(export, "w") as archive:
            archive.writestr("data.yaml", "path: .\ntrain: train.txt\nkpt_shape: [21, 3]\nnames: {0: person}\n")
            archive.writestr("train.txt", "".join(f"images/train/{stem}.jpg\n" for stem in self.people))
            for stem, people in self.people.items():
                for person in people:
                    used = person.points[person.points[:, 2] > 0, :2]
                    person.box = (*used.min(axis=0), *used.max(axis=0))
                rows = [to_yolo_row(person, *self.SIZE) for person in people]
                if rows:
                    archive.writestr(f"labels/train/{stem}.txt", "\n".join(rows))
        return import_labels(self.batch, export, self.root / "data", set(val))

    def label(self, split, stem):
        text = (self.root / "data/labels" / split / f"{stem}.txt").read_text(encoding="utf-8")
        return [np.array(line.split(), float) for line in text.splitlines()]

    def test_untouched_guesses_are_dropped_and_box_is_restored(self):
        points = self.people[self.stems[0]][0].points
        points[18, 2] = SURE  # 右手掌位置剛好正確，只取消「遮住」
        report = self.run_import()
        row = self.label("train", self.stems[0])[0]
        saved = row[5:].reshape(21, 3)
        self.assertEqual(saved[17:, 2].tolist(), [1, 2, 0, 0])
        self.assertEqual(saved[19].tolist(), [0, 0, 0])
        self.assertTrue((saved[:17, 2] == 2).all())
        np.testing.assert_allclose(row[1:5] * [640, 480, 640, 480], [100, 210, 100, 400], atol=0.01)
        self.assertEqual(report.unconfirmed, {"left_toe": 2, "right_toe": 2, "right_palm": 1})
        self.assertEqual(report.images, {"train": 1, "val": 1})

    def test_added_person_gets_a_wider_box(self):
        added = to_labelled(pose_person(400, count=21), *self.SIZE, 0.5)
        self.people[self.stems[0]].append(added)
        report = self.run_import()
        self.assertEqual((report.added_people, report.people), (1, 3))
        _, box = (row[1:5] * [640, 480, 640, 480] for row in self.label("train", self.stems[0]))
        self.assertGreater(box[3], 340)
        self.assertGreater(box[2], 60)

    def test_person_without_confirmed_points_keeps_the_box(self):
        stem = self.stems[0]
        unsure = to_labelled(pose_person(400, conf=0.1), *self.SIZE, 0.5)
        self.batch.add_image(stem, *self.SIZE, [*self.batch.people(stem), unsure])
        self.people[stem].append(unsure)
        report = self.run_import()
        self.assertEqual((report.box_only, report.people), ([stem], 3))
        row = self.label("train", stem)[1]
        self.assertFalse(row[5:].any())
        np.testing.assert_allclose(row[1:5] * [640, 480, 640, 480], [400, 210, 100, 400], atol=0.01)

    def test_unreviewed_image_is_skipped(self):
        self.people[self.stems[0]] = self.batch.people(self.stems[0])
        report = self.run_import()
        self.assertEqual((report.unreviewed, report.images), ([self.stems[0]], {"val": 1}))

    def test_image_that_lost_its_people_is_not_used_as_background(self):
        self.people[self.stems[0]] = []
        report = self.run_import()
        self.assertEqual(report.emptied, [self.stems[0]])
        self.assertFalse((self.root / "data/images/train" / f"{self.stems[0]}.jpg").exists())

    def test_image_without_people_becomes_background(self):
        self.batch.add_image(self.stems[0], *self.SIZE, [])
        self.people[self.stems[0]] = []
        self.assertEqual(self.run_import().emptied, [])
        self.assertEqual(self.label("train", self.stems[0]), [])

    def test_points_outside_the_image_are_dropped(self):
        self.people[self.stems[0]][0].points[15, :2] = (-20, 380)
        self.assertEqual(self.run_import().outside, 1)
        self.assertEqual(self.label("train", self.stems[0])[0][5 + 15 * 3 + 2], 0)

    def test_wrong_keypoint_order_is_rejected_before_writing(self):
        for people in self.people.values():
            people[0].points = people[0].points[::-1].copy()
        with self.assertRaisesRegex(LabelError, "順序"):
            self.run_import()
        self.assertFalse((self.root / "data").exists())

    def test_same_person_in_train_and_val_is_rejected(self):
        self.run_import()
        with self.assertRaisesRegex(LabelError, "op1, op2"):
            self.run_import(val=("op1",))
        with self.assertRaisesRegex(LabelError, "op9"):
            self.run_import(val=("op9",))


if __name__ == "__main__":
    unittest.main()

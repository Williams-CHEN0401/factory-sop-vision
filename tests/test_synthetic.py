"""合成工廠背景的骨架樣本。分割模型是假的，圖片是畫出來的。"""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from make_synthetic import generate
from sop_vision.auto_dataset import build, held_out
from sop_vision.cutout import (
    MAX_VEHICLE, PERSON, VEHICLES, Cutout, Perspective, cut_batch, cut_person, fit_perspective, worth_cutting,
)  # fmt: skip
from sop_vision.label_batch import SURE, UNCONFIRMED, LabelBatch, LabelError, LabelledPerson
from sop_vision.pose_dataset import check_dataset
from sop_vision.prelabel import encode_jpeg
from sop_vision.synthesis import Scene, _hide, compose, read_scene

RED, GREY = (40, 40, 220), (120, 120, 120)


def standing(x=300.0, foot=500.0, height=300.0) -> LabelledPerson:
    """站直的人。關節點都在身體的中線上，腳踝在人框底部上方。"""
    points = np.zeros((21, 3))
    points[:, 0], points[:, 1], points[:, 2] = x, np.linspace(foot - height * 0.95, foot - 10, 21), UNCONFIRMED
    points[:17, 2] = SURE
    points[[15, 16], 1] = foot - 12
    return LabelledPerson((x - 50, foot - height, x + 50, foot), points)


def picture(*people: LabelledPerson) -> np.ndarray:
    image = np.full((720, 1280, 3), GREY, np.uint8)
    for person in people:
        x1, y1, x2, y2 = map(int, person.box)
        image[y1:y2, x1:x2] = RED
    return image


class FakeCutter:
    """把紅色的範圍當成人；vehicle 是另外回報的車子（左、上、右、下佔整張圖的比例）。"""

    def __init__(self, vehicle=None):
        self.vehicle, self.calls = vehicle, 0

    def find(self, image):
        self.calls += 1
        mask = image[:, :, 2] > 180
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        found = [(PERSON, np.array([columns[0], rows[0], columns[-1] + 1, rows[-1] + 1], float), mask)]
        if self.vehicle:
            size = np.array([image.shape[1], image.shape[0]] * 2)
            found.append((VEHICLES[1], np.array(self.vehicle) * size, np.zeros_like(mask)))
        return found


class PerspectiveTest(unittest.TestCase):
    def test_bent_people_do_not_disturb_the_result(self):
        feet = np.linspace(0.3, 0.9, 30)
        heights = 0.3 * feet + 0.06
        heights[::5] *= 0.6  # 有人蹲下
        view = fit_perspective(feet, heights)
        self.assertAlmostEqual(view.height(0.5), 0.21, delta=0.005)
        self.assertAlmostEqual(view.view(0.5), 0.7, delta=0.03)

    def test_impossible_to_tell(self):
        self.assertIsNone(fit_perspective(np.array([0.5, 0.51, 0.52]), np.array([0.2, 0.2, 0.2])))  # 都站在同一排
        self.assertIsNone(fit_perspective(np.array([0.2, 0.5, 0.8]), np.array([0.4, 0.3, 0.2])))  # 越近越小，不合理


class CutTest(unittest.TestCase):
    def test_only_whole_people_standing_alone(self):
        good = standing()
        self.assertTrue(worth_cutting([good], 0, [1280, 720]))
        hidden_foot = standing()
        hidden_foot.points[15, 2] = UNCONFIRMED
        for name, people in {
            "太小": [standing(height=150)], "腳看不到": [hidden_foot], "貼著邊緣": [standing(x=52)], "有人重疊": [good, standing(x=340)],
        }.items():  # fmt: skip
            with self.subTest(name):
                self.assertFalse(worth_cutting(people, 0, [1280, 720]))

    def test_points_follow_the_cut(self):
        person = standing()
        cut, moved = cut_person(picture(person), person, FakeCutter())
        x1, y1, x2, y2 = map(int, moved.box)
        self.assertEqual((cut[y1 + 5, x1 + 5, 3], cut[y1 - 5, x1 - 5, 3]), (255, 0))  # 人是不透明的，背景是透明的
        np.testing.assert_allclose(person.points[:, :2] - moved.points[:, :2], np.tile(np.subtract(person.box[:2], moved.box[:2]), (21, 1)))

    def test_riders_and_bad_cuts_are_dropped(self):
        person = standing()
        self.assertIsNone(cut_person(picture(person), person, FakeCutter(vehicle=(0, 0.5, 1, 1))))
        self.assertGreater(0.5, MAX_VEHICLE)
        self.assertIsNotNone(cut_person(picture(person), person, FakeCutter(vehicle=(0, 0, 0.1, 1))))  # 車子停在旁邊
        half = picture(person)
        half[350:] = GREY  # 下半身沒有剪到
        self.assertIsNone(cut_person(half, person, FakeCutter()))


class SceneTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "工位一"
        self.folder.mkdir()

    def photo(self, name, *people):
        (self.folder / name).write_bytes(encode_jpeg(picture(*people)))

    def read(self):
        def process(image, interval):
            if image[:, :, 2].max() < 180:
                return []
            rows, columns = np.flatnonzero((image[:, :, 2] > 180).any(axis=1)), np.flatnonzero((image[:, :, 2] > 180).any(axis=0))
            person = standing((columns[0] + columns[-1]) / 2, rows[-1], rows[-1] - rows[0])
            return [SimpleNamespace(box=person.box, keypoints=np.column_stack([person.points[:17, :2], np.ones(17)]))]

        return read_scene(self.folder, SimpleNamespace(process=process), 0.5)

    def test_photos_are_sorted_by_whether_someone_is_there(self):
        self.photo("空景.jpg")
        for index, (x, foot, height) in enumerate([(300, 400, 200), (900, 500, 250), (600, 600, 300)]):
            self.photo(f"站位{index}.JPG", standing(x, foot, height))
        scene = self.read()
        self.assertEqual([path.name for path in scene.photos], ["空景.jpg"])
        self.assertAlmostEqual(scene.perspective.height(500 / 720) * 720, 250, delta=5)
        rng = random.Random(1)
        for x, y in (scene.spot(rng) for _ in range(200)):
            self.assertTrue(300 / 1280 - 0.01 <= x <= 900 / 1280 + 0.01 and 400 / 720 - 0.01 <= y <= 600 / 720 + 0.01)

    def test_messages_say_what_is_missing(self):
        self.photo("站位.jpg", standing())
        with self.assertRaisesRegex(LabelError, "沒有空景"):
            self.read()
        self.photo("空景.jpg")
        with self.assertRaisesRegex(LabelError, "只找到 1 個"):
            self.read()
        (self.folder / "IMG_1.HEIC").write_bytes(b"x")
        with self.assertRaisesRegex(LabelError, "轉成 JPG"):
            self.read()


class ComposeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def batch(self, clips=10):
        batch = LabelBatch.open(self.root, "daily_20261231", create=True)
        batch.images_dir.mkdir(parents=True)
        for clip in range(clips):
            stem, person = f"cam1__cam1__clip{clip:04d}__00000000", standing(foot=400 + clip * 20, height=230 + clip * 10)
            (batch.images_dir / f"{stem}.jpg").write_bytes(encode_jpeg(picture(person)))
            batch.add_image(stem, 1280, 720, [person])
            batch.clips.append({"id": f"clip{clip:04d}", "file": "a.mp4", "station": "cam1", "person": "cam1", "images": 1, "labeler": "yolo26x-pose"})
        batch.save()
        return batch

    def scene(self):
        photo = self.root / "empty.jpg"
        photo.write_bytes(encode_jpeg(picture()))
        return Scene("工位一", [photo], np.array([[0.2, 0.6], [0.8, 0.6], [0.5, 0.9]]), Perspective(0.3, 0.06))

    def cut(self, batch, cutter, skip=frozenset()):
        return cut_batch(batch, self.root / "cutouts" / batch.folder.name, cutter, set(skip), lambda text: None)

    def test_finished_clips_are_not_cut_again(self):
        batch, cutter = self.batch(), FakeCutter()
        people = self.cut(batch, cutter, held_out(batch))
        self.assertEqual((len(people), cutter.calls), (9, 9))  # 留作驗證的那一段沒有剪
        self.assertEqual((len(self.cut(batch, cutter, held_out(batch))), cutter.calls), (9, 9))

    def test_labels_match_the_picture(self):
        people, scene, rng = self.cut(self.batch(), FakeCutter()), self.scene(), random.Random(3)
        for _ in range(20):
            image, labels = compose(scene, picture(), people, rng)
            self.assertTrue(labels)
            for person in labels:
                sure = person.points[person.points[:, 2] == SURE].astype(int)
                self.assertTrue((image[sure[:, 1], sure[:, 0], 2] > image[sure[:, 1], sure[:, 0], 0] + 60).all())  # 每個關節點都在紅色的人身上
                if (person.points[:17, 2] == SURE).all():
                    height, foot = person.box[3] - person.box[1], person.box[3] / 720
                    self.assertAlmostEqual(height / (scene.perspective.height(foot) * 720), 1, delta=0.08)

    def test_points_behind_someone_are_not_answers(self):
        person, size = standing(), (720, 1280)
        body, front = np.zeros(size, bool), np.zeros(size, bool)
        body[200:500, 250:350], front[350:600, 200:400] = True, True
        hidden, seen = _hide(person, body, front)
        self.assertEqual(hidden.box, (250, 200, 350, 350))
        self.assertTrue((hidden.points[hidden.points[:, 1] >= 350, 2] == UNCONFIRMED).all())
        self.assertTrue((hidden.points[:5, 2] == SURE).all())
        self.assertEqual(seen.sum(), 150 * 100)
        self.assertEqual(person.points[15, 2], SURE)  # 原本的資料不變

    def test_generated_pictures_are_only_used_for_training(self):
        batch = self.batch()
        people, target = self.cut(batch, FakeCutter(), held_out(batch)), LabelBatch(self.root / "synth_20261231")
        for _ in range(2):  # 重新生成時，不留下上次的圖片
            generate(target, [self.scene()], people, 20, "yolo26x-pose", lambda text: None)
            self.assertEqual(len(list(target.images_dir.iterdir())), 20)
        self.assertEqual(sum(not entry["people"] for entry in target.images.values()), 1)  # 空景原樣放一張
        for pattern, count in (("synth_*", 20), ("", 0)):
            report = build(self.root, self.root / "corrected", self.root / "auto", "yolo26s-pose.pt", "daily_*", pattern)
            self.assertEqual((report.synthetic, report.images["train"], report.images["val"]), (count, 9 + count, 1))
            self.assertEqual(check_dataset(report.data).problems, [])


if __name__ == "__main__":
    unittest.main()

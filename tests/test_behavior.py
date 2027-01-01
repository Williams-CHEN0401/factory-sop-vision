"""行為分析的邏輯測試，不需要骨架模型和影片：python -m unittest discover tests"""

import io
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from behavior.features import FPS, Features, pick_operator  # noqa: E402
from behavior.segmenter import BehaviorModel, Example, decode, evaluate, fit, split_groups, train  # noqa: E402
from behavior.sop import FAIL, OTHER, PASS, REVIEW, UNKNOWN, Segment, SopError, check, parse_steps  # noqa: E402
from behavior.store import NotFound, StoreError, Workspace  # noqa: E402
from sop_vision.person import Person  # noqa: E402

STEPS = [
    {"id": "a", "name": "剝線", "min_seconds": 2, "max_seconds": 10},
    {"id": "b", "name": "壓接", "swap_group": "A"},
    {"id": "c", "name": "鎖固", "swap_group": "A"},
    {"id": "d", "name": "測試"},
    {"id": "e", "name": "拍照", "optional": True},
    {"id": "x", "name": "徒手拔線", "kind": "abnormal"},
]


def timeline(*parts, seconds=5.0):
    """'abc' 或 [('a', 3), 'b'] → 前後相接的片段。"""
    segments, now = [], 0.0
    for part in parts:
        step, length = part if isinstance(part, tuple) else (part, seconds)
        segments.append(Segment(now, now + length, step))
        now += length
    return segments


class SopTest(unittest.TestCase):
    def check(self, *parts):
        verdict, findings = check(parse_steps(STEPS), timeline(*parts))
        return verdict, [(finding.kind, finding.step) for finding in findings]

    def test_correct_sequences(self):
        for order in ("abcde", "acbde", "abcd"):  # 可對調、可省略
            self.assertEqual(self.check(*order), (PASS, []), order)

    def test_gap_between_steps_is_not_a_step(self):
        self.assertEqual(self.check("a", OTHER, "a", "b", "c", "d"), (PASS, []))

    def test_missing_step(self):
        self.assertEqual(self.check(*"abd"), (FAIL, [("missing", "c")]))

    def test_only_the_misplaced_step_is_reported(self):
        self.assertEqual(self.check(*"bcad"), (FAIL, [("order", "a")]))
        self.assertEqual(self.check(*"dabc"), (FAIL, [("order", "d")]))

    def test_repeated_step_needs_review(self):
        self.assertEqual(self.check(*"abcbd"), (REVIEW, [("repeated", "b")]))

    def test_durations(self):
        self.assertEqual(self.check(("a", 1), *"bcd"), (REVIEW, [("too_short", "a")]))
        self.assertEqual(self.check(("a", 11), *"bcd"), (REVIEW, [("too_long", "a")]))

    def test_abnormal_and_unknown(self):
        self.assertEqual(self.check(*"abxcd"), (FAIL, [("abnormal", "x")]))
        self.assertEqual(self.check("a", (UNKNOWN, 3), *"bcd"), (REVIEW, [("unknown", UNKNOWN)]))
        self.assertEqual(self.check("a", (UNKNOWN, 1), *"bcd"), (PASS, []))

    def test_unclear_part_means_a_missing_step_is_not_certain(self):
        self.assertEqual(self.check("a", (UNKNOWN, 5), *"cd"), (REVIEW, [("unknown", UNKNOWN), ("missing", "b")]))

    def test_bad_definitions(self):
        for change, message in (
            ({"name": " "}, "名稱"), ({"id": "../a"}, "代號"), ({"min_seconds": 20}, "最短"), ({"max_seconds": "nan"}, "秒數"),
            ({"id": "b"}, "重複"),
        ):  # fmt: skip
            with self.assertRaisesRegex(SopError, message):
                parse_steps([{**STEPS[0], **change}, *STEPS[1:]])


class OperatorPickTest(unittest.TestCase):
    @staticmethod
    def person(x, height=300):
        return Person((x, 100, x + height / 3, 100 + height), 0.9, None, foot=(x, 100 + height))

    def test_stays_with_the_main_person(self):
        """路人短暫走近、畫面上比較大，也不會換人；偵測中斷後接得回來。"""
        worker = [self.person(200 + index) for index in range(20)]
        people = [[person] for person in worker]
        for index in range(8, 11):
            people[index] = [self.person(700, 500), worker[index]]
        people[15] = []
        chosen = pick_operator(people)
        self.assertEqual(chosen[8:11], [1, 1, 1])
        self.assertIsNone(chosen[15])
        self.assertEqual(chosen[16:], [0] * 4)

    def test_nobody(self):
        self.assertEqual(pick_operator([[], []]), [None, None])


def make_features(segments, rng, signature="v1"):
    """每個步驟對應一種特徵，加上雜訊。"""
    times = np.arange(0, segments[-1].end, 1 / FPS)
    patterns = np.random.default_rng(1).normal(0, 1, (6, 16))
    codes = [next("abcdx".find(s.step) + 1 if s.step else 0 for s in segments if s.start <= t < s.end) for t in times]
    values = (patterns[codes] + rng.normal(0, 0.3, (len(times), 16))).astype(np.float32)
    keypoints = np.zeros((len(times), 17, 3), np.float32)
    return Features(times, values[:, :6], values[:, 6:12], values[:, 12:], keypoints, signature)


class SegmenterTest(unittest.TestCase):
    CLASSES = [OTHER, "a", "b", "c", "d"]

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.rng = rng
        cls.examples = []
        for number in range(4):
            parts = [(step, float(rng.uniform(3, 7))) for step in "abcd"]
            parts.insert(number % 3 + 1, (OTHER, 2.0))
            segments = timeline(*parts)
            features = make_features(segments, rng)
            cls.examples.append(Example(features, [s for s in segments if s.step], f"op{number % 2}"))

    def test_wrong_order_is_reported_as_it_happened(self):
        """訓練影片全部是正確順序，模型仍然要照實回報做錯的順序。"""
        shuffled = make_features(timeline(*"acdb"), self.rng)
        for architecture in ("tcn", "lstm"):
            model = fit(architecture, self.examples, self.CLASSES, steps=150)
            found = [segment.step for segment in model.predict(shuffled)]
            self.assertEqual(found, list("acdb"), architecture)

    def test_new_person_with_shifted_features(self):
        """沒看過的人，所有特徵整體偏移很多，仍然要認得出步驟。"""
        shifted = make_features(timeline(*"abcd"), self.rng)
        for part in (shifted.pose, shifted.scene, shifted.hands):
            part += 20
        model = fit("tcn", self.examples, self.CLASSES, steps=150)
        self.assertEqual([segment.step for segment in model.predict(shifted)], list("abcd"))

    def test_training_report_and_saved_model(self):
        progress = []
        model, report = train(self.examples, list("abcd"), "m1", progress.append, steps=60)
        self.assertAlmostEqual(progress[-1], 1.0)
        self.assertEqual((report["groups"], report["evaluation"]["total"]), (2, 16))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            model.save(path)
            again = BehaviorModel.load(path)
        features = self.examples[0].features
        self.assertEqual(model.predict(features), again.predict(features))
        features = Features(**{**vars(features), "signature": "other"})
        with self.assertRaises(ValueError):
            again.predict(features)

    def test_single_person_cannot_be_evaluated(self):
        single = [Example(example.features, example.segments, "op1") for example in self.examples]
        self.assertEqual(split_groups(single), [])
        self.assertIsNone(train(single, list("abcd"), "m", lambda value: None, steps=5)[1]["evaluation"])

    def test_people_are_never_split_across_folds(self):
        examples = [Example(None, [], f"op{n % 7}") for n in range(20)]
        folds = split_groups(examples)
        self.assertEqual(len(folds), 5)
        self.assertEqual(sum(len(fold) for fold in folds), 7)

    def test_decode_ignores_flicker_and_marks_uncertain_parts(self):
        chances = np.full((60, 3), 0.05)
        chances[:30, 1] = 0.9
        chances[12] = [0.05, 0.3, 0.65]  # 一個點的誤判
        chances[30:] = [0.26, 0.3, 0.44]
        segments = decode(np.log(chances), np.arange(60) / FPS, [OTHER, "a", "b"])
        self.assertEqual([segment.step for segment in segments][:1], ["a"])
        self.assertEqual(segments[-1].step, UNKNOWN)
        self.assertEqual((segments[0].start, segments[-1].end), (0.0, 12.0))

    def test_evaluation_counts(self):
        truth = timeline("a", "b", "c")
        predicted = [Segment(0, 5, "a"), Segment(5, 10, "c"), Segment(10, 15, "c")]
        result = evaluate([(truth, predicted)], ["a", "b", "c"])
        self.assertEqual((result["total"], result["found"], result["extra"]), (3, 2, 1))
        self.assertEqual(result["steps"][1]["confused"], ["c"])


class StoreTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.workspace = Workspace(Path(folder.name))
        self.project = self.workspace.create("弱電組裝")
        self.project.save_steps(STEPS)

    def add(self, name="影片 1.MP4", content=b"abc", size=None):
        return self.project.add_video(name, "op1", io.BytesIO(content), len(content) if size is None else size)

    def test_projects_are_separate(self):
        self.workspace.create("客戶工廠")
        self.assertEqual([project.data["name"] for project in self.workspace.projects()], ["弱電組裝", "客戶工廠"])
        with self.assertRaisesRegex(StoreError, "已經有"):
            self.workspace.create(" 弱電組裝 ")
        for bad in ("..", "../../x", "abcd"):
            with self.assertRaises(NotFound):
                self.workspace.project(bad)

    def test_interrupted_upload_leaves_nothing(self):
        with self.assertRaisesRegex(StoreError, "中斷"):
            self.add(size=10)
        self.assertEqual(list((self.project.folder / "videos").iterdir()), [])

    def test_file_name_never_becomes_a_path(self):
        video = self.add("../../../evil.mp4")
        self.assertEqual((video.info["title"], video.source.name), ("evil.mp4", "source.mp4"))
        with self.assertRaisesRegex(StoreError, "不支援"):
            self.add("a.exe")

    def test_labels(self):
        video, steps = self.add(), self.project.steps
        video.update(duration=20.0)
        good = [{"start": 5, "end": 9, "step": "b"}, {"start": 0, "end": 5.02, "step": "a"}]
        video.save_labels({"segments": good, "done": True}, steps)
        self.assertEqual([(s.start, s.end, s.step) for s in video.segments], [(0.0, 5.02, "a"), (5.02, 9.0, "b")])
        for bad in (
            [{"start": 0, "end": 5, "step": "a"}, {"start": 3, "end": 9, "step": "b"}],
            [{"start": 0, "end": "inf", "step": "a"}], [{"start": "nan", "end": 3, "step": "a"}],
            [{"start": 0, "end": 40, "step": "a"}], [{"start": 0, "end": 5, "step": "zz"}], [{"start": 0}], "x",
        ):  # fmt: skip
            with self.assertRaises(StoreError):
                video.save_labels({"segments": bad}, steps)
        with self.assertRaises(StoreError):
            video.save_labels({"segments": [], "done": True}, steps)

    def test_step_in_use_cannot_be_removed_but_can_be_renamed(self):
        self.add().save_labels({"segments": [{"start": 0, "end": 5, "step": "a"}]}, self.project.steps)
        with self.assertRaisesRegex(SopError, "剝線"):
            self.project.save_steps(STEPS[1:])
        self.project.save_steps([{**STEPS[0], "name": "剝除外被"}, *STEPS[2:]])
        self.assertEqual(self.project.steps[0].name, "剝除外被")

    def test_concurrent_updates_are_not_lost(self):
        video = self.add()
        threads = [threading.Thread(target=lambda n=n: video.update(**{f"k{n}": n})) for n in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertTrue(all(video.info[f"k{n}"] == n for n in range(20)))


if __name__ == "__main__":
    unittest.main()

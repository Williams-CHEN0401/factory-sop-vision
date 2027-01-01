"""每日取樣。NX 和模型是假的；只有剪短片時會用到真正的 ffmpeg。"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behavior import daily as daily_module
from behavior.bursts import WINDOW_SECONDS, Models, _by_window, cut_windows, extract_bursts, pick_keyframes, spread, thin
from behavior.daily import (
    DEFAULTS, DONE, MAX_TRIES, SPOT_TRIES, Daily, day_for, due_days, goal_for, next_moment, period_of, plan_clips,
    recent_period, share_out,
)  # fmt: skip
from behavior.server import DAILY_RUN, ROUTES, Handler, Server
from behavior.store import ERROR, QUEUED, NotFound, StoreError, Workspace
from sop_vision import secret
from sop_vision.auto_dataset import build, held_out, make_fix_batch
from sop_vision.config import ModelSettings
from sop_vision.label_batch import SURE, UNCONFIRMED, LabelBatch, LabelError, LabelledPerson
from sop_vision.nx import Camera, LoginRefused, NxClient, NxError
from sop_vision.person import Person
from sop_vision.pose_dataset import check_dataset
from sop_vision.prelabel import encode_jpeg
from sop_vision.synology import SynologyClient

WEDNESDAY = date(2026, 12, 30)


def at(hour: int, minute: int = 0, day: date = WEDNESDAY) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute)


def settings(**changes) -> dict:
    return DEFAULTS | {"enabled": True, "enabled_at": at(0, day=date(2026, 12, 1)).timestamp()} | changes


class ScheduleTest(unittest.TestCase):
    def test_day_shift(self):
        self.assertEqual(day_for(settings(), at(18, 30)), WEDNESDAY)
        self.assertEqual(day_for(settings(), at(2)), WEDNESDAY - timedelta(days=1))  # 半夜執行，取前一天的

    def test_night_shift_belongs_to_the_day_it_starts(self):
        night = settings(start="20:00", end="05:00")
        self.assertEqual(period_of(night, WEDNESDAY), (at(20), at(5, day=date(2026, 12, 31))))
        self.assertEqual(day_for(night, at(6)), WEDNESDAY - timedelta(days=1))

    def test_missed_days_are_caught_up_but_done_days_are_not(self):
        now = at(19)
        self.assertEqual([day.day for day in due_days(settings(), set(), now)], [28, 29, 30])  # 27 日是星期日
        self.assertEqual([day.day for day in due_days(settings(), {"daily_20261229"}, now)], [28, 30])
        self.assertEqual([day.day for day in due_days(settings(), set(), at(18))], [28, 29])  # 今天的時間還沒到

    def test_days_before_enabling_are_skipped(self):
        self.assertEqual(due_days(settings(enabled_at=at(18, 45).timestamp()), set(), at(19)), [])
        self.assertEqual(due_days(settings(enabled_at=at(9).timestamp()), set(), at(19)), [WEDNESDAY])

    def test_next_moment_skips_days_off(self):
        friday = date(2027, 1, 1)
        self.assertEqual(next_moment(settings(), at(9)), at(18, 30))
        self.assertEqual(next_moment(settings(), at(19, day=friday)), at(18, 30, date(2027, 1, 4)))
        early = settings(run_at="02:00")  # 星期五的錄影在星期六凌晨處理
        self.assertEqual(next_moment(early, at(3, day=friday)), at(2, day=date(2027, 1, 2)))

    def test_trial_uses_today_only_after_enough_time(self):
        self.assertEqual(recent_period(settings(), at(10)), (at(8), at(9, 59)))
        self.assertEqual(recent_period(settings(), at(20)), (at(8), at(17, 30)))
        yesterday = WEDNESDAY - timedelta(days=1)
        self.assertEqual(recent_period(settings(), at(8, 5)), (at(8, day=yesterday), at(17, 30, yesterday)))


class PlanTest(unittest.TestCase):
    PERIODS = [(0, 100), (500, 505), (1000, 1300)]

    def test_clips_stay_inside_recordings_and_spread_out(self):
        spots = plan_clips(self.PERIODS, 6, 20, random.Random("a"))
        self.assertEqual((len(spots), {len(spot) for spot in spots}), (6, {SPOT_TRIES}))
        for start in sum(spots, []):
            self.assertTrue(any(begin <= start and start + 20 <= finish for begin, finish in self.PERIODS), start)
        firsts = [spot[0] for spot in spots]
        self.assertEqual(firsts, sorted(firsts))
        self.assertEqual(spots, plan_clips(self.PERIODS, 6, 20, random.Random("a")))

    def test_short_or_missing_recordings(self):
        self.assertEqual(plan_clips([], 6, 20, random.Random(1)), [])
        self.assertEqual(plan_clips([(0, 19)], 6, 20, random.Random(1)), [])
        self.assertEqual(len(plan_clips([(0, 50)], 6, 20, random.Random(1))), 2)
        self.assertEqual(plan_clips([(5, 25)], 6, 20, random.Random(1)), [[5]])

    def test_long_clips_never_overlap(self):
        for seed in range(50):
            starts = sorted(sum(plan_clips([(0, 34200)], 15, 1800, random.Random(seed)), []))  # 9.5 小時取 15 段 30 分鐘
            self.assertEqual(len(starts), 19)
            self.assertTrue(all(after - before >= 1800 - 1e-6 for before, after in zip(starts, starts[1:])))

    def test_daily_limit_is_shared_between_cameras(self):
        self.assertEqual(share_out(20, 3), [7, 7, 6])
        self.assertEqual(share_out(20, 8), [3, 3, 3, 3, 2, 2, 2, 2])


class ThinTest(unittest.TestCase):
    def test_keeps_unsure_frames_and_spreads_the_rest(self):
        unsure = [0, 0, 0, 0, 9, 0, 0, 8, 0, 0]
        self.assertEqual(thin(unsure, 4, 0.5), {0, 4, 7, 9})
        self.assertEqual(thin(unsure, 3, 0), {0, 4, 9})
        self.assertEqual(len(thin([5] * 10, 1, 0.5)), 1)


@unittest.skipUnless(sys.platform == "win32", "DPAPI 只有 Windows 有")
class SecretTest(unittest.TestCase):
    def test_round_trip(self):
        saved = secret.protect("測試 password")
        self.assertNotIn("password", saved)
        self.assertEqual(secret.unprotect(saved), "測試 password")
        with self.assertRaises(secret.SecretError):
            secret.unprotect(saved[:-8] + "AAAAAAA=")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "需要 ffmpeg")
class KeyframeTest(unittest.TestCase):
    def test_keeps_original_times(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "a.mp4", Path(folder) / "b.mkv"
            command = "ffmpeg -nostdin -v error -f lavfi -i testsrc=s=160x120:r=10:d=20 -c:v libx264 -bf 0 -g 10 -sc_threshold 0"
            subprocess.run([*command.split(), str(source)], check=True)
            self.assertEqual(pick_keyframes(source, target, 6), [0, 6, 12, 18])
            self.assertEqual(pick_keyframes(source, target, 1), list(range(20)))


    def test_windows_keep_every_frame_from_their_start(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "a.mp4", Path(folder) / "b.mkv"
            command = "ffmpeg -nostdin -v error -f lavfi -i testsrc=s=160x120:r=15:d=20 -c:v libx264 -bf 0 -g 15 -sc_threshold 0"
            subprocess.run([*command.split(), str(source)], check=True)
            cut_windows(source, target, [3, 11])
            first, second = [[now for now, _ in group] for group in _by_window(target, [3, 11], 15)]
            self.assertEqual((len(first), len(second)), (31, 31))
            for times, start in ((first, 3), (second, 11)):
                self.assertAlmostEqual(times[0], start, places=2)
                self.assertAlmostEqual(times[1], start + 1 / 15, places=2)
                self.assertAlmostEqual(times[-1], start + WINDOW_SECONDS, places=2)

    def test_picks_images_only_where_people_are(self):
        """畫面亮度代表時間：只有 8 秒以後有人，而且每張姿勢都不同。"""

        def people(frame, _):
            level = float(frame.mean())
            points = np.full((17, 3), level * 2)
            points[:, 2] = 0.9
            return [Person((10, 10, 60, 110), 0.9, None, points)] if level > 100 else []

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            batch = LabelBatch.open(root, "b", create=True)
            clip = root / "b" / "clips" / "a.mp4"
            clip.parent.mkdir(parents=True)
            command = "ffmpeg -nostdin -v error -f lavfi -i color=black:s=160x120:r=15:d=20,format=gray,geq=lum='T*12' -c:v libx264 -bf 0 -g 15 -sc_threshold 0"
            subprocess.run([*command.split(), str(clip)], check=True)
            model = SimpleNamespace(process=people, weights="models/yolo26x-pose.pt")
            count = extract_bursts(batch, Models(model, model), clip, 20, "cam1", "op1", 12, 15, 0.5, lambda text: None)
            self.assertEqual(count, len(batch.images))
            self.assertGreaterEqual(count, 12)
            self.assertEqual(batch.clips[0]["labeler"], "yolo26x-pose")
            moments = [int(stem[-8:]) / 1000 for stem in batch.images]
            self.assertTrue(all(moment > 8 for moment, entry in zip(moments, batch.images.values()) if entry["people"]))
            self.assertEqual(sorted(path.name for path in clip.parent.iterdir()), ["a.mp4"])
            self.assertEqual(len(list(batch.images_dir.iterdir())), count)

            def stop(text):
                if text.startswith("標註 3"):
                    raise KeyboardInterrupt

            other = LabelBatch.open(root, "c", create=True)
            with self.assertRaises(KeyboardInterrupt):
                extract_bursts(other, Models(model, model), clip, 20, "cam1", "op1", 12, 15, 0.5, stop)
            self.assertEqual((other.images, list(other.images_dir.iterdir())), ({}, []))

    def test_spread_starts_in_the_middle(self):
        self.assertEqual(spread([0, 1, 2, 3, 4, 5, 6]), [3, 1, 5, 0, 2, 4, 6])


class AutoDatasetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def batch(self, name, clips=20, labeler="yolo26x-pose"):
        batch = LabelBatch.open(self.root / "samples", name, create=True)
        batch.images_dir.mkdir(parents=True)
        points = np.full((21, 3), 50.0)
        points[:10, 2], points[10:, 2] = SURE, UNCONFIRMED
        for clip in range(clips):
            clip_id = f"{name[-2:]}{clip:06d}"
            for index in range(4):
                stem = f"cam1__cam1__{clip_id}__{index:08d}"
                (batch.images_dir / f"{stem}.jpg").write_bytes(encode_jpeg(np.zeros((100, 100, 3), np.uint8)))
                batch.add_image(stem, 100, 100, [LabelledPerson((10, 10, 90, 90), points)])
            batch.clips.append({"id": clip_id, "file": "a.mp4", "station": "cam1", "person": "cam1", "images": 4, "labeler": labeler})
        batch.save()
        return batch

    def build(self):
        return build(self.root / "samples", self.root / "corrected", self.root / "auto", "yolo26s-pose.pt", "daily_*")

    def test_validation_clips_are_never_used_for_training(self):
        batch = self.batch("daily_20261229")
        self.batch("daily_20261230", labeler="yolo26s-pose")
        report = self.build()
        self.assertEqual((report.images["train"], report.images["val"], report.same_model), (72, 8, 80))
        self.assertFalse(report.checked_by_people)
        self.assertEqual(check_dataset(report.data).problems, [])
        used = {path.stem.split("__")[2] for path in (self.root / "auto" / "images" / "train").iterdir()}
        self.assertFalse(used & held_out(batch))
        row = next((self.root / "auto" / "labels" / "train").iterdir()).read_text(encoding="utf-8").split()
        self.assertEqual((len(row), row[7], row[5 + 3 * 10 : 5 + 3 * 11]), (56, "2", ["0", "0", "0"]))  # 沒把握的點不當成答案

    def test_corrected_images_replace_the_automatic_validation(self):
        batch = self.batch("daily_20261229")
        fix = make_fix_batch(batch, 3)
        self.assertEqual({stem.split("__")[2] for stem in fix.images}, held_out(batch))
        for kind in ("images", "labels"):
            (self.root / "corrected" / kind / "val").mkdir(parents=True)
        for stem in fix.images:
            (self.root / "corrected" / "images" / "val" / f"{stem}.jpg").write_bytes((batch.images_dir / f"{stem}.jpg").read_bytes())
            (self.root / "corrected" / "labels" / "val" / f"{stem}.txt").write_text("0 0.5 0.5 0.8 0.8" + " 0.4 0.4 2" * 21 + "\n", encoding="utf-8")
        report = self.build()
        self.assertEqual((report.images["train"], report.images["val"], report.checked_by_people), (72, 3, True))
        self.assertEqual(check_dataset(report.data).problems, [])

    def test_single_clip_is_not_enough(self):
        self.batch("daily_20261229", clips=1)
        with self.assertRaisesRegex(LabelError, "兩段"):
            self.build()


class ServerTest(unittest.TestCase):
    def test_dropped_connections_are_not_reported(self):
        server = Server(0, None, None, None)
        self.addCleanup(server.server_close)
        for error, reported in ((ConnectionResetError(), False), (ValueError(), True)):
            with self.subTest(error), mock.patch("socketserver.BaseServer.handle_error") as report:
                try:
                    raise error
                except type(error):
                    server.handle_error(None, None)
                self.assertEqual(report.called, reported)


class DailyTest(unittest.TestCase):
    CAMERAS = [Camera("a", "主工位", "Recording"), Camera("b", "走道", "Recording")]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.jobs = []
        self.service = SimpleNamespace(workspace=Workspace(self.root / "projects"), settings=ModelSettings(), submit=self.jobs.append)
        self.client = mock.Mock(spec=NxClient, fingerprint="ab", site="工廠")
        self.client.cameras.return_value = self.CAMERAS
        self.client.server_time.side_effect = lambda local: local
        self.client.recorded.side_effect = lambda camera, start, end: [(start, end)]
        self.client.download.side_effect = lambda camera, start, end, target: target.write_bytes(b"mkv")
        self.goals = []
        self.images = [2]  # 每段短片依序選出幾張，用到最後一個就重複
        for name, value in {
            "NxClient": mock.Mock(return_value=self.client), "PersonPerception": mock.Mock(),
            "remux": self.remux, "probe": mock.Mock(return_value=(20.0, False)), "extract_bursts": self.extract,
            "secret": SimpleNamespace(protect=lambda text: text[::-1], unprotect=lambda text: text[::-1], SecretError=secret.SecretError),
        }.items():  # fmt: skip
            patcher = mock.patch.object(daily_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(daily_module.shutil, "which", return_value="x")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.daily = Daily(self.service, self.root / "labeling", "yolo26x-pose.pt")
        self.daily.login({"server": "nx.test", "username": "viewer", "password": "do-not-save"})

    @staticmethod
    def remux(source, target):
        target.write_bytes(b"mp4")
        return 20.0, 0.1

    def extract(self, batch, models, video, length, station, person, goal, fps, sure_conf, step):
        step("標註")
        self.goals.append(goal)
        count = self.images.pop(0) if len(self.images) > 1 else self.images[0]
        clip_id = f"{len(batch.clips):08d}"
        points = np.zeros((21, 3))
        points[:9, 2], points[9:, 2] = SURE, UNCONFIRMED
        for index in range(count):
            stem = f"{station}__{person}__{clip_id}__{index * 1000:08d}"
            batch.add_image(stem, 100, 100, [LabelledPerson((0, 0, 9, 9), points)])
            for folder in ("images", "preview"):
                (batch.folder / folder).mkdir(exist_ok=True)
                (batch.folder / folder / f"{stem}.jpg").write_bytes(b"jpg")
        batch.clips.append({"id": clip_id, "file": video.name, "station": station, "person": person, "images": count})
        batch.save()
        return count

    def save(self, *used, **changes):
        content = {key: DEFAULTS[key] for key in ("run_at", "start", "end", "weekdays", "per_day", "minutes", "fps")}
        self.daily.save_settings(content | {"target": 1} | {"cameras": [{"id": camera, "use": True} for camera in used]} | changes)

    def run_jobs(self):
        while self.jobs:
            self.jobs.pop(0)({})

    def only_run(self) -> dict:
        (run,) = self.daily.state()["runs"]
        return run

    def test_password_is_encrypted_and_not_shown(self):
        self.assertNotIn("do-not-save", (self.root / "projects" / "daily.json").read_text(encoding="utf-8"))
        shown = json.dumps(self.daily.state())
        self.assertNotIn("evas", shown)
        self.client.logout.assert_called_once()
        self.daily.logout()
        self.assertFalse(self.daily.state()["connected"])

    def test_camera_codes_stay_the_same_after_login_again(self):
        self.save("b", cameras=[{"id": "b", "use": True, "person": "op1"}])
        self.client.cameras.return_value = [Camera("c", "A 新鏡頭", "Online"), self.CAMERAS[1]]
        self.daily.login({"server": "nx.test", "username": "viewer", "password": "x"})
        found = [(camera["id"], camera["code"], camera["use"], camera["person"]) for camera in self.daily.state()["settings"]["cameras"]]
        self.assertEqual(found, [("c", "cam3", False, ""), ("b", "cam2", True, "op1")])

    def test_synology_is_used_the_same_way(self):
        nas = mock.Mock(spec=SynologyClient, fingerprint="cd", site="Surveillance Station")
        nas.cameras.return_value = [Camera("7", "包裝區", "Online")]
        nas.server_time.side_effect, nas.recorded.side_effect = self.client.server_time.side_effect, self.client.recorded.side_effect
        nas.download.side_effect = self.client.download.side_effect
        with mock.patch.object(daily_module, "SynologyClient", return_value=nas) as opened:
            # 位址相同但來源不同：不可以拿 NX 的憑證來比對
            self.daily.login({"source": "synology", "server": "nx.test", "username": "viewer", "password": "x"})
            opened.assert_called_once_with("nx.test", "")
            state = self.daily.state()
            self.assertEqual((state["source"], [camera["code"] for camera in state["settings"]["cameras"]]), ("synology", ["cam3"]))
            self.save("7")
            self.daily.run_now()
            self.run_jobs()
            opened.assert_called_with("nx.test", "cd")
        self.assertEqual((self.only_run()["status"], self.only_run()["images"]), (DONE, 2))
        self.client.download.assert_not_called()

    def test_settings_saved_before_synology_was_added_still_use_nx(self):
        path = self.root / "projects" / "daily.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        del saved["source"]
        path.write_text(json.dumps(saved), encoding="utf-8")
        self.assertEqual(self.daily.state()["source"], "nx")
        with self.assertRaisesRegex(StoreError, "來源"):
            self.daily.login({"source": "other", "server": "nx.test", "username": "viewer", "password": "x"})

    def test_invalid_settings(self):
        for changes, text in (
            ({"run_at": "25:00"}, "取樣時間"), ({"per_day": 21}, "段數"), ({"minutes": 31}, "分鐘數"), ({"fps": 31}, "取樣張數"), ({"target": "5"}, "每天的張數"),
            ({"enabled": True, "weekdays": []}, "星期"), ({"enabled": True, "per_day": 1, "cameras": [{"id": "a", "use": True}, {"id": "b", "use": True}]}, "鏡頭比"), ({"enabled": True, "cameras": []}, "鏡頭"),
            ({"cameras": [{"id": "a", "person": "王 小明"}]}, "代號"),
        ):  # fmt: skip
            with self.assertRaisesRegex(StoreError, text):
                self.save("a", **changes)
        self.assertFalse(self.daily.state()["settings"]["enabled"])

    def test_trial_run(self):
        self.save("a", "b")
        name = self.daily.run_now()
        with self.assertRaisesRegex(StoreError, "進行"):
            self.daily.run_now()
        with self.assertRaisesRegex(StoreError, "還在取樣"):
            self.daily.detail(name)
        self.run_jobs()
        run = self.only_run()
        self.assertEqual((run["status"], run["message"], run["clips"], run["images"], run["people"]), (DONE, "", 2, 4, 4))
        self.assertEqual(run["bytes"], 2 * len(b"mp4"))
        detail = self.daily.detail(name)
        self.assertEqual([clip["camera"] for clip in detail["clips"]], ["主工位", "走道"])  # 試跑每支鏡頭只取一段
        self.assertEqual({part["name"]: part["sure"] for part in detail["parts"]}["手肘"], 1.0)
        self.assertEqual({part["name"]: part["sure"] for part in detail["parts"]}["腳踝"], 0.0)
        self.assertTrue(self.daily.file(name, "clips", detail["clips"][0]["file"]).is_file())
        self.assertGreaterEqual(detail["clips"][0]["start"], run["start"] - 1)

    def test_daily_run_takes_twenty_clips_of_thirty_minutes_at_most(self):
        self.save("a", "b")
        self.client.recorded.side_effect = lambda camera, start, end: [(0, 36000)]
        self.daily._add("daily_20261229", at(8), at(18), manual=False)
        self.run_jobs()
        self.assertEqual((self.only_run()["clips"], self.only_run()["message"]), (20, ""))
        for call in self.client.download.call_args_list:
            self.assertAlmostEqual(call.args[2] - call.args[1], 1800)

    def test_broken_up_recording_uses_shorter_clips(self):
        self.save("a")
        self.client.recorded.side_effect = lambda camera, start, end: [(0, 300), (1000, 1600), (5000, 5010)]
        self.daily._add("daily_20261229", at(8), at(18), manual=False)
        self.run_jobs()
        self.assertEqual(self.only_run()["message"], "主工位：沒有連續 30 分鐘的錄影，每段只取 10.0 分鐘，錄影時間只夠取 1 段")

    def test_later_clips_make_up_for_missing_images(self):
        self.save("a", per_day=4, target=100)
        self.client.recorded.side_effect = lambda camera, start, end: [(0, 36000)]
        self.images = [32, 10, 32, 26]
        self.daily._add("daily_20261229", at(8), at(18), manual=False)
        self.run_jobs()
        self.assertEqual(self.goals, [32, 32, 32, 32])
        self.assertEqual((self.only_run()["images"], self.only_run()["message"]), (100, ""))
        self.assertEqual(goal_for({"target": 1000, "per_day": 20}, 0, 20), 63)
        self.assertEqual(goal_for({"target": 1000, "per_day": 20}, 600, 4), 100)
        self.assertEqual(goal_for({"target": 1000, "per_day": 20}, 0, 0), 63)  # 試跑

    def test_reports_too_few_images_and_prepares_images_to_correct(self):
        self.save("a", target=1000)
        self.client.recorded.side_effect = lambda camera, start, end: [(at(8).timestamp(), at(18).timestamp())]
        self.daily._add("daily_20261229", at(8), at(18), manual=False)
        self.run_jobs()
        self.assertEqual(self.only_run()["message"], "只取到 40 張，不到 1000 張")
        fix = Path(self.daily.detail("daily_20261229")["fix"])
        self.assertEqual((fix.name, len(list((fix / "images").iterdir()))), ("daily_20261229_fix", 4))  # 20 段的一成，每段 2 張

    def test_stops_when_disk_is_nearly_full(self):
        self.save("a")
        self.daily.run_now()
        with mock.patch.object(daily_module.shutil, "disk_usage", return_value=SimpleNamespace(free=9 << 30)):
            self.run_jobs()
        self.assertEqual((self.only_run()["status"], self.client.download.call_count), (ERROR, 0))
        self.assertIn("10 GB", self.only_run()["message"])

    def test_missing_drive_is_reported_and_page_still_works(self):
        self.save("a")
        self.daily.run_now()
        with mock.patch.object(Path, "mkdir", side_effect=FileNotFoundError):
            self.run_jobs()
        self.assertEqual(self.only_run()["status"], ERROR)
        self.assertIn("請確認磁碟", self.only_run()["message"])
        with mock.patch.object(daily_module.shutil, "disk_usage", side_effect=FileNotFoundError):
            self.assertIsNone(self.daily.state()["free"])
        self.assertGreater(self.daily.state()["free"], 0)

    def test_tries_other_times_when_nobody_is_there(self):
        self.save("a", per_day=2)
        self.client.recorded.side_effect = lambda camera, start, end: [(0, 36000)]
        self.images = [0, 0, 3, 0]
        name = "daily_20261229"
        self.daily._add(name, at(8), at(18), manual=False)
        self.run_jobs()
        run = self.only_run()
        self.assertEqual((self.client.download.call_count, run["clips"], run["images"]), (6, 1, 3))
        self.assertIn("1 段沒有拍到人", run["message"])
        self.assertEqual(len(list((self.root / "labeling" / name / "clips").iterdir())), 1)  # 沒有人的短片不保留

    def test_camera_without_recording_is_reported(self):
        self.save("a", "b")
        self.client.recorded.side_effect = lambda camera, start, end: [] if camera == "b" else [(start, end)]
        self.daily.run_now()
        self.run_jobs()
        self.assertEqual((self.only_run()["status"], self.only_run()["message"]), (DONE, "走道：這段時間沒有錄影"))

    def test_schedule_runs_once_and_retries_without_downloading_again(self):
        self.save("a", "b", enabled=True, weekdays=list(range(7)))
        now = datetime.now().replace(hour=19, minute=0) + timedelta(days=2)
        path = self.root / "projects" / "daily.json"
        path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {"enabled_at": now.timestamp() - 3600}), encoding="utf-8")
        self.daily._check(now)
        self.daily._check(now)
        self.assertEqual(len(self.jobs), 1)
        self.client.recorded.side_effect = [[(0, 36000)], NxError("連不到 NX 伺服器")]
        self.run_jobs()
        run = self.only_run()
        self.assertEqual((run["status"], run["message"], run["images"]), (ERROR, "走道：連不到 NX 伺服器", 20))
        self.assertGreater(run["next_try"], time.time())
        self.assertEqual(self.client.download.call_count, 10)
        self.client.recorded.side_effect = lambda camera, start, end: [(0, 36000)]
        self.daily._check(datetime.fromtimestamp(run["next_try"] + 1))
        self.run_jobs()
        run = self.only_run()
        self.assertEqual((run["status"], run["images"], self.client.download.call_count), (DONE, 40, 20))

    def test_wrong_password_is_not_retried(self):
        self.save("a")
        self.daily._add("daily_20261229", at(8), at(17), manual=False)
        self.client.login.side_effect = LoginRefused("登入失敗")
        self.run_jobs()
        self.assertEqual((self.only_run()["status"], self.only_run()["next_try"]), (ERROR, 0))

    def test_gives_up_after_some_tries(self):
        self.save("a")
        self.daily._add("daily_20261229", at(8), at(17), manual=False)
        self.client.login.side_effect = NxError("連不到")
        for _ in range(MAX_TRIES - 1):
            self.run_jobs()
            self.assertGreater(self.only_run()["next_try"], 0)
            self.daily._check(datetime.now() + timedelta(hours=1))
        self.run_jobs()
        self.assertEqual(self.only_run()["next_try"], 0)
        self.daily.retry("daily_20261229")
        self.assertEqual((self.only_run()["status"], self.only_run()["tries"]), (QUEUED, 0))

    def test_unfinished_run_continues_after_restart(self):
        self.save("a")
        self.daily.run_now()
        self.jobs.clear()
        again = Daily(self.service, self.root / "labeling", "yolo26x-pose.pt")
        again.start()
        self.addCleanup(again.close)
        self.run_jobs()
        self.assertEqual(self.only_run()["status"], DONE)

    def test_unknown_files_are_not_served(self):
        with self.assertRaises(NotFound):
            self.daily.file("manual_1", "clips", "a.mp4")
        paths = [pattern for method, pattern, action in ROUTES if action is Handler.get_daily_file]
        for bad in ("/clips/..%2Fdaily.json", "/clips/../batch.json", "/images/a.jpg", "/clips/a.json"):
            self.assertFalse(any(re.fullmatch(path, f"/api/daily/runs/daily_20261230{bad}") for path in paths), bad)
        self.assertTrue(re.fullmatch(DAILY_RUN, "/api/daily/runs/daily_20261230"))


if __name__ == "__main__":
    unittest.main()

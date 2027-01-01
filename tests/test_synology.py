"""Synology Surveillance Station 連線。不連任何 NAS：HTTP 回應都是假的。"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import unittest
import zipfile
from email.utils import formatdate
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sop_vision import synology
from sop_vision.nx import CertificateChanged, LoginRefused, NxError
from sop_vision.synology import AUTH, CAMERA, INFO, RECORDING, SynologyClient

FINGERPRINT = "ab" * 32
APIS = {
    AUTH: {"path": "auth.cgi", "minVersion": 1, "maxVersion": 7},
    INFO: {"path": "entry.cgi", "minVersion": 1, "maxVersion": 8},
    CAMERA: {"path": "entry.cgi", "minVersion": 1, "maxVersion": 9},
    RECORDING: {"path": "entry.cgi", "minVersion": 1, "maxVersion": 6},
}
STATION = {"version": {"major": "9", "minor": "2", "build": "11289"}}


def http(content: bytes, kind: str, status: int = 200, **headers: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.headers.update({"Content-Type": kind} | headers)
    response.raw = io.BytesIO(content)
    return response


def ok(data: object = None, **headers: str) -> requests.Response:
    return http(json.dumps({"success": True, "data": data or {}}).encode(), "application/json", **headers)


def bad(code: int) -> requests.Response:
    return http(json.dumps({"success": False, "error": {"code": code}}).encode(), "application/json")


def make_client(*replies, logged_in: bool = True) -> SynologyClient:
    with mock.patch.object(synology, "fetch_fingerprint", return_value=FINGERPRINT):
        client = SynologyClient("nas.test")
    if logged_in:
        client._apis, client._secrets, client._account = APIS, {"_sid": "secret-sid"}, ("viewer", "test")
    client._session.post = mock.Mock(side_effect=replies)
    return client


def bodies(client: SynologyClient) -> list[dict]:
    return [call.kwargs["data"] for call in client._session.post.call_args_list]


def recording(begin: float, finish: float) -> dict:
    return {"id": 1, "cameraId": 2, "startTime": begin, "stopTime": finish}


class LoginTest(unittest.TestCase):
    def test_uses_dsm_port_unless_given(self):
        self.assertEqual(make_client().address, "nas.test:5001")

    def test_changed_certificate_is_refused_before_sending_password(self):
        with mock.patch.object(synology, "fetch_fingerprint", return_value=FINGERPRINT), self.assertRaises(CertificateChanged):
            SynologyClient("nas.test", known_fingerprint="cd" * 32)

    def test_login_finds_paths_clock_and_version(self):
        found = ok(APIS, Date=formatdate(time.time() + 90, usegmt=True))
        client = make_client(found, ok({"sid": "s", "synotoken": "t"}), ok(STATION), logged_in=False)
        client.login("viewer", "test")
        self.assertEqual(client.version, "9.2.11289")
        self.assertAlmostEqual(client.server_time(1000), 1090, delta=1.5)
        login, info = bodies(client)[1:]
        self.assertEqual((login["version"], login["session"], login["format"]), (6, "SurveillanceStation", "sid"))
        self.assertEqual((info["_sid"], info["SynoToken"], client._session.headers["X-SYNO-TOKEN"]), ("s", "t", "t"))
        client._session.post.side_effect = [ok()]
        client.logout()
        self.assertEqual((client._secrets, client._account, "X-SYNO-TOKEN" in client._session.headers), ({}, ("", ""), False))

    def test_nothing_secret_is_put_in_the_address(self):
        client = make_client(ok(APIS), ok({"sid": "secret-sid"}), ok(STATION), ok(), logged_in=False)
        client.login("viewer", "test-pass")
        client.logout()
        for call in client._session.post.call_args_list:
            self.assertRegex(call.args[0], r"^https://nas\.test:5001/webapi/(query|auth|entry)\.cgi$")
            self.assertNotIn("params", call.kwargs)
            self.assertFalse(call.kwargs["allow_redirects"])

    def test_login_problems_are_explained(self):
        for code, text in ((400, "帳號或密碼"), (403, "兩步驟"), (406, "兩步驟"), (407, "封鎖"), (411, "鎖定")):
            with self.assertRaisesRegex(LoginRefused, text):
                make_client(ok(APIS), bad(code), logged_in=False).login("viewer", "test")

    def test_unknown_login_error_can_be_retried(self):
        with self.assertRaises(NxError) as caught:
            make_client(ok(APIS), bad(100), logged_in=False).login("viewer", "test")
        self.assertNotIsInstance(caught.exception, LoginRefused)

    def test_missing_surveillance_station_is_explained(self):
        with self.assertRaisesRegex(NxError, "Surveillance Station"):
            make_client(ok({AUTH: APIS[AUTH]}), logged_in=False).login("viewer", "test")

    def test_other_web_page_is_explained(self):
        with self.assertRaisesRegex(NxError, "埠號"):
            make_client(http(b"<html>", "text/html"), logged_in=False).login("viewer", "test")

    def test_connection_error_does_not_leak_secrets(self):
        client = make_client(requests.ConnectionError("passwd=test&_sid=secret-sid"))
        with self.assertRaises(NxError) as caught:
            client.cameras()
        self.assertNotIn("secret-sid", str(caught.exception))


class RequestTest(unittest.TestCase):
    def test_lost_session_logs_in_again_once(self):
        client = make_client(bad(119), ok({"sid": "new"}), ok({"cameras": []}))
        self.assertEqual(client.cameras(), [])
        self.assertEqual(bodies(client)[-1]["_sid"], "new")
        with self.assertRaisesRegex(NxError, "119"):
            make_client(bad(119), ok({"sid": "new"}), bad(119)).cameras()

    def test_does_not_fight_over_a_login_used_elsewhere(self):
        client = make_client(bad(107))
        with self.assertRaisesRegex(NxError, "107"):
            client.cameras()
        self.assertEqual(client._session.post.call_count, 1)

    def test_version_stays_within_what_the_nas_supports(self):
        client = make_client()
        client._apis = APIS | {CAMERA: {"path": "entry.cgi", "minVersion": 1, "maxVersion": 8}}
        self.assertEqual(client._head(CAMERA, "List", 9)["version"], 8)
        self.assertEqual(client._head(RECORDING, "List", 5)["version"], 5)

    def test_problems_are_explained(self):
        for code, text in ((105, "權限"), (104, "更新"), (400, "400")):
            with self.assertRaisesRegex(NxError, text):
                make_client(bad(code)).cameras()

    def test_cameras_are_sorted_and_deleted_ones_skipped(self):
        rows = [{"id": 7, "newName": "主工位", "status": 1}, {"id": 3, "name": "A", "status": 3}, {"id": 5, "newName": "舊的", "status": 2}]
        found = make_client(ok({"cameras": rows})).cameras()
        self.assertEqual([(camera.id, camera.name, camera.online) for camera in found], [("3", "A", False), ("7", "主工位", True)])


class RecordedTest(unittest.TestCase):
    def periods(self, *files, start: float = 10_000, end: float = 20_000):
        return make_client(ok({"events": [recording(*file) for file in files]})).recorded("2", start, end)

    def test_files_are_joined_and_trimmed(self):
        self.assertEqual(self.periods((14_000, 16_000), (9_000, 12_000), (12_002, 13_000)), [(10_000, 13_000), (14_000, 16_000)])

    def test_outside_and_empty(self):
        self.assertEqual(self.periods((1_000, 9_000), (20_000, 21_000)), [])
        self.assertEqual(self.periods(), [])

    def test_file_still_being_recorded_reaches_the_end(self):
        self.assertEqual(self.periods((15_000, 0)), [(15_000, 20_000)])

    def test_asks_for_one_camera_as_text_and_looks_further_back(self):
        client = make_client(ok({"events": []}))
        client.recorded("2", 50_000.5, 60_000.5)
        body = bodies(client)[0]
        self.assertEqual((body["cameraIds"], body["toTime"]), ('"2"', "60001"))
        self.assertLess(int(body["fromTime"]), 50_000)

    def test_reads_every_page(self):
        with mock.patch.object(synology, "PAGE", 2):
            client = make_client(
                ok({"events": [recording(10_000, 11_000), recording(11_000, 12_000)]}), ok({"events": [recording(12_000, 13_000)]})
            )  # fmt: skip
            self.assertEqual(client.recorded("2", 10_000, 20_000), [(10_000, 13_000)])
        self.assertEqual([body["offset"] for body in bodies(client)], ["0", "2"])

    def test_missing_times_are_explained(self):
        with self.assertRaisesRegex(NxError, "更新"):
            make_client(ok({"recordings": [{"id": 1}]})).recorded("2", 0, 10)


class DownloadTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = Path(folder.name) / "download.mkv"
        patch = mock.patch.object(synology.time, "sleep")
        patch.start()
        self.addCleanup(patch.stop)

    def download(self, *replies) -> SynologyClient:
        client = make_client(ok({"dlid": 77}), *replies)
        client.download("2", 100.7, 130.2, self.target)
        return client

    def test_waits_for_export_then_saves(self):
        video = http(b"video", "video/mp4")
        client = self.download(ok({"progress": 0, "fileExt": ""}), ok({"progress": 60, "fileExt": ""}), ok({"progress": 100, "fileExt": "mp4"}), video)
        self.assertEqual(self.target.read_bytes(), b"video")
        start, *progress, done = bodies(client)
        self.assertEqual((start["method"], start["camId"], start["fromTime"], start["toTime"]), ("RangeExport", "2", "100", "131"))
        self.assertEqual({body["dlid"] for body in (*progress, done)}, {"77"})

    def test_longest_video_is_taken_from_zip(self):
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            archive.writestr("clip-1.mp4", b"short")
            archive.writestr("clip-2.mp4", b"much longer")
            archive.writestr("readme.txt", b"x" * 100)
        self.download(ok({"progress": 100, "fileExt": "zip"}), http(packed.getvalue(), "application/zip"))
        self.assertEqual(self.target.read_bytes(), b"much longer")
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_failed_export(self):
        with self.assertRaisesRegex(NxError, "匯出錄影失敗"):
            self.download(ok({"progress": -1}))

    def test_stalled_export_is_given_up(self):
        with mock.patch.object(synology, "STALLED_SECONDS", -1), self.assertRaisesRegex(NxError, "停在 40%"):
            self.download(ok({"progress": 40}), ok({"progress": 40}))

    def test_error_message_is_not_saved_as_video(self):
        with self.assertRaisesRegex(NxError, "權限"):
            self.download(ok({"progress": 100, "fileExt": "mp4"}), bad(105))
        self.assertFalse(self.target.exists())

    def test_broken_zip(self):
        with self.assertRaisesRegex(NxError, "不完整"):
            self.download(ok({"progress": 100, "fileExt": "zip"}), http(b"not a zip", "application/zip"))
        self.assertEqual(list(self.target.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

"""NX Witness 連線與現場取樣。不連任何伺服器：HTTP 回應和影像伺服器都是假的。"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from behavior import capture as capture_module
from behavior.capture import DONE, ERROR, Capture, Sample, remux
from behavior.live import visible_parts
from behavior.store import StoreError, Workspace
from sop_vision import nx
from sop_vision.nx import Camera, CertificateChanged, LoginExpired, NxClient, NxError, Stream, parse_address
from sop_vision.person import Person

FINGERPRINT = "ab" * 32
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def reply(status: int = 200, content: object = None) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = b"" if content is None else json.dumps(content).encode()
    return response


def make_client(*replies: requests.Response, token: str = "secret-token") -> NxClient:
    with mock.patch.object(nx, "fetch_fingerprint", return_value=FINGERPRINT):
        client = NxClient("nx.test")
    client._token = token
    client._session.request = mock.Mock(side_effect=replies)
    return client


class AddressTest(unittest.TestCase):
    def test_accepted_forms(self):
        for text, expected in {
            "192.168.1.10": ("192.168.1.10", 7001),
            " 192.168.1.10:7005 ": ("192.168.1.10", 7005),
            "https://nx-server.local:7001/": ("nx-server.local", 7001),
            "[fe80::1]:7001": ("fe80::1", 7001),
        }.items():
            self.assertEqual(parse_address(text), expected)

    def test_rejected_forms(self):
        for text in ("", "http://192.168.1.10", "ftp://nx", "nx:port", "nx server", "https://", "[::1", "nx:99999"):
            with self.assertRaises(NxError, msg=text):
                parse_address(text)


class ClientTest(unittest.TestCase):
    def test_changed_certificate_is_refused_before_sending_password(self):
        with mock.patch.object(nx, "fetch_fingerprint", return_value=FINGERPRINT), self.assertRaises(CertificateChanged):
            NxClient("nx.test", known_fingerprint="cd" * 32)

    def test_login_uses_server_clock(self):
        info = {"name": "工廠", "version": "6.1.2.1", "synchronizedTimeMs": round((time.time() + 90) * 1000)}
        client = make_client(reply(content=info), reply(content={"token": "t"}), token="")
        client.login("viewer", "test")
        self.assertEqual((client.site, client.version), ("工廠", "6.1.2.1"))
        self.assertAlmostEqual(client.server_time(1000), 1090, delta=1)
        self.assertEqual(client._session.headers["Authorization"], "Bearer t")

    def test_login_problems_are_explained(self):
        info = reply(content={"name": "工廠"})
        for replies, text in (([info, reply(401)], "帳號和密碼"), ([reply(404)], "6.1"), ([reply(500)], "500")):
            with self.assertRaisesRegex(NxError, text):
                make_client(*replies, token="").login("viewer", "test")

    def test_expired_login_is_reported(self):
        with self.assertRaises(LoginExpired):
            make_client(reply(401)).cameras()

    def test_connection_error_does_not_leak_token(self):
        client = make_client(requests.ConnectionError("https://nx.test/?_sessionToken=secret-token"))
        with self.assertRaises(NxError) as caught:
            client.cameras()
        self.assertNotIn("secret-token", str(caught.exception))

    def test_cameras_are_sorted_and_other_devices_skipped(self):
        rows = [
            {"id": "{b}", "name": "B", "status": "Recording", "deviceType": "Camera"},
            {"id": "{a}", "name": "A", "status": "Online"},
            {"id": "{c}", "name": "喇叭", "status": "Online", "deviceType": "HornSpeaker"},
        ]
        cameras = make_client(reply(content=rows)).cameras()
        self.assertEqual([(camera.id, camera.online, camera.recording) for camera in cameras], [("a", True, False), ("b", True, True)])

    def test_missing_seconds(self):
        def missing(*chunks):
            rows = [{"startTimeMs": start * 1000, **({"durationMs": length * 1000} if length else {})} for start, length in chunks]
            return make_client(reply(content=rows)).missing_seconds("a", 100, 110)

        self.assertEqual(missing(), 10)
        self.assertEqual(missing((50, None)), 0)  # 還在錄
        self.assertEqual(missing((90, 13), (106, None)), 3)
        self.assertEqual(missing((104, 3), (90, 15)), 3)  # 順序不固定，時間也可能重疊


class FakeRemote:
    """假的加密連線：直接用一般連線，憑證由測試指定。"""

    def __init__(self, plain: socket.socket, certificate: bytes) -> None:
        self._plain, self._certificate = plain, certificate

    def __getattr__(self, name):
        return getattr(self._plain, name)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self._plain.close()

    def getpeercert(self, binary):
        return self._certificate

    def recv(self, size):
        try:
            return self._plain.recv(size)
        except BlockingIOError:
            raise nx.ssl.SSLWantReadError from None


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.server.settimeout(5)
        self.addCleanup(self.server.close)

    def open(self, fingerprint: str) -> socket.socket:
        stream = Stream(self.server.getsockname(), fingerprint, "camera?_sessionToken=t")
        self.addCleanup(stream.close)
        stream._context = SimpleNamespace(wrap_socket=lambda plain: FakeRemote(plain, b"certificate"))
        self.assertTrue(stream.url.startswith("rtsp://127.0.0.1:"))
        local = socket.create_connection(("127.0.0.1", int(stream.url.split(":")[2].split("/")[0])), timeout=5)
        self.addCleanup(local.close)
        return local

    def test_forwards_both_ways(self):
        local = self.open(nx.hashlib.sha256(b"certificate").hexdigest())
        remote, _ = self.server.accept()
        with remote:
            remote.settimeout(5)
            local.sendall(b"DESCRIBE")
            self.assertEqual(remote.recv(100), b"DESCRIBE")
            data = bytes(range(256)) * 2000
            threading.Thread(target=remote.sendall, args=(data,)).start()
            received = b""
            while len(received) < len(data):
                received += local.recv(1 << 16)
            self.assertEqual(received, data)
        self.assertEqual(local.recv(10), b"")  # NX 斷線時，讀取端也要知道

    def test_other_certificate_gets_no_token(self):
        with self.assertLogs("sop_vision.nx", "WARNING"):
            local = self.open(FINGERPRINT)
            remote, _ = self.server.accept()
            with remote:
                for end in (local, remote):
                    end.settimeout(5)
                    try:
                        end.sendall(b"DESCRIBE") if end is local else None
                        self.assertEqual(end.recv(100), b"")
                    except ConnectionError:
                        pass  # Windows 上對方直接關閉時會是這個錯誤


class VisiblePartsTest(unittest.TestCase):
    def test_head_needs_one_point_and_limbs_need_both(self):
        points = np.zeros((17, 3), np.float32)
        points[[3, 5, 6, 7], 2] = 0.9
        person = Person(box=(0, 0, 10, 10), conf=0.9, keypoints=points)
        self.assertEqual(visible_parts(person, 0.5)[:4], [1.0, 1.0, 0.5, 0.0])


class CaptureTest(unittest.TestCase):
    CAMERA = Camera("a", "主工位", "Recording")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.service = SimpleNamespace(workspace=Workspace(self.root), settings=None, queue_video=mock.Mock())
        self.project = self.service.workspace.create("測試")
        self.patch(capture_module, "RETRY_DELAYS", (0, 0))
        self.capture = Capture(self.service)
        self.addCleanup(self.capture.close)
        self.client = mock.Mock(spec=NxClient)
        self.client.cameras.return_value = [self.CAMERA]
        self.client.server_time.side_effect = lambda local: local + 30
        self.client.missing_seconds.return_value = 0.0
        self.client.download.side_effect = lambda camera, start, end, target: target.write_bytes(b"video")
        self.capture._client = self.client
        self.capture._live = SimpleNamespace(ready=True, camera_id="a", close=lambda: None)

    def patch(self, owner, name, value):
        patcher = mock.patch.object(owner, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_remux(self, *results):
        results = list(results)

        def run(source, target):
            target.write_bytes(b"mp4")
            return results.pop(0) if len(results) > 1 else results[0]

        self.patch(capture_module, "remux", run)

    def take(self, seconds: float = 10) -> Sample:
        self.capture.begin(self.project, {"person": "op1", "note": "a/b"})
        self.capture._open.start -= seconds
        self.capture.finish()
        sample = self.capture._samples[-1]
        deadline = time.monotonic() + 5
        while sample.status not in (DONE, ERROR) and time.monotonic() < deadline:
            time.sleep(0.01)
        return sample

    def test_downloads_a_little_more_than_marked(self):
        self.fake_remux((13.2, 0.1))
        sample = self.take()
        self.assertEqual((sample.status, sample.message), (DONE, ""))
        _, start, end, _ = self.client.download.call_args.args
        self.assertAlmostEqual(end - start, 13, delta=0.2)
        self.assertAlmostEqual(end, time.time() + 30 + 1, delta=2)  # 用 NX 的時鐘
        video = self.service.queue_video.call_args.args[1]
        self.assertEqual((video.info["person"], video.info["note"]), ("op1", ""))
        self.assertRegex(video.info["title"], r"^主工位_\d{8}_\d{6}_a-b\.mp4$")
        self.assertEqual(self.capture.pending(self.project.id), 0)

    def test_waits_until_recording_is_complete(self):
        self.fake_remux((6.0, 0.1), (13.0, 0.1))
        self.assertEqual(self.take().message, "")
        self.assertEqual(self.client.download.call_count, 2)

    def test_gap_is_reported_but_video_is_kept(self):
        self.fake_remux((13.0, 2.0))
        self.client.missing_seconds.return_value = 3.0
        sample = self.take()
        self.assertEqual((sample.status, sample.message), (DONE, "錄影少了約 3 秒、畫面最長停頓 2.0 秒"))
        self.assertEqual(self.project.videos()[0].info["note"], sample.message)

    def test_no_recording_is_an_error_and_can_be_retried(self):
        self.fake_remux((0.0, 0.0))
        sample = self.take()
        self.assertEqual(sample.status, ERROR)
        self.assertFalse(self.project.videos())
        self.fake_remux((13.0, 0.1))
        self.capture.retry(sample.id)
        deadline = time.monotonic() + 5
        while sample.status != DONE and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(sample.status, DONE)

    def test_expired_login_disconnects(self):
        self.client.download.side_effect = LoginExpired("NX 的登入已過期，請重新登入")
        self.assertEqual(self.take().status, ERROR)
        self.assertFalse(self.capture.state()["connected"])

    def test_begin_requires_live_picture_and_recording(self):
        self.client.cameras.return_value = [Camera("a", "主工位", "Online")]
        with self.assertRaisesRegex(StoreError, "沒有在錄影"):
            self.capture.begin(self.project, {})
        self.capture._live.ready = False
        with self.assertRaisesRegex(StoreError, "即時畫面"):
            self.capture.begin(self.project, {})

    def test_password_is_not_saved(self):
        client = mock.Mock(spec=NxClient, fingerprint=FINGERPRINT, site="", version="")
        client.cameras.return_value = []
        with mock.patch.object(capture_module, "NxClient", return_value=client), mock.patch.object(capture_module.shutil, "which", return_value="x"):
            self.capture.login({"server": "nx.test", "username": "viewer", "password": "do-not-save"})
        client.login.assert_called_once_with("viewer", "do-not-save")
        self.assertNotIn("do-not-save", (self.root / "nx.json").read_text(encoding="utf-8"))


@unittest.skipUnless(HAS_FFMPEG, "需要 ffmpeg")
class RemuxTest(unittest.TestCase):
    def test_keeps_every_frame_and_reports_length(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "nx.mkv", Path(folder) / "clip.mp4"
            make = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=3", "-c:v", "libx264", str(source)]
            subprocess.run(make, check=True)
            seconds, pause = remux(source, target)
            self.assertAlmostEqual(seconds, 2.9, delta=0.05)
            self.assertAlmostEqual(pause, 0.1, delta=0.01)
            source.write_bytes(b"")
            self.assertEqual(remux(source, target), (0.0, 0.0))
            source.write_bytes(b"not a video")
            with self.assertLogs("behavior.capture", "WARNING"):
                self.assertEqual(remux(source, target), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()

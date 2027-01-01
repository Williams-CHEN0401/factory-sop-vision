"""現場取樣：連上 NX Witness、看即時骨架、標出作業的開始和結束，再下載原始錄影匯入作業。

樣本來自 NX 的錄影，不是即時畫面：即時分析跟不上時會跳過畫面，錄影才完整。
"""

from __future__ import annotations

import logging
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sop_vision.nx import Camera, LoginExpired, NxClient, NxError

from .live import LiveView
from .service import Service
from .store import NotFound, Project, StoreError, clean_text, new_id, read_json, write_json

log = logging.getLogger(__name__)

BEFORE, AFTER = 2.0, 1.0  # 畫面比實際慢一點，所以前後多取幾秒
MIN_SECONDS = 1.0
RETRY_DELAYS = (15, 15, 30, 60)  # 剛錄的內容要過一會兒才下載得到，不夠長時再等等看
WAITING, DOWNLOADING, DONE, ERROR = "waiting", "downloading", "done", "error"


@dataclass
class Sample:
    project: Project
    camera: Camera
    person: str
    note: str
    start: float  # NX 的時間
    end: float = 0.0
    id: str = field(default_factory=new_id)
    status: str = WAITING
    message: str = ""

    @property
    def title(self) -> str:
        parts = [self.camera.name, f"{datetime.fromtimestamp(self.start):%Y%m%d_%H%M%S}", self.note]
        name = "_".join(re.sub(r'[\\/:*?"<>|\s]+', "-", part) for part in parts if part)
        return f"{name}.mp4"


class Capture:
    def __init__(self, service: Service) -> None:
        self.service = service
        self._settings_path = service.workspace.root / "nx.json"
        self._incoming = service.workspace.root / ".incoming"
        shutil.rmtree(self._incoming, ignore_errors=True)  # 上次下載到一半的錄影
        self._lock = threading.RLock()
        self._client: NxClient | None = None
        self._cameras: list[Camera] = []
        self._live: LiveView | None = None
        self._open: Sample | None = None  # 已按開始、還沒按結束
        self._samples: list[Sample] = []
        self._queue: queue.Queue[Sample | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, name="samples", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._queue.put(None)
        with self._lock:
            self._disconnect()

    # ---- 連線 ----

    def login(self, content: dict) -> None:
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise StoreError("取樣需要 ffmpeg，請先安裝：winget install --id Gyan.FFmpeg -e，再重新啟動系統")
        server, username = str(content.get("server") or "").strip(), str(content.get("username") or "").strip()
        password = str(content.get("password") or "")
        if not (server and username and password):
            raise StoreError("伺服器位址、帳號和密碼都要填")
        saved = read_json(self._settings_path, {})
        known = saved.get("fingerprint", "") if saved.get("server") == server and not content.get("trust") else ""
        client = NxClient(server, known)
        client.login(username, password)
        cameras = client.cameras()
        with self._lock:
            self._disconnect()
            self._client, self._cameras = client, cameras
        write_json(self._settings_path, {"server": server, "username": username, "fingerprint": client.fingerprint})

    def logout(self) -> None:
        with self._lock:
            if self._open or any(sample.status in (WAITING, DOWNLOADING) for sample in self._samples):
                raise StoreError("還有取樣沒完成，等下載結束後再登出")
            self._disconnect()

    def _disconnect(self) -> None:
        self.stop_live()
        if self._client:
            self._client.logout()
        self._client, self._cameras = None, []

    def _connected(self) -> NxClient:
        if self._client is None:
            raise StoreError("還沒連上 NX Witness")
        return self._client

    def _camera(self, camera_id: object) -> Camera:
        """重新讀取鏡頭狀態，因為錄影可能剛被打開或關掉。"""
        try:
            self._cameras = self._connected().cameras()
        except LoginExpired:
            self._disconnect()
            raise
        camera = next((camera for camera in self._cameras if camera.id == camera_id), None)
        if camera is None:
            raise StoreError("找不到這支鏡頭，可能已被移除，或這個帳號看不到")
        return camera

    # ---- 即時骨架 ----

    def start_live(self, camera_id: object, low_quality: bool) -> None:
        with self._lock:
            if self._open:
                raise StoreError("取樣中不能換鏡頭，請先按作業結束")
            camera = self._camera(camera_id)
            if not camera.online:
                raise StoreError(f"「{camera.name}」目前離線")
            self.stop_live()
            stream = self._connected().open_stream(camera.id, low_quality)
            self._live = LiveView(camera.id, camera.name, stream, self.service.settings)

    def stop_live(self) -> None:
        with self._lock:
            if self._live:
                self._live.close()
            self._live = None

    @property
    def live(self) -> LiveView:
        live = self._live
        if live is None:
            raise NotFound("沒有正在觀看的鏡頭")
        return live

    # ---- 取樣 ----

    def begin(self, project: Project, content: dict) -> None:
        person = clean_text(content.get("person"), "作業員代號", 20, required=False)
        note = clean_text(content.get("note"), "備註", 30, required=False)
        with self._lock:
            if self._open:
                raise StoreError("上一次取樣還沒結束")
            client, live = self._connected(), self._live
            if live is None or not live.ready:
                raise StoreError("要先看到即時畫面，才能開始取樣")
            pressed = time.time()  # 先記下時間，下面的查詢要花一點時間
            camera = self._camera(live.camera_id)
            if not camera.recording:
                raise StoreError(f"「{camera.name}」沒有在錄影。請先在 NX 開啟這支鏡頭的連續錄影")
            client.sync_clock()
            self._open = Sample(project, camera, person, note, client.server_time(pressed))

    def finish(self) -> None:
        with self._lock:
            sample = self._opened()
            end = self._connected().server_time(time.time())
            if end - sample.start < MIN_SECONDS:
                raise StoreError("時間太短，至少要 1 秒")
            sample.end, self._open = end, None
            self._samples.append(sample)
        self._queue.put(sample)

    def cancel(self) -> None:
        with self._lock:
            self._opened()
            self._open = None

    def retry(self, sample_id: str) -> None:
        with self._lock:
            sample = next((sample for sample in self._samples if sample.id == sample_id), None)
            if sample is None or sample.status != ERROR:
                raise NotFound("找不到這次取樣")
            self._connected()
            sample.status, sample.message = WAITING, ""
        self._queue.put(sample)

    def _opened(self) -> Sample:
        if self._open is None:
            raise StoreError("目前沒有進行中的取樣")
        return self._open

    def pending(self, project_id: str) -> int:
        """這個作業還有幾次取樣正在等錄影或下載。"""
        return sum(sample.project.id == project_id and sample.status in (WAITING, DOWNLOADING) for sample in list(self._samples))

    # ---- 下載並匯入 ----

    def _work(self) -> None:
        while (sample := self._queue.get()) and not self._stop.is_set():
            try:
                self._import(sample)
            except LoginExpired as error:
                sample.status, sample.message = ERROR, str(error)
                with self._lock:
                    self._disconnect()
            except (StoreError, NxError, NotFound) as error:
                sample.status, sample.message = ERROR, str(error)
            except Exception:
                log.exception("取樣匯入失敗")
                sample.status, sample.message = ERROR, "匯入失敗，詳細內容在執行視窗"

    def _import(self, sample: Sample) -> None:
        start, end = sample.start - BEFORE, sample.end + AFTER
        self._incoming.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self._incoming) as folder:
            clip, seconds, pause = Path(folder), 0.0, 0.0
            for delay in RETRY_DELAYS:
                sample.status = WAITING
                if self._stop.wait(delay):
                    return
                sample.status = DOWNLOADING
                client = self._connected()
                client.download(sample.camera.id, start, end, clip / "nx.mkv")
                seconds, pause = remux(clip / "nx.mkv", clip / "clip.mp4")
                if seconds >= end - start - 0.5:
                    break
            if not seconds:
                raise StoreError("NX 沒有這段時間的錄影，請確認這支鏡頭是連續錄影")
            length = sample.end - sample.start
            missing = max(client.missing_seconds(sample.camera.id, sample.start, sample.end), length - seconds)
            problems = []
            if missing >= 1:
                problems.append(f"錄影少了約 {missing:.0f} 秒")
            if pause >= 1:
                problems.append(f"畫面最長停頓 {pause:.1f} 秒")
            with (clip / "clip.mp4").open("rb") as file:
                video = sample.project.add_video(sample.title, sample.person, file, (clip / "clip.mp4").stat().st_size)
        video.update(note="、".join(problems))
        self.service.queue_video(sample.project, video)
        sample.status, sample.message = DONE, "、".join(problems)

    # ---- 畫面資料 ----

    def state(self) -> dict:
        with self._lock:
            client, live, opened = self._client, self._live, self._open
            saved = read_json(self._settings_path, {})
            return {
                "connected": client is not None,
                "server": saved.get("server", ""),
                "username": saved.get("username", ""),
                "site": client.site if client else "",
                "version": client.version if client else "",
                "cameras": [
                    {"id": camera.id, "name": camera.name, "online": camera.online, "recording": camera.recording}
                    for camera in self._cameras
                ],
                "live": live.state() if live else None,
                "open": {"project": opened.project.id, "seconds": round(client.server_time(time.time()) - opened.start, 1)} if opened and client else None,
                "samples": [
                    {
                        "id": sample.id, "title": sample.title, "project": sample.project.id, "person": sample.person,
                        "seconds": round(sample.end - sample.start), "status": sample.status, "message": sample.message,
                    }
                    for sample in reversed(self._samples)
                ],
            }  # fmt: skip


def remux(source: Path, target: Path) -> tuple[float, float]:
    """換成 mp4 容器，不重新壓縮，畫質不變；聲音不保留。回傳影片長度和相鄰畫面的最長間隔（秒）。"""
    if not source.stat().st_size:
        return 0.0, 0.0
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source), "-map", "0:v:0", "-c", "copy", "-movflags", "+faststart", str(target)]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        log.warning("ffmpeg：%s", done.stderr[-1000:])
        return 0.0, 0.0
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(target)]
    rows = subprocess.run(command, capture_output=True, text=True).stdout.replace(",", " ").split()
    times = sorted(float(row) for row in rows if row != "N/A")
    if len(times) < 2:
        return 0.0, 0.0
    return times[-1] - times[0], max(after - before for before, after in zip(times, times[1:]))

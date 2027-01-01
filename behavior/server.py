"""本機網頁伺服器。只綁定 127.0.0.1，沒有登入功能，不要直接開放到網路上。"""

from __future__ import annotations

import json
import logging
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from sop_vision.label_batch import LabelError
from sop_vision.nx import CertificateChanged, NxError

from .capture import Capture
from .daily import Daily
from .features import Features
from .service import Service
from .sop import SopError
from .store import READY, NotFound, StoreError, clean_text

log = logging.getLogger(__name__)

WEB = Path(__file__).parent / "web"
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MAX_JSON = 4 << 20
CHUNK = 1 << 18
RANGE_PATTERN = re.compile(r"bytes=(\d*)-(\d*)")

PROJECT = r"/api/projects/([a-z0-9]{8})"
VIDEO = PROJECT + r"/videos/([a-z0-9]{8})"
DAILY_RUN = r"/api/daily/runs/([a-z]+_[0-9_]+)"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # Windows 上設為 True 時，兩個程式可以同時佔用同一個埠

    def __init__(self, port: int, service: Service, capture: Capture, daily: Daily) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.service, self.capture, self.daily = service, capture, daily
        self.hosts = {f"{name}:{self.server_port}" for name in ("localhost", "127.0.0.1")}

    def handle_error(self, request, client_address) -> None:
        """瀏覽器關掉分頁時會直接中斷連線，這不是錯誤，不要在執行視窗印出一長串訊息。"""
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Server

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def log_message(self, format: str, *args) -> None:
        log.debug(format, *args)

    def _handle(self, method: str) -> None:
        url = urlsplit(self.path)
        try:
            # 擋掉其他網站借用瀏覽器對本機送出的要求。
            if self.headers.get("Host") not in self.server.hosts:
                return self._error(HTTPStatus.FORBIDDEN, "只能用 localhost 開啟")
            if method != "GET" and self.headers.get("X-Requested-With") != "behavior":
                return self._error(HTTPStatus.FORBIDDEN, "要求來源不對")
            if method == "GET" and url.path in PAGES:
                name, kind = PAGES[url.path]
                return self._file(WEB / name, kind)
            for verb, pattern, action in ROUTES:
                match = re.fullmatch(pattern, url.path)
                if match and verb == method:
                    return action(self, *match.groups(), query=parse_qs(url.query))
            self._error(HTTPStatus.NOT_FOUND, "找不到這個功能")
        except NotFound as error:
            self._error(HTTPStatus.NOT_FOUND, str(error))
        except CertificateChanged as error:
            self._error(HTTPStatus.CONFLICT, str(error))
        except (StoreError, SopError, NxError, LabelError) as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # 使用者關掉分頁，或拖動影片時取消了前一個要求
        except Exception:
            log.exception("%s %s", method, url.path)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "系統發生錯誤，詳細內容在執行視窗")

    # ---- 作業與標準流程 ----

    def list_projects(self, query) -> None:
        projects = self.server.service.workspace.projects()
        self._json([{"id": project.id, "name": project.data["name"], "videos": len(project.videos())} for project in projects])

    def create_project(self, query) -> None:
        self._json({"id": self.server.service.workspace.create(self._body().get("name")).id})

    def get_project(self, project_id, query) -> None:
        service = self.server.service
        content = service.state(service.workspace.project(project_id))
        self._json({**content, "incoming": self.server.capture.pending(project_id)})

    def save_steps(self, project_id, query) -> None:
        project = self.server.service.workspace.project(project_id)
        project.save_steps(self._body().get("steps"))
        self._json({})

    def start_training(self, project_id, query) -> None:
        service = self.server.service
        self._body()
        service.queue_training(service.workspace.project(project_id))
        self._json({})

    # ---- 影片 ----

    def add_video(self, project_id, query) -> None:
        service = self.server.service
        project = service.workspace.project(project_id)
        self.close_connection = True  # 上傳中途失敗時，連線裡還有沒讀完的內容，不能重複使用
        size = int(self.headers.get("Content-Length") or 0)
        video = project.add_video(query.get("name", [""])[0], query.get("person", [""])[0], self.rfile, size)
        service.queue_video(project, video)
        self._json({"id": video.id})

    def update_video(self, project_id, video_id, query) -> None:
        video = self.server.service.workspace.project(project_id).video(video_id)
        video.update(person=clean_text(self._body().get("person"), "作業員代號", 20, required=False))
        self._json({})

    def delete_video(self, project_id, video_id, query) -> None:
        project = self.server.service.workspace.project(project_id)
        project.delete_video(project.video(video_id))
        self._json({})

    def retry_video(self, project_id, video_id, query) -> None:
        service = self.server.service
        self._body()
        project = service.workspace.project(project_id)
        service.queue_video(project, project.video(video_id))
        self._json({})

    def get_media(self, project_id, video_id, query) -> None:
        video = self.server.service.workspace.project(project_id).video(video_id)
        media = video.info["media"]
        if not media:
            raise NotFound("影片還在準備中")
        self._file(video.folder / media, "video/webm" if media.endswith(".webm") else "video/mp4")

    def get_skeleton(self, project_id, video_id, query) -> None:
        video = self.server.service.workspace.project(project_id).video(video_id)
        if video.info["status"] != READY:
            raise StoreError("影片還沒處理完")
        features = Features.load(video.features_path)
        points = features.keypoints.astype(float).round(3)
        self._json({"times": features.times.astype(float).round(3).tolist(), "points": points.tolist()})

    def get_labels(self, project_id, video_id, query) -> None:
        self._json(self.server.service.workspace.project(project_id).video(video_id).labels)

    def save_labels(self, project_id, video_id, query) -> None:
        project = self.server.service.workspace.project(project_id)
        project.video(video_id).save_labels(self._body(), project.steps)
        self._json({})

    def suggest_labels(self, project_id, video_id, query) -> None:
        service = self.server.service
        self._body()
        project = service.workspace.project(project_id)
        self._json({"segments": service.suggest(project, project.video(video_id))})

    def get_result(self, project_id, video_id, query) -> None:
        service = self.server.service
        project = service.workspace.project(project_id)
        self._json(service.result(project, project.video(video_id)))

    # ---- 現場取樣 ----

    def get_capture(self, query) -> None:
        self._json(self.server.capture.state())

    def login(self, query) -> None:
        self.server.capture.login(self._body())
        self._json({})

    def logout(self, query) -> None:
        self._body()
        self.server.capture.logout()
        self._json({})

    def start_live(self, query) -> None:
        body = self._body()
        self.server.capture.start_live(body.get("camera"), bool(body.get("low_quality")))
        self._json({})

    def stop_live(self, query) -> None:
        self.server.capture.stop_live()
        self._json({})

    def watch_live(self, query) -> None:
        """連續傳送 JPEG，瀏覽器的 <img> 會一直更新成最新的一張。"""
        frames = self.server.capture.live.frames()
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")  # 其他網站不能嵌入現場畫面
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        for jpeg in frames:
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n")

    def begin_sample(self, project_id, query) -> None:
        self.server.capture.begin(self.server.service.workspace.project(project_id), self._body())
        self._json({})

    def finish_sample(self, query) -> None:
        self._body()
        self.server.capture.finish()
        self._json({})

    def cancel_sample(self, query) -> None:
        self.server.capture.cancel()
        self._json({})

    def retry_sample(self, sample_id, query) -> None:
        self._body()
        self.server.capture.retry(sample_id)
        self._json({})

    # ---- 每日取樣 ----

    def get_daily(self, query) -> None:
        self._json(self.server.daily.state())

    def login_daily(self, query) -> None:
        self.server.daily.login(self._body())
        self._json({})

    def logout_daily(self, query) -> None:
        self.server.daily.logout()
        self._json({})

    def save_daily(self, query) -> None:
        self.server.daily.save_settings(self._body())
        self._json({})

    def run_daily(self, query) -> None:
        self._body()
        self._json({"name": self.server.daily.run_now()})

    def get_daily_run(self, name, query) -> None:
        self._json(self.server.daily.detail(name))

    def retry_daily_run(self, name, query) -> None:
        self._body()
        self.server.daily.retry(name)
        self._json({})

    def get_daily_file(self, name, folder, filename, query) -> None:
        kind = "video/mp4" if filename.endswith(".mp4") else "image/jpeg"
        self._file(self.server.daily.file(name, folder, filename), kind)

    # ---- 傳輸 ----

    def _body(self) -> dict:
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_JSON:
            self.close_connection = True
            raise StoreError("內容太大")
        try:
            content = json.loads(self.rfile.read(size) or b"{}")
        except ValueError:
            raise StoreError("內容格式不對") from None
        if not isinstance(content, dict):
            raise StoreError("內容格式不對")
        return content

    def _json(self, content, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(content, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, text: str) -> None:
        self.close_connection = True
        self._json({"error": text}, status)

    def _file(self, path: Path, kind: str) -> None:
        """支援只要求其中一段，影片才能拖動時間軸。"""
        size = path.stat().st_size
        first, last, status = 0, size - 1, HTTPStatus.OK
        wanted = RANGE_PATTERN.fullmatch(self.headers.get("Range", ""))
        if wanted and any(wanted.groups()):
            start, end = wanted.groups()
            if start:
                first, last = int(start), min(int(end or last), last)
            else:
                first = max(size - int(end), 0)
            if first > last:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")  # 其他網站不能嵌入作業員的影像
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        with path.open("rb") as file:
            file.seek(first)
            left = last - first + 1
            while left > 0:
                chunk = file.read(min(left, CHUNK))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)


ROUTES = (
    ("GET", r"/api/projects", Handler.list_projects),
    ("POST", r"/api/projects", Handler.create_project),
    ("GET", PROJECT, Handler.get_project),
    ("PUT", PROJECT + r"/steps", Handler.save_steps),
    ("POST", PROJECT + r"/train", Handler.start_training),
    ("POST", PROJECT + r"/videos", Handler.add_video),
    ("PUT", VIDEO, Handler.update_video),
    ("DELETE", VIDEO, Handler.delete_video),
    ("POST", VIDEO + r"/retry", Handler.retry_video),
    ("GET", VIDEO + r"/media", Handler.get_media),
    ("GET", VIDEO + r"/skeleton", Handler.get_skeleton),
    ("GET", VIDEO + r"/labels", Handler.get_labels),
    ("PUT", VIDEO + r"/labels", Handler.save_labels),
    ("POST", VIDEO + r"/suggest", Handler.suggest_labels),
    ("GET", VIDEO + r"/result", Handler.get_result),
    ("GET", r"/api/capture", Handler.get_capture),
    ("POST", r"/api/capture/login", Handler.login),
    ("POST", r"/api/capture/logout", Handler.logout),
    ("POST", r"/api/capture/live", Handler.start_live),
    ("DELETE", r"/api/capture/live", Handler.stop_live),
    ("GET", r"/api/capture/live/video", Handler.watch_live),
    ("POST", PROJECT + r"/samples", Handler.begin_sample),
    ("POST", r"/api/capture/open/finish", Handler.finish_sample),
    ("DELETE", r"/api/capture/open", Handler.cancel_sample),
    ("POST", r"/api/capture/samples/([a-z0-9]{8})/retry", Handler.retry_sample),
    ("GET", r"/api/daily", Handler.get_daily),
    ("PUT", r"/api/daily", Handler.save_daily),
    ("POST", r"/api/daily/login", Handler.login_daily),
    ("DELETE", r"/api/daily/login", Handler.logout_daily),
    ("POST", r"/api/daily/runs", Handler.run_daily),
    ("GET", DAILY_RUN, Handler.get_daily_run),
    ("POST", DAILY_RUN + r"/retry", Handler.retry_daily_run),
    ("GET", DAILY_RUN + r"/(preview)/([A-Za-z0-9_-]+\.jpg)", Handler.get_daily_file),
    ("GET", DAILY_RUN + r"/(clips)/([A-Za-z0-9_-]+\.mp4)", Handler.get_daily_file),
)

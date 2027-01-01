"""連接 NX Witness 伺服器（6.1 以上，REST v4）：登入、列出鏡頭、即時影像網址、下載錄影。

官方文件：https://support.networkoptix.com/hc/en-us/articles/32766279894679
密碼只用來換取登入權杖，不保存。權杖等同密碼，不要寫進記錄檔。
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import select
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter

log = logging.getLogger(__name__)

DEFAULT_PORT = 7001
TIMEOUT = (10, 30)  # 連線、等待回應的秒數
HOST_PATTERN = re.compile(r"[A-Za-z0-9.-]+|[0-9A-Fa-f:]+")
VIDEO_TYPES = {"Camera", "NVR", "Encoder", "MultisensorCamera", "Unknown"}


class NxError(RuntimeError):
    """連線或權限問題，訊息會直接顯示給使用者。"""


class LoginExpired(NxError):
    pass


class LoginRefused(NxError):
    """帳號或密碼不對。自動登入時不要一直重試，免得帳號被鎖。"""


class CertificateChanged(NxError):
    """伺服器憑證和上次不同，可能是重裝過，也可能連到別台電腦。"""


@dataclass(frozen=True)
class Camera:
    id: str
    name: str
    status: str

    @property
    def online(self) -> bool:
        return self.status in ("Online", "Recording")

    @property
    def recording(self) -> bool:
        return self.status == "Recording"


def parse_address(text: str, default_port: int = DEFAULT_PORT) -> tuple[str, int]:
    """接受「192.168.1.10」「192.168.1.10:7001」「https://主機:7001」。"""
    text = text.strip()
    if text.lower().startswith("http://"):
        raise NxError("請用 https 連線，http 會讓密碼以明文傳送")
    try:
        url = urlsplit(text if "://" in text else f"https://{text}")
        scheme, host, port = url.scheme, url.hostname or "", url.port or default_port
    except ValueError:
        scheme, host, port = "", "", 0
    if scheme != "https" or not HOST_PATTERN.fullmatch(host):
        raise NxError("伺服器位址格式不對，請填 IP 或主機名稱，例如 192.168.1.10")
    return host, port


def fetch_fingerprint(host: str, port: int) -> str:
    try:
        pem = ssl.get_server_certificate((host, port), timeout=TIMEOUT[0])
    except OSError:
        raise NxError(f"連不到 {host}:{port}，請確認位址、網路和防火牆") from None
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest()


class PinnedAdapter(HTTPAdapter):
    """NX 和 Synology 預設使用自簽憑證，無法用一般方式驗證，改為只接受指紋相同的憑證。"""

    def __init__(self, fingerprint: str) -> None:
        self._fingerprint = fingerprint
        super().__init__()

    def init_poolmanager(self, *args, **options) -> None:
        super().init_poolmanager(*args, assert_fingerprint=self._fingerprint, **options)


class Stream:
    """一支鏡頭的即時影像，用 url 就能以 OpenCV 開啟，用完要 close()。

    NX 的即時影像是加密的（rtsps），但 OpenCV 在 Windows 附的 FFmpeg 不支援加密。
    所以由這裡連到 NX 並核對憑證，解密後只從本機（127.0.0.1）轉給 OpenCV。
    """

    IDLE_SECONDS = 15  # 這麼久沒有資料就斷開，讓讀取端重新連線

    def __init__(self, server: tuple[str, int], fingerprint: str, path: str) -> None:
        self._server, self._fingerprint = server, fingerprint
        self._context = ssl.create_default_context()
        self._context.check_hostname = False  # 自簽憑證，改用指紋核對
        self._context.verify_mode = ssl.CERT_NONE
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"rtsp://127.0.0.1:{self._listener.getsockname()[1]}/{path}"  # 裡面有登入權杖，不可以顯示或記錄
        threading.Thread(target=self._accept, name="nx-stream", daemon=True).start()

    def close(self) -> None:
        self._listener.close()

    def _accept(self) -> None:
        while True:
            try:
                local, _ = self._listener.accept()
            except OSError:  # 已經 close()
                return
            threading.Thread(target=self._forward, args=(local,), name="nx-stream", daemon=True).start()

    def _forward(self, local: socket.socket) -> None:
        try:
            with local, socket.create_connection(self._server, timeout=TIMEOUT[0]) as plain:
                with self._context.wrap_socket(plain) as remote:
                    if hashlib.sha256(remote.getpeercert(True)).hexdigest() != self._fingerprint:
                        log.warning("NX 影像連線的憑證和登入時不同，已中止")
                        return
                    local.settimeout(self.IDLE_SECONDS)
                    self._copy(local, remote)
        except OSError:
            pass  # 任一邊斷線都直接結束，由讀取端重新連線

    def _copy(self, local: socket.socket, remote: ssl.SSLSocket) -> None:
        remote.setblocking(False)
        while ready := select.select([local, remote], [], [], self.IDLE_SECONDS)[0]:
            if local in ready:
                request = local.recv(1 << 16)
                if not request:
                    return
                remote.settimeout(self.IDLE_SECONDS)
                remote.sendall(request)
                remote.setblocking(False)
            while True:  # 加密層可能已經收下好幾段資料，要一次讀完，不能只看 select
                try:
                    data = remote.recv(1 << 16)
                except ssl.SSLWantReadError:
                    break
                if not data:
                    return
                local.sendall(data)


class NxClient:
    def __init__(self, address: str, known_fingerprint: str = "") -> None:
        """known_fingerprint 是上次連線時記下的憑證指紋；空白代表第一次連線。"""
        self.host, self.port = parse_address(address)
        self.fingerprint = fetch_fingerprint(self.host, self.port)
        if known_fingerprint and known_fingerprint != self.fingerprint:
            raise CertificateChanged("NX 伺服器的憑證和上次連線時不同")
        self._netloc = f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"
        self._token = ""
        self._clock_offset = 0.0
        self.site = self.version = ""
        self._session = requests.Session()
        self._session.trust_env = False  # 內網伺服器，不要經過系統代理
        self._session.verify = False  # 由 PinnedAdapter 核對指紋
        self._session.mount("https://", PinnedAdapter(self.fingerprint))

    @property
    def address(self) -> str:
        return self._netloc

    def login(self, username: str, password: str) -> None:
        self.sync_clock()  # 不需要登入，先確認版本
        body = {"username": username, "password": password, "setCookie": False}
        response = self._request("POST", "login/sessions", json=body)
        if response.status_code in (401, 403, 422):
            raise LoginRefused("登入失敗，請確認帳號和密碼。雲端帳號不能使用，請在 NX 建立本機帳號")
        self._token = self._json(response).get("token", "")
        if not self._token:
            raise NxError("登入失敗，NX 沒有回傳登入權杖")
        self._session.headers["Authorization"] = f"Bearer {self._token}"

    def logout(self) -> None:
        if self._token:
            try:
                self._session.delete(self._url("login/sessions/current"), timeout=5)
            except requests.RequestException:
                pass  # 連不到伺服器時，權杖會自行過期
            self._token = ""
            self._session.headers.pop("Authorization", None)
        self._session.close()

    def sync_clock(self) -> None:
        """錄影的時間以 NX 為準，這台電腦的時鐘可能差好幾秒，所以記下兩者的差距。"""
        before = time.time()
        response = self._request("GET", "site/info")
        if response.status_code == 404:
            raise NxError("這台 NX 沒有 REST v4，本程式需要 NX Witness 6.1 以上")
        info = self._json(response)
        self.site, self.version = str(info.get("name", "")), str(info.get("version", ""))
        if info.get("synchronizedTimeMs"):
            self._clock_offset = int(info["synchronizedTimeMs"]) / 1000 - (before + time.time()) / 2

    def server_time(self, local: float) -> float:
        """把這台電腦的時間（time.time()）換算成 NX 的時間。"""
        return local + self._clock_offset

    def cameras(self) -> list[Camera]:
        response = self._request("GET", "devices", params={"_with": "id,name,status,deviceType"})
        found = [
            Camera(str(row["id"]).strip("{}"), str(row.get("name", "")), str(row.get("status", "")))
            for row in self._json(response)
            if row.get("deviceType", "Unknown") in VIDEO_TYPES
        ]
        return sorted(found, key=lambda camera: camera.name)

    def open_stream(self, camera_id: str, low_quality: bool = False) -> Stream:
        path = f"{camera_id}?stream={int(low_quality)}&_sessionToken={self._token}"
        return Stream((self.host, self.port), self.fingerprint, path)

    def download(self, camera_id: str, start: float, end: float, target: Path) -> None:
        """下載一段原始錄影（不轉檔）。NX 會從 start 之前最近的關鍵畫面開始。"""
        params = {"positionMs": round(start * 1000), "durationMs": round((end - start) * 1000), "stream": "primary"}
        with self._request("GET", f"devices/{camera_id}/media.mkv", params=params, stream=True) as response:
            if response.status_code == 403:
                raise NxError("這個帳號沒有觀看錄影的權限")
            self._check(response)
            try:
                with target.open("wb") as file:
                    for chunk in response.iter_content(1 << 20):
                        file.write(chunk)
            except requests.RequestException:
                raise NxError("下載錄影時連線中斷") from None

    def recorded(self, camera_id: str, start: float, end: float) -> list[tuple[float, float]]:
        """這段時間裡有錄影的各個時段，依時間排序，彼此不重疊。"""
        params = {"startTimeMs": round(start * 1000), "endTimeMs": round(end * 1000), "quality": "high"}
        chunks = self._json(self._request("GET", f"devices/{camera_id}/footage", params=params))
        found = []
        for chunk in chunks:
            begin, length = int(chunk["startTimeMs"]) / 1000, int(chunk.get("durationMs") or 0) / 1000
            found.append((begin, begin + length if length > 0 else math.inf))  # 沒有長度代表正在錄
        periods: list[tuple[float, float]] = []
        for begin, finish in sorted(found):
            begin, finish = max(begin, start), min(finish, end)
            if periods and begin <= periods[-1][1]:
                periods[-1] = (periods[-1][0], max(finish, periods[-1][1]))
            elif finish > begin:
                periods.append((begin, finish))
        return periods

    def missing_seconds(self, camera_id: str, start: float, end: float) -> float:
        """這段時間裡沒有錄到的秒數。下載的影片會把缺口接起來，光看影片看不出來。"""
        return end - start - sum(finish - begin for begin, finish in self.recorded(camera_id, start, end))

    def _url(self, path: str) -> str:
        return f"https://{self._netloc}/rest/v4/{path}"

    def _request(self, method: str, path: str, **options) -> requests.Response:
        try:
            response = self._session.request(method, self._url(path), timeout=TIMEOUT, **options)
        except requests.RequestException as error:
            # 不附上原始錯誤，裡面可能有網址或表頭。
            raise NxError(f"連不到 NX 伺服器（{type(error).__name__}）") from None
        if response.status_code == 401 and self._token:
            raise LoginExpired("NX 的登入已過期，請重新登入")
        return response

    def _json(self, response: requests.Response):
        self._check(response)
        try:
            return response.json()
        except ValueError:
            raise NxError("NX 的回應格式不對，請確認位址是 NX 伺服器") from None

    def _check(self, response: requests.Response) -> None:
        if response.status_code == 403:
            raise NxError("這個帳號的權限不足")
        if not response.ok:
            raise NxError(f"NX 回報錯誤（HTTP {response.status_code}）")

"""連接 Synology Surveillance Station：登入、列出鏡頭、查錄影時段、匯出錄影。

依據官方文件 Surveillance Station Web API 3.11。方法名稱和 NxClient 相同，每日取樣可以直接換用。
帳號、密碼和 session ID 一律放在 POST 內容，不放在網址，才不會留在伺服器或代理的紀錄裡。
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
import zipfile
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

from .nx import (
    TIMEOUT, Camera, CertificateChanged, LoginRefused, NxError, PinnedAdapter, fetch_fingerprint, parse_address,
)  # fmt: skip

log = logging.getLogger(__name__)

DEFAULT_PORT = 5001  # DSM 的 https 埠
AUTH, INFO = "SYNO.API.Auth", "SYNO.SurveillanceStation.Info"
CAMERA, RECORDING = "SYNO.SurveillanceStation.Camera", "SYNO.SurveillanceStation.Recording"
SESSION = "SurveillanceStation"

LOGIN_PROBLEMS = {
    400: "帳號或密碼不對",
    401: "這個帳號已停用",
    402: "這個帳號沒有使用 Surveillance Station 的權限",
    407: "登入失敗太多次，這台電腦的 IP 已被 DSM 封鎖",
    408: "密碼已過期",
    409: "密碼已過期",
    410: "這個帳號要先登入 DSM 改過密碼",
    411: "帳號已被鎖定",
}
TWO_STEP = {403, 404, 406}
SESSION_LOST = {106, 119}  # 閒置太久。107 是同一帳號在別處登入，不要自動搶回來

CAMERA_NORMAL, CAMERA_DELETED = 1, 2
PAGE = 500
# List 依時間篩選時，可能不含「開始得比較早、但還沒錄完」的那一筆，所以往前多查一段。
LONGEST_FILE_SECONDS = 3 * 3600
JOIN_SECONDS = 5  # 連續錄影會切成很多個檔案，中間的小縫不算中斷
POLL_SECONDS = 2.0  # 文件要求 20 秒內要回報一次，否則匯出會被取消
STALLED_SECONDS = 300


class SynologyClient:
    def __init__(self, address: str, known_fingerprint: str = "") -> None:
        """known_fingerprint 是上次連線時記下的憑證指紋；空白代表第一次連線。"""
        self.host, self.port = parse_address(address, DEFAULT_PORT)
        self.fingerprint = fetch_fingerprint(self.host, self.port)
        if known_fingerprint and known_fingerprint != self.fingerprint:
            raise CertificateChanged("Synology 的憑證和上次連線時不同")
        self._netloc = f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"
        self._apis: dict[str, dict] = {}
        self._secrets: dict[str, str] = {}  # _sid 和 SynoToken，等同密碼，不可以顯示或記錄
        self._account = ("", "")
        self._clock_offset = 0.0
        self.site = self.version = ""
        self._session = requests.Session()
        self._session.trust_env = False  # 內網伺服器，不要經過系統代理
        self._session.verify = False  # 由 PinnedAdapter 核對指紋
        self._session.mount("https://", PinnedAdapter(self.fingerprint))

    @property
    def address(self) -> str:
        return self._netloc

    # ---- 登入 ----

    def login(self, username: str, password: str) -> None:
        self._find_apis()
        self._account = (username, password)
        self._login()
        info = self._call(INFO, "GetInfo", 5)
        version = info.get("version") or {}
        self.version = ".".join(str(version.get(key, "")) for key in ("major", "minor", "build")).strip(".")
        self.site = f"Surveillance Station（{self.host}）"

    def _find_apis(self) -> None:
        """各 API 的路徑和版本依 DSM 版本而不同，要先查。這一步不需要登入，順便對時。"""
        before = time.time()
        query = {"api": "SYNO.API.Info", "method": "Query", "version": 1, "query": f"{AUTH},{INFO},{CAMERA},{RECORDING}"}
        response = self._post("query.cgi", query)
        self._apis = self._data(response)
        if AUTH not in self._apis:
            raise NxError("這台主機沒有 DSM 的登入服務，請確認位址是 Synology NAS")
        if CAMERA not in self._apis or RECORDING not in self._apis:
            raise NxError("這台 NAS 沒有安裝或沒有啟用 Surveillance Station")
        try:
            server = parsedate_to_datetime(response.headers["Date"]).timestamp()
            self._clock_offset = server + 0.5 - (before + time.time()) / 2  # Date 只到秒，取中間值
        except (KeyError, TypeError, ValueError):
            log.warning("NAS 沒有回報時間，錄影時間以這台電腦的時鐘為準")

    def _login(self) -> None:
        self._forget()
        username, password = self._account
        body = {"account": username, "passwd": password, "session": SESSION, "format": "sid", "enable_syno_token": "yes"}
        response = self._post(self._apis[AUTH]["path"], self._head(AUTH, "login", 6) | body)
        reply = self._json(response)
        if not reply.get("success"):
            code = _error_code(reply)
            if code in TWO_STEP:
                raise LoginRefused("這個帳號啟用了兩步驟驗證，無法自動登入。請另外建立一個只能看錄影的專用帳號")
            if code in LOGIN_PROBLEMS:
                raise LoginRefused(f"登入失敗：{LOGIN_PROBLEMS[code]}")
            raise NxError(f"登入失敗（錯誤碼 {code}）")
        data = reply.get("data") or {}
        if not data.get("sid"):
            raise NxError("登入失敗，NAS 沒有回傳 session ID")
        self._secrets = {"_sid": data["sid"]}
        if data.get("synotoken"):  # DSM 開啟 CSRF 防護時，每個要求都要附上。文件寫的是參數，DSM 網頁用的是表頭
            self._secrets["SynoToken"] = self._session.headers["X-SYNO-TOKEN"] = data["synotoken"]

    def _forget(self) -> None:
        self._secrets = {}
        self._session.headers.pop("X-SYNO-TOKEN", None)

    def logout(self) -> None:
        if self._secrets:
            try:
                self._post(self._apis[AUTH]["path"], self._head(AUTH, "logout", 6) | {"session": SESSION} | self._secrets)
            except NxError:
                pass  # 連不到 NAS 時，session 會自行過期
            self._forget()
        self._account = ("", "")
        self._session.close()

    def server_time(self, local: float) -> float:
        """把這台電腦的時間（time.time()）換算成 NAS 的時間。"""
        return local + self._clock_offset

    # ---- 鏡頭和錄影 ----

    def cameras(self) -> list[Camera]:
        found = [
            Camera(str(row["id"]), str(row.get("newName") or row.get("name") or row["id"]), "Online" if row.get("status") == CAMERA_NORMAL else "Offline")
            for row in self._call(CAMERA, "List", 9, basic=True).get("cameras", [])
            if row.get("status") != CAMERA_DELETED
        ]
        return sorted(found, key=lambda camera: camera.name)

    def recorded(self, camera_id: str, start: float, end: float) -> list[tuple[float, float]]:
        """這段時間裡有錄影的各個時段，依時間排序，彼此不重疊。"""
        periods: list[tuple[float, float]] = []
        for begin, finish in sorted(self._files(camera_id, start - LONGEST_FILE_SECONDS, end)):
            begin, finish = max(begin, start), min(finish, end)
            if finish <= begin:
                continue
            if periods and begin <= periods[-1][1] + JOIN_SECONDS:
                periods[-1] = (periods[-1][0], max(finish, periods[-1][1]))
            else:
                periods.append((begin, finish))
        return periods

    def _files(self, camera_id: str, start: float, end: float) -> list[tuple[float, float]]:
        """每個錄影檔的開始和結束時間。只有第 5 版的 List 寫明會回傳這兩個時間（文件 2.3.59.3）。"""
        found: list[tuple[float, float]] = []
        offset = 0
        while True:
            data = self._call(
                RECORDING, "List", 5,
                cameraIds=str(camera_id), fromTime=math.floor(start), toTime=math.ceil(end), offset=offset, limit=PAGE,
            )  # fmt: skip
            rows = data.get("events") or data.get("recordings") or []
            for row in rows:
                if "startTime" not in row or "stopTime" not in row:
                    raise NxError("這個版本的 Surveillance Station 沒有提供錄影的起訖時間，請先更新")
                begin, finish = float(row["startTime"]), float(row["stopTime"])
                found.append((begin, finish if finish > begin else math.inf))  # 沒有結束時間代表正在錄
            offset += len(rows)
            if len(rows) < PAGE:
                return found

    def download(self, camera_id: str, start: float, end: float, target: Path) -> None:
        """把一段時間的錄影匯出成一個檔案。NAS 會先把跨檔案的錄影接起來，完成後再下載。"""
        task = self._call(
            RECORDING, "RangeExport", 6,
            camId=int(camera_id), fromTime=math.floor(start), toTime=math.ceil(end), fileName="clip",
        ).get("dlid")  # fmt: skip
        if task is None:
            raise NxError("NAS 沒有開始匯出錄影")
        suffix = self._wait_for_export(task)
        packed = target.with_name(target.name + ".zip")
        try:
            self._save(self._head(RECORDING, "OnRangeExportDone", 6) | _encode(dlid=task, fileName="clip"), packed if suffix == "zip" else target)
            if suffix == "zip":
                _unpack_longest(packed, target)
        finally:
            packed.unlink(missing_ok=True)

    def _wait_for_export(self, task: int) -> str:
        """回傳 mp4 或 zip。錄影中途換過解析度或編碼時，NAS 會改給 zip。"""
        last, changed = None, time.monotonic()
        while True:
            state = self._call(RECORDING, "GetRangeExportProgress", 6, dlid=task)
            progress = state.get("progress", -1)
            if progress < 0:
                raise NxError("NAS 匯出錄影失敗")
            if progress >= 100:
                return str(state.get("fileExt") or "mp4").lower()
            if progress != last:
                last, changed = progress, time.monotonic()
            elif time.monotonic() - changed > STALLED_SECONDS:
                raise NxError(f"NAS 匯出錄影停在 {progress}%，已放棄")
            time.sleep(POLL_SECONDS)

    def _save(self, body: dict, target: Path) -> None:
        with self._post(self._apis[RECORDING]["path"], body | self._secrets, stream=True) as response:
            self._check_http(response)
            if "json" in response.headers.get("Content-Type", "").lower() or "text/" in response.headers.get("Content-Type", "").lower():
                self._data(response)  # 失敗時回的是錯誤訊息，不是影片
                raise NxError("NAS 沒有回傳錄影檔")
            try:
                with target.open("wb") as file:
                    for chunk in response.iter_content(1 << 20):
                        file.write(chunk)
            except requests.RequestException:
                raise NxError("下載錄影時連線中斷") from None

    # ---- 傳送要求 ----

    def _head(self, api: str, method: str, version: int) -> dict:
        """用文件寫的版本；NAS 不支援時，改用它支援範圍內最接近的版本。"""
        supported = self._apis[api]
        return {"api": api, "method": method, "version": max(min(version, supported["maxVersion"]), supported["minVersion"])}

    def _call(self, api: str, method: str, version: int, **values) -> dict:
        body = self._head(api, method, version) | _encode(**values)
        path = self._apis[api]["path"]
        reply = self._json(self._post(path, body | self._secrets))
        if not reply.get("success") and _error_code(reply) in SESSION_LOST:
            self._login()
            reply = self._json(self._post(path, body | self._secrets))
        return self._unwrap(reply)

    def _post(self, path: str, body: dict, stream: bool = False) -> requests.Response:
        try:
            # 不跟隨重新導向，免得帳號密碼被轉送到別的位址或 http。
            return self._session.post(f"https://{self._netloc}/webapi/{path}", data=body, timeout=TIMEOUT, stream=stream, allow_redirects=False)
        except requests.RequestException as error:
            # 不附上原始錯誤，裡面可能有要求的內容。
            raise NxError(f"連不到 Synology（{type(error).__name__}）") from None

    def _data(self, response: requests.Response) -> dict:
        return self._unwrap(self._json(response))

    def _json(self, response: requests.Response) -> dict:
        self._check_http(response)
        try:
            reply = response.json()
        except ValueError:
            reply = None
        if not isinstance(reply, dict):
            raise NxError("回應格式不對，請確認位址和埠號是 Synology DSM")
        return reply

    @staticmethod
    def _unwrap(reply: dict) -> dict:
        if reply.get("success"):
            return reply.get("data") or {}
        code = _error_code(reply)
        if code == 105:
            raise NxError("這個帳號的權限不足，需要能觀看錄影和下載錄影")
        if code in (102, 103, 104):
            raise NxError(f"這個版本的 Surveillance Station 沒有需要的功能，請先更新（錯誤碼 {code}）")
        raise NxError(f"Surveillance Station 回報錯誤（錯誤碼 {code}）")

    @staticmethod
    def _check_http(response: requests.Response) -> None:
        if not response.ok:
            raise NxError(f"Synology 回報錯誤（HTTP {response.status_code}）")


def _encode(**values) -> dict[str, str]:
    """entry.cgi 的參數是 JSON：字串要加引號，否則單一鏡頭編號會被當成數字。"""
    return {key: json.dumps(value) for key, value in values.items()}


def _error_code(reply: dict) -> int:
    return int((reply.get("error") or {}).get("code", 100))


def _unpack_longest(packed: Path, target: Path) -> None:
    try:
        with zipfile.ZipFile(packed) as archive:
            videos = [item for item in archive.infolist() if item.filename.lower().endswith((".mp4", ".avi", ".mkv"))]
            if not videos:
                raise NxError("NAS 匯出的壓縮檔裡沒有影片")
            with archive.open(max(videos, key=lambda item: item.file_size)) as source, target.open("wb") as file:
                shutil.copyfileobj(source, file, 1 << 20)
    except zipfile.BadZipFile:
        raise NxError("NAS 匯出的壓縮檔不完整") from None
    if len(videos) > 1:
        log.info("這段錄影中途換過畫質，只取最長的一段")

"""每日取樣：每天固定時間登入 NX Witness 或 Synology Surveillance Station，從錄影平均取出幾段短片，抽圖並預標，供人工修正後訓練骨架模型。

樣本取自錄影而不是即時影像，所以可以白天錄、晚上處理；系統沒開的日子，之後也能補做。
"""

from __future__ import annotations

import logging
import random
import re
import shutil
import threading
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from math import ceil
from pathlib import Path

from sop_vision import secret
from sop_vision.auto_dataset import FIX_SUFFIX, make_fix_batch
from sop_vision.config import ConfigError
from sop_vision.label_batch import PERSON_CODE_PATTERN, SURE, LabelBatch, LabelError
from sop_vision.nx import CertificateChanged, LoginRefused, NxClient, NxError
from sop_vision.perception import PersonPerception
from sop_vision.synology import SynologyClient
from sop_vision.video import VideoError

from .bursts import Models, extract_bursts
from .capture import remux
from .features import Stopped
from .live import PARTS
from .service import Service, probe
from .store import ERROR, QUEUED, NotFound, StoreError, read_json, write_json

log = logging.getLogger(__name__)

RUNNING, DONE = "running", "done"

NX, SYNOLOGY = "nx", "synology"  # 錄影來源

DEFAULTS = {
    "source": NX, "server": "", "username": "", "secret": "", "fingerprint": "", "site": "", "cameras": [],
    "enabled": False, "enabled_at": 0.0, "run_at": "18:30", "start": "08:00", "end": "17:30", "weekdays": [0, 1, 2, 3, 4],
    "per_day": 20, "minutes": 30, "fps": 15, "target": 1000,
}  # fmt: skip
LIMITS = {"per_day": ("每天的段數", 1, 20), "minutes": ("每段的分鐘數", 1, 30), "fps": ("每秒取樣張數", 1, 30), "target": ("每天的張數", 1, 5000)}
TIME_PATTERN = re.compile(r"([01]\d|2[0-3]):[0-5]\d")

CATCH_UP_DAYS = 3
CHECK_SECONDS = 20
RETRY_SECONDS, MAX_TRIES = 600, 6  # NX 暫時連不到時，每 10 分鐘再試一次
SPOT_TRIES = 3  # 拍不到人時，在附近換幾個時間再試
MIN_CLIP_SECONDS = 2.0
MIN_FREE_BYTES = 10 << 30  # 30 分鐘的短片可能有好幾 GB，每段下載前都檢查

LABEL_SIZE, LABEL_CONF = 1280, 0.4  # 大模型用較高的解析度，遠處的人也標得到
SPARE = 1.25


def connect(source: str, server: str, fingerprint: str) -> NxClient | SynologyClient:
    """兩種來源的用法相同，錯誤也都是 NxError。"""
    return (SynologyClient if source == SYNOLOGY else NxClient)(server, fingerprint)


def period_of(settings: dict, day: date) -> tuple[datetime, datetime]:
    """某一天的取樣時段。結束早於開始代表跨過午夜的夜班，算在開始的那一天。"""
    start, end = (datetime.combine(day, datetime.strptime(settings[key], "%H:%M").time()) for key in ("start", "end"))
    return start, end if end > start else end + timedelta(days=1)


def day_for(settings: dict, moment: datetime) -> date:
    """在這個時間執行時，最近一個已經結束的取樣時段是哪一天的。"""
    day = moment.date()
    while period_of(settings, day)[1] > moment:
        day -= timedelta(days=1)
    return day


def recent_period(settings: dict, now: datetime) -> tuple[datetime, datetime]:
    """立即試跑用的時段：今天已經過了一段時間就用今天，否則用前一天。"""
    day = now.date()
    while True:
        start, end = period_of(settings, day)
        until = min(end, now - timedelta(minutes=1))
        if until - start >= min(timedelta(minutes=30), (end - start) / 2):
            return start, until
        day -= timedelta(days=1)


def _moment(settings: dict, day: date) -> datetime:
    return datetime.combine(day, datetime.strptime(settings["run_at"], "%H:%M").time())


def due_days(settings: dict, done: set[str], now: datetime) -> list[date]:
    """該取樣而還沒做的日子。啟用以前的不補。"""
    found = []
    for back in range(CATCH_UP_DAYS, -1, -1):
        moment = _moment(settings, now.date() - timedelta(days=back))
        if settings["enabled_at"] < moment.timestamp() and moment <= now:
            day = day_for(settings, moment)
            if day.weekday() in settings["weekdays"] and daily_name(day) not in done:
                found.append(day)
    return found


def next_moment(settings: dict, now: datetime) -> datetime | None:
    for ahead in range(9):
        moment = _moment(settings, now.date() + timedelta(days=ahead))
        if moment > now and day_for(settings, moment).weekday() in settings["weekdays"]:
            return moment
    return None


def daily_name(day: date) -> str:
    return f"daily_{day:%Y%m%d}"


def plan_clips(periods: list[tuple[float, float]], count: int, seconds: float, rng: random.Random) -> list[list[float]]:
    """排出每段短片的開始時間，附上拍不到人時可以改試的時間。

    先把有錄影的時間切成放得下一段短片的格子，再依先後分成幾組，每組隨機挑幾格。
    一格只用一次，所以短片再長也不會互相重疊。
    """
    cells = []
    for begin, finish in periods:
        fit = int((finish - begin) // seconds)
        cells += [(begin + number * (finish - begin) / fit, (finish - begin) / fit) for number in range(fit)]
    count = min(count, len(cells))
    groups = [cells[index * len(cells) // count : (index + 1) * len(cells) // count] for index in range(count)]
    return [
        [begin + rng.random() * (size - seconds) for begin, size in rng.sample(group, min(SPOT_TRIES, len(group)))]
        for group in groups
    ]


def goal_for(settings: dict, done: int, left: int) -> int:
    """這段短片要選幾張。平常多抓四分之一；前面有短片拍不到人時，由剩下的 left 段補足。試跑時 left 是 0。"""
    usual = ceil(settings["target"] * SPARE / settings["per_day"])
    return max(usual, ceil((settings["target"] - done) / left)) if left else usual


def share_out(total: int, count: int) -> list[int]:
    """把每天的段數平均分給各支鏡頭，除不盡時前面的鏡頭多一段。"""
    return [total // count + (index < total % count) for index in range(count)]


class Daily:
    def __init__(self, service: Service, labeling: Path, labeler: str) -> None:
        self.service, self.labeling, self.labeler = service, labeling, labeler
        self._settings_path = service.workspace.root / "daily.json"
        self._runs_path = service.workspace.root / "daily_runs.json"
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._progress: dict = {}
        self._thread = threading.Thread(target=self._watch, name="daily", daemon=True)

    def start(self) -> None:
        for name, run in self._runs().items():
            if run["status"] in (QUEUED, RUNNING):  # 上次做到一半就關掉了，已經下載的短片不會重做
                self._submit(name)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()

    # ---- 設定 ----

    def _settings(self) -> dict:
        saved = read_json(self._settings_path, {})
        return {key: saved.get(key, value) for key, value in DEFAULTS.items()}

    def _runs(self) -> dict[str, dict]:
        return read_json(self._runs_path, {})

    def login(self, content: dict) -> None:
        """確認登入成功後才保存。密碼加密存放，因為每天執行時沒有人可以輸入。"""
        server, username = str(content.get("server") or "").strip(), str(content.get("username") or "").strip()
        password, source = str(content.get("password") or ""), content.get("source", NX)
        if source not in (NX, SYNOLOGY):
            raise StoreError("不支援這種錄影來源")
        if not (server and username and password):
            raise StoreError("伺服器位址、帳號和密碼都要填")
        before = self._settings()
        same = (before["source"], before["server"]) == (source, server)
        client = connect(source, server, before["fingerprint"] if same and not content.get("trust") else "")
        try:
            client.login(username, password)
            found = client.cameras()
        finally:
            client.logout()
        with self._lock:
            settings = self._settings()
            old = {camera["id"]: camera for camera in settings["cameras"]}
            number = max((int(camera["code"].removeprefix("cam")) for camera in old.values()), default=0)
            cameras = []
            for camera in found:
                kept = old.get(camera.id)
                if kept is None:
                    number += 1
                    kept = {"id": camera.id, "code": f"cam{number}", "person": "", "use": False}
                cameras.append(kept | {"name": camera.name})
            settings |= {
                "source": source, "server": server, "username": username, "secret": secret.protect(password),
                "fingerprint": client.fingerprint, "site": client.site, "cameras": cameras,
                "enabled": settings["enabled"] and any(camera["use"] for camera in cameras),
            }  # fmt: skip
            write_json(self._settings_path, settings)

    def logout(self) -> None:
        with self._lock:
            write_json(self._settings_path, self._settings() | {"secret": "", "enabled": False})

    def save_settings(self, content: dict) -> None:
        changes: dict = {"enabled": content.get("enabled") is True}
        for key, label in (("run_at", "取樣時間"), ("start", "時段開始"), ("end", "時段結束")):
            changes[key] = str(content.get(key) or "")
            if not TIME_PATTERN.fullmatch(changes[key]):
                raise StoreError(f"{label}要填")
        for key, (label, low, high) in LIMITS.items():
            value = content.get(key)
            if not isinstance(value, int) or not low <= value <= high:
                raise StoreError(f"{label}要填 {low}～{high} 的整數")
            changes[key] = value
        changes["weekdays"] = [day for day in range(7) if day in (content.get("weekdays") or [])]
        rows = {row.get("id"): row for row in content.get("cameras") or []}
        with self._lock:
            settings = self._settings()
            changes["cameras"] = []
            for camera in settings["cameras"]:
                row = rows.get(camera["id"], {})
                person = str(row.get("person") or "").strip()
                if person and (len(person) > 20 or not PERSON_CODE_PATTERN.fullmatch(person)):
                    raise StoreError(f"作業員代號「{person}」只能用英數和連字號，例如 op1")
                changes["cameras"].append(camera | {"use": row.get("use") is True, "person": person})
            if changes["enabled"]:
                if not changes["weekdays"]:
                    raise StoreError("至少選一個星期幾")
                self._check_ready(settings | changes)
                if sum(camera["use"] for camera in changes["cameras"]) > changes["per_day"]:
                    raise StoreError("選的鏡頭比每天的段數多，會有鏡頭分不到，請增加段數或減少鏡頭")
                if not settings["enabled"]:
                    changes["enabled_at"] = time.time()
            write_json(self._settings_path, settings | changes)

    @staticmethod
    def _check_ready(settings: dict) -> None:
        if not settings["secret"]:
            raise StoreError("還沒連上 NX Witness")
        if not any(camera["use"] for camera in settings["cameras"]):
            raise StoreError("至少選一支鏡頭")
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise StoreError("取樣需要 ffmpeg，請先安裝：winget install --id Gyan.FFmpeg -e，再重新啟動系統")

    # ---- 排程 ----

    def _watch(self) -> None:
        while not self._stop.wait(CHECK_SECONDS):
            try:
                self._check(datetime.now())
            except Exception:
                log.exception("每日取樣排程發生錯誤")

    def _check(self, now: datetime) -> None:
        with self._lock:
            settings, runs = self._settings(), self._runs()
            if settings["enabled"]:
                for day in due_days(settings, set(runs), now):
                    self._add(daily_name(day), *period_of(settings, day), manual=False)
            for name, run in runs.items():
                if run["status"] == ERROR and run["next_try"] and run["next_try"] <= now.timestamp():
                    self._update(name, status=QUEUED, next_try=0)
                    self._submit(name)

    def run_now(self) -> str:
        with self._lock:
            settings, now = self._settings(), datetime.now()
            self._check_ready(settings)
            if any(run["status"] in (QUEUED, RUNNING) for run in self._runs().values()):
                raise StoreError("已經有一次取樣在進行，完成後再試")
            name = f"manual_{now:%Y%m%d_%H%M%S}"
            self._add(name, *recent_period(settings, now), manual=True)
            return name

    def retry(self, name: str) -> None:
        with self._lock:
            if self._run(name)["status"] != ERROR:
                raise StoreError("這次取樣沒有失敗，不需要重試")
            self._check_ready(self._settings())
            self._update(name, status=QUEUED, tries=0, next_try=0, message="")
            self._submit(name)

    def _run(self, name: str) -> dict:
        run = self._runs().get(name)
        if run is None:
            raise NotFound("找不到這次取樣")
        return run

    def _add(self, name: str, start: datetime, end: datetime, manual: bool) -> None:
        run = {
            "start": start.timestamp(), "end": end.timestamp(), "manual": manual, "added": time.time(),
            "status": QUEUED, "message": "", "tries": 0, "next_try": 0, "clips": 0, "images": 0, "people": 0, "bytes": 0,
        }  # fmt: skip
        write_json(self._runs_path, self._runs() | {name: run})
        self._submit(name)

    def _update(self, name: str, **changes) -> None:
        with self._lock:
            runs = self._runs()
            runs[name] |= changes
            write_json(self._runs_path, runs)

    def _submit(self, name: str) -> None:
        self.service.submit(lambda job: self._execute(name))

    # ---- 取樣 ----

    def _execute(self, name: str) -> None:
        run, again = self._run(name), False
        self._update(name, status=RUNNING, message="")
        try:
            problems = self._sample(name, run, self._settings())
            self._update(name, status=DONE, message="、".join(problems))
            log.info("%s 取樣完成", name)
            return
        except Stopped:
            raise
        except NxError as error:
            message, again = str(error), not isinstance(error, (LoginRefused, CertificateChanged))
        except (StoreError, LabelError, ConfigError, secret.SecretError) as error:
            message = str(error)
        except Exception:
            log.exception("%s 取樣失敗", name)
            message = "取樣失敗，詳細內容在執行視窗"
        finally:
            self._progress = {}
        tries = run["tries"] + 1
        again = again and not run["manual"] and tries < MAX_TRIES
        self._update(name, status=ERROR, message=message, tries=tries, next_try=time.time() + RETRY_SECONDS if again else 0)
        log.warning("%s 取樣沒有完成：%s", name, message)

    def _sample(self, name: str, run: dict, settings: dict) -> list[str]:
        """回傳需要提醒的事。一支鏡頭有問題時，其他鏡頭照常做完。"""
        self._check_ready(settings)
        try:
            self.labeling.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise StoreError(f"無法使用 {self.labeling}，請確認磁碟有接上而且可以寫入") from None
        cameras = [camera for camera in settings["cameras"] if camera["use"]]
        self._progress = {"name": name, "value": 0.0, "text": "正在登入"}
        problems, errors = [], []
        client = connect(settings["source"], settings["server"], settings["fingerprint"])
        try:
            client.login(settings["username"], secret.unprotect(settings["secret"]))
            batch = LabelBatch.open(self.labeling, name, create=True)
            models = Models(
                PersonPerception("pose", self.service.settings, tracking=False),
                PersonPerception("pose", replace(self.service.settings, pose=self.labeler, imgsz=LABEL_SIZE, detect_conf=LABEL_CONF), tracking=False),
            )
            # 試跑只是確認能不能用，每支鏡頭取一段就好，不必等一整天的份量。
            counts = [1] * len(cameras) if run["manual"] else share_out(settings["per_day"], len(cameras))
            for index, (camera, count) in enumerate(zip(cameras, counts)):
                try:
                    problem = self._sample_camera(name, run, settings, client, batch, models, camera, count, sum(counts[index + 1 :]), index / len(cameras), 1 / len(cameras))
                    if problem:
                        problems.append(f"{camera['name']}：{problem}")
                except NxError as error:
                    errors.append(f"{camera['name']}：{error}")
        finally:
            client.logout()
        if errors:
            raise NxError("、".join(errors))
        if not run["manual"]:
            make_fix_batch(batch)
            if len(batch.images) < settings["target"]:
                problems.append(f"只取到 {len(batch.images)} 張，不到 {settings['target']} 張")
        return problems

    def _sample_camera(self, name, run, settings, client, batch, models, camera, count, later, begin_share, share) -> str:
        start, end = client.server_time(run["start"]), client.server_time(run["end"])
        periods = client.recorded(camera["id"], start, end)
        # 同一次取樣每次都算出相同的時間，中斷後重做才不會重複下載。
        # 只在有動靜時才錄的鏡頭，可能沒有一段連續錄影夠長，這時改取最長的那段長度。
        longest = max((finish - begin for begin, finish in periods), default=0.0)
        seconds = min(settings["minutes"] * 60, longest)
        if seconds < MIN_CLIP_SECONDS:
            return "這段時間沒有錄影"
        spots = plan_clips(periods, count, seconds, random.Random(f"{name}/{camera['code']}"))
        problems = []
        if seconds < settings["minutes"] * 60:
            problems.append(f"沒有連續 {settings['minutes']} 分鐘的錄影，每段只取 {seconds / 60:.1f} 分鐘")
        if len(spots) < count:
            problems.append(f"錄影時間只夠取 {len(spots)} 段")
        found = 0
        for number, moments in enumerate(spots):
            for moment in moments:
                title = f"{camera['name']}　第 {number + 1}/{len(spots)} 段（{datetime.fromtimestamp(moment):%H:%M:%S}）"

                def step(text: str, value: float = begin_share + share * number / len(spots), title: str = title) -> None:
                    if self._stop.is_set():
                        raise Stopped
                    self._progress = {"name": name, "value": value, "text": f"{title}　{text}"}

                goal = goal_for(settings, len(batch.images), 0 if run["manual"] else len(spots) - number + later)
                images = self._take(settings, client, batch, models, camera, moment, seconds, goal, step)
                self._update(name, **_totals(batch))
                if images:
                    found += 1
                    break
        if not found:
            return "取樣的時間都沒有拍到人"
        if found < len(spots):
            problems.append(f"{len(spots) - found} 段沒有拍到人")
        return "，".join(problems)

    def _take(self, settings, client, batch, models, camera, moment: float, seconds: float, goal: int, step) -> int:
        """下載一段短片並抽圖，回傳選出的張數。沒有選出圖片時不保留短片。"""
        title = f"{camera['code']}_{datetime.fromtimestamp(moment):%Y%m%d_%H%M%S}.mp4"
        taken = next((clip for clip in batch.clips if clip["file"] == title), None)
        if taken:
            return taken["images"]
        clip, source = batch.folder / "clips" / title, batch.folder / "clips" / "download.mkv"
        clip.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(clip.parent).free < MIN_FREE_BYTES:
            raise StoreError(f"磁碟剩不到 {MIN_FREE_BYTES >> 30} GB，已停止取樣。請移走或刪除舊的短片，再按再試一次")
        images = 0
        try:
            step("下載中")
            client.download(camera["id"], moment, moment + seconds, source)
            length = remux(source, clip)[0]
            source.unlink()  # 內容已經在 clip 裡，分析時不必佔兩份空間
            if length >= MIN_CLIP_SECONDS:
                images = extract_bursts(
                    batch, models, clip, length, camera["code"], camera["person"] or camera["code"],
                    goal, settings["fps"], self.service.settings.keypoint_conf, step,
                )  # fmt: skip
            if images:
                batch.clips[-1] |= {"seconds": round(length), "playable": probe(clip)[1]}
                batch.save()
        except VideoError as error:
            log.warning("%s：%s", title, error)
        finally:
            source.unlink(missing_ok=True)
            if not images:
                clip.unlink(missing_ok=True)
        return images

    # ---- 畫面資料 ----

    def state(self) -> dict:
        with self._lock:
            settings, runs = self._settings(), self._runs()
        saved = read_json(self.service.workspace.root / "nx.json", {})
        now = datetime.now()
        upcoming = next_moment(settings, now) if settings["enabled"] else None
        return {
            "connected": bool(settings["secret"]),
            "source": settings["source"],
            "server": settings["server"] or saved.get("server", ""),
            "username": settings["username"] or saved.get("username", ""),
            "settings": {key: settings[key] for key in ("site", "cameras", "enabled", "run_at", "start", "end", "weekdays", *LIMITS)},
            "next": upcoming.timestamp() if upcoming else None,
            "catch_up_days": CATCH_UP_DAYS,
            "folder": str(self.labeling),
            "free": self._free_bytes(),
            "progress": self._progress,
            "runs": [run | {"name": name} for name, run in sorted(runs.items(), key=lambda item: (item[1]["added"], item[1]["start"]), reverse=True)],
        }

    def _free_bytes(self) -> int | None:
        """存放樣本的磁碟剩多少空間；磁碟沒接上時是 None，畫面其他部分仍要能用。"""
        for folder in (self.labeling, *self.labeling.parents):
            try:
                return shutil.disk_usage(folder).free
            except OSError:
                continue
        return None

    def detail(self, name: str) -> dict:
        run = self._run(name)
        if run["status"] in (QUEUED, RUNNING):
            raise StoreError("還在取樣，完成後再看")
        batch = LabelBatch.open(self.labeling, name)
        names = {camera["code"]: camera["name"] for camera in self._settings()["cameras"]}
        images: dict[str, list[dict]] = {}
        shown = {path.stem for path in (batch.folder / "preview").glob("*.jpg")}
        for stem, entry in batch.images.items():
            _, _, clip_id, moment = stem.rsplit("__", 3)
            if stem in shown:
                images.setdefault(clip_id, []).append({"stem": stem, "seconds": int(moment) / 1000, "people": len(entry["people"])})
        fix = batch.folder.with_name(name + FIX_SUFFIX)
        return run | {
            "name": name,
            "folder": str(batch.folder.resolve()),
            "fix": str(fix.resolve()) if fix.is_dir() else None,
            "parts": sure_parts(batch),
            "clips": [
                {
                    "file": clip["file"],
                    "camera": names.get(clip["station"], clip["station"]),
                    "person": clip["person"],
                    "seconds": clip.get("seconds", 0),
                    "playable": clip.get("playable", True),
                    "start": datetime.strptime(clip["file"].split("_", 1)[1], "%Y%m%d_%H%M%S.mp4").timestamp(),
                    "count": clip["images"],
                    "images": images[clip["id"]],
                }
                for clip in batch.clips
                if clip["id"] in images
            ],
        }

    def file(self, name: str, folder: str, filename: str) -> Path:
        self._run(name)
        path = self.labeling / name / folder / filename
        if not path.is_file():
            raise NotFound("找不到這個檔案，可能已被移走")
        return path


def _totals(batch: LabelBatch) -> dict:
    return {
        "clips": sum(clip["images"] > 0 for clip in batch.clips),
        "images": len(batch.images),
        "people": sum(len(entry["people"]) for entry in batch.images.values()),
        "bytes": sum(file.stat().st_size for file in (batch.folder / "clips").glob("*.mp4")),
    }


def sure_parts(batch: LabelBatch) -> list[dict]:
    """各部位的關節點中，模型有把握的比例。這是模型自己的信心，不是準確率。"""
    people = [person.points[:, 2] == SURE for stem in batch.images for person in batch.people(stem)]
    return [
        {"name": name, "sure": round(float(sum(points[list(indexes)].mean() for points in people) / len(people)), 3)}
        for name, indexes in PARTS
        if people
    ]

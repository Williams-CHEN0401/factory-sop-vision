"""資料存放：每個「作業」一個資料夾，裡面是標準流程、影片、標記和訓練好的模型。

projects/<作業>/project.json          名稱、標準流程、訓練報告
projects/<作業>/model.pt              時序模型
projects/<作業>/videos/<影片>/        source.*、preview.mp4、info.json、labels.json、features.npz、result.json
"""

from __future__ import annotations

import json
import math
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

from .sop import OTHER, UNKNOWN, Segment, SopError, Step, parse_steps, steps_to_json

ID_PATTERN = re.compile(r"[a-z0-9]{8}")
VIDEO_SUFFIXES = {
    ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".asf", ".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".3gp",
}  # fmt: skip
QUEUED, PROCESSING, READY, ERROR = "queued", "processing", "ready", "error"

_write_lock = threading.RLock()


class NotFound(LookupError):
    pass


class StoreError(ValueError):
    """使用者可以自行處理的問題，訊息會直接顯示在畫面上。"""


def new_id() -> str:
    return secrets.token_hex(4)


def read_json(path: Path, default=None):
    with _write_lock:  # Windows 上，讀取途中無法用新檔取代
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_json(path: Path, content) -> None:
    """先寫暫存檔再取代，途中斷電也不會留下半個檔案。"""
    with _write_lock:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
        temporary.replace(path)


def clean_text(value: object, label: str, limit: int, required: bool = True) -> str:
    text = " ".join(str(value or "").split())
    if (required and not text) or len(text) > limit:
        raise StoreError(f"{label}要填，而且不超過 {limit} 個字" if required else f"{label}不能超過 {limit} 個字")
    return text


class Video:
    def __init__(self, folder: Path) -> None:
        self.folder, self.id = folder, folder.name
        self.features_path = folder / "features.npz"
        self.result_path = folder / "result.json"

    @property
    def info(self) -> dict:
        info = read_json(self.folder / "info.json")
        if info is None:
            raise NotFound("找不到這段影片")
        return info

    def update(self, **changes) -> dict:
        with _write_lock:
            info = {**self.info, **changes}
            write_json(self.folder / "info.json", info)
        return info

    @property
    def source(self) -> Path:
        return self.folder / self.info["source"]

    @property
    def labels(self) -> dict:
        return read_json(self.folder / "labels.json", {"segments": [], "done": False})

    @property
    def segments(self) -> list[Segment]:
        return [Segment(**segment) for segment in self.labels["segments"]]

    def save_labels(self, content: dict, steps: list[Step]) -> None:
        segments = _parse_segments(content.get("segments"), {step.id: step.name for step in steps}, self.info["duration"])
        done = bool(content.get("done"))
        if done and not segments:
            raise StoreError("還沒有標記任何步驟，不能設為完成")
        write_json(self.folder / "labels.json", {"segments": segments, "done": done})


def _parse_segments(entries: object, names: dict[str, str], duration: float) -> list[dict]:
    if not isinstance(entries, list) or len(entries) > 5000:
        raise StoreError("標記格式不對")
    try:
        rows = sorted((float(entry["start"]), float(entry["end"]), str(entry["step"])) for entry in entries)
    except (TypeError, KeyError, ValueError):
        raise StoreError("標記格式不對") from None
    result, previous = [], 0.0
    for start, end, step in rows:
        if step not in names:
            raise StoreError("標記裡有標準流程沒有的步驟，請重新整理頁面")
        start = max(start, previous) if previous - start < 0.05 else start  # 容許滑鼠操作造成的些微重疊
        if not (0 <= start < end < math.inf) or start < previous or (duration and end > duration + 1):
            raise StoreError(f"「{names[step]}」在 {start:.1f}～{end:.1f} 秒的時間不對，或和前一段重疊")
        result.append({"start": round(start, 2), "end": round(end, 2), "step": step})
        previous = end
    return result


class Project:
    def __init__(self, folder: Path) -> None:
        self.folder, self.id = folder, folder.name
        self.model_path = folder / "model.pt"

    @property
    def data(self) -> dict:
        data = read_json(self.folder / "project.json")
        if data is None:
            raise NotFound("找不到這個作業")
        return data

    def update(self, **changes) -> None:
        with _write_lock:
            write_json(self.folder / "project.json", {**self.data, **changes})

    @property
    def steps(self) -> list[Step]:
        return parse_steps(self.data["steps"])

    def save_steps(self, entries: object) -> None:
        steps = parse_steps(entries)
        removed = {step.id: step.name for step in self.steps if step.id not in {item.id for item in steps}}
        for video in self.videos():
            used = next((removed[segment.step] for segment in video.segments if segment.step in removed), None)
            if used:
                raise SopError(f"「{used}」已經用在影片「{video.info['title']}」的標記，請先改掉標記再刪除步驟")
        self.update(steps=steps_to_json(steps))

    def videos(self) -> list[Video]:
        found = [Video(folder) for folder in (self.folder / "videos").glob("*") if (folder / "info.json").is_file()]
        return sorted(found, key=lambda video: video.info["added"])

    def video(self, video_id: str) -> Video:
        video = Video(self.folder / "videos" / video_id)
        if not ID_PATTERN.fullmatch(video_id) or not (video.folder / "info.json").is_file():
            raise NotFound("找不到這段影片")
        return video

    def add_video(self, title: str, person: str, stream, size: int) -> Video:
        title = clean_text(Path(title).name, "檔名", 200)
        person = clean_text(person, "作業員代號", 20, required=False)
        suffix = Path(title).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise StoreError(f"不支援 {suffix or '沒有副檔名的檔案'}，請用 mp4、mov、avi、mkv 等影片檔")
        if size <= 0:
            raise StoreError("檔案是空的")
        if shutil.disk_usage(self.folder).free < size * 2 + 2**30:
            raise StoreError("磁碟空間不足")
        folder = self.folder / "videos" / new_id()
        folder.mkdir(parents=True)
        try:
            with (folder / f"source{suffix}").open("wb") as file:
                left = size
                while left:
                    chunk = stream.read(min(left, 1 << 20))
                    if not chunk:
                        raise StoreError("上傳中斷，請重新上傳")
                    file.write(chunk)
                    left -= len(chunk)
            info = {
                "title": title, "person": person, "source": f"source{suffix}", "added": time.time(),
                "status": QUEUED, "error": "", "duration": 0.0, "media": "",
            }  # fmt: skip
            write_json(folder / "info.json", info)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return Video(folder)

    def delete_video(self, video: Video) -> None:
        if video.info["status"] == PROCESSING:
            raise StoreError("這段影片正在處理，完成後才能刪除")
        (video.folder / "info.json").unlink()  # 先移除紀錄；影片檔若正在播放而刪不掉，下次啟動時再清
        shutil.rmtree(video.folder, ignore_errors=True)


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        for folder in root.glob("*/videos/*"):  # 上次沒刪乾淨或上傳到一半的影片
            if ID_PATTERN.fullmatch(folder.name) and not (folder / "info.json").is_file():
                shutil.rmtree(folder, ignore_errors=True)

    def projects(self) -> list[Project]:
        found = [Project(folder) for folder in self.root.glob("*") if (folder / "project.json").is_file()]
        return sorted(found, key=lambda project: project.data["created"])

    def project(self, project_id: str) -> Project:
        project = Project(self.root / project_id)
        if not ID_PATTERN.fullmatch(project_id) or not (project.folder / "project.json").is_file():
            raise NotFound("找不到這個作業")
        return project

    def create(self, name: object) -> Project:
        name = clean_text(name, "作業名稱", 60)
        if any(project.data["name"] == name for project in self.projects()):
            raise StoreError(f"已經有「{name}」了")
        folder = self.root / new_id()
        (folder / "videos").mkdir(parents=True)
        write_json(folder / "project.json", {"name": name, "created": time.time(), "steps": [], "report": None})
        return Project(folder)


def known_steps(segments: list[Segment]) -> list[Segment]:
    return [segment for segment in segments if segment.step not in (OTHER, UNKNOWN)]

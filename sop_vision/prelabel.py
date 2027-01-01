"""標註前置：從影片挑出姿勢不同的畫面，用骨架模型先標好，留給人工修正。"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

import numpy as np

from .config import Station
from .label_batch import (
    PERSON_CODE_PATTERN, SURE, UNCONFIRMED, LabelBatch, LabelError, LabelledPerson, image_name,
)  # fmt: skip
from .person import KEYPOINT_NAMES, Person
from .video import read_frames

log = logging.getLogger(__name__)

WHOLE_FRAME = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
JPEG_QUALITY = 95
MAX_EMPTY_SHARE = 0.1  # 沒有偵測到人的畫面最多佔一成：可能是漏抓，需要人看，但不必太多

# 沒有手掌和腳尖的模型，先放在合理的位置讓人拖動：手掌沿著前臂往外延伸，腳尖放在腳踝下方。
ARMS = ((7, 9, 17), (8, 10, 18))  # 手肘、手腕、手掌
FEET = ((15, 19), (16, 20))  # 腳踝、腳尖
PALM_REACH = 0.35  # 佔前臂長度
TOE_DROP = 0.04  # 佔人框高度


def to_labelled(person: Person, width: int, height: int, sure_conf: float) -> LabelledPerson:
    """把模型結果轉成預標。信心不足的點和推估的點都標成「待確認」。"""
    points = np.zeros((len(KEYPOINT_NAMES), 3))
    found = person.keypoints
    points[: len(found), :2] = found[:, :2]
    points[: len(found), 2] = np.where(found[:, 2] >= sure_conf, SURE, UNCONFIRMED)
    if len(found) < len(KEYPOINT_NAMES):
        for elbow, wrist, palm in ARMS:
            points[palm, :2] = found[wrist, :2] + PALM_REACH * (found[wrist, :2] - found[elbow, :2])
        for ankle, toe in FEET:
            points[toe, :2] = found[ankle, 0], found[ankle, 1] + TOE_DROP * person.height
        points[len(found) :, 2] = UNCONFIRMED
    points[:, 0] = points[:, 0].clip(0, width)
    points[:, 1] = points[:, 1].clip(0, height)
    x1, y1, x2, y2 = person.box
    return LabelledPerson((max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)), points)


class PoseChangeFilter:
    """略過和已選畫面幾乎一樣的畫面。作業是重複循環，相同姿勢標很多次幫助很小。"""

    def __init__(self, min_change: float) -> None:
        self.min_change = min_change
        self._kept: list[list[Person]] = []

    def accept(self, people: list[Person]) -> bool:
        if any(self._change(people, kept) < self.min_change for kept in self._kept):
            return False
        self._kept.append(people)
        return True

    @staticmethod
    def _change(new: list[Person], old: list[Person]) -> float:
        """變動最大的那個人，關節點平均移動了身高的多少比例。人數不同就算全新的畫面。"""
        if len(new) != len(old):
            return float("inf")
        changes = []
        for person in new:
            closest = min(old, key=lambda other: abs(other.box[0] - person.box[0]) + abs(other.box[2] - person.box[2]))
            both = np.minimum(person.keypoints[:, 2], closest.keypoints[:, 2]) >= 0.5
            if both.any():
                moved = np.linalg.norm(person.keypoints[both, :2] - closest.keypoints[both, :2], axis=1)
            else:  # 沒有看得清楚的共同關節點，改比人框
                moved = np.abs(np.subtract(person.box, closest.box))
            changes.append(moved.mean() / max(person.height, 1))
        return max(changes)


def extract_clip(
    batch: LabelBatch,
    perception,
    video: Path,
    station_id: str,
    person_code: str,
    every: float,
    max_images: int,
    min_change: float,
    sure_conf: float,
    preview: bool = False,
) -> int:
    """從一段影片抽圖並預標，加入批次。回傳新增的張數。"""
    import cv2

    from .draw import draw_prelabel

    if not PERSON_CODE_PATTERN.fullmatch(person_code):
        raise LabelError(f"作業員代號「{person_code}」只能用英數和連字號，例如 op1")
    clip_id = clip_id_of(video)
    if any(clip["id"] == clip_id for clip in batch.clips):
        raise LabelError(f"{video.name} 已經在這個批次裡")

    source = Station(station_id, station_id, str(video), WHOLE_FRAME, process_fps=1 / every)
    changes = PoseChangeFilter(min_change)
    batch.images_dir.mkdir(parents=True, exist_ok=True)
    selected: list[tuple[str, tuple[int, int], list[LabelledPerson]]] = []
    written: list[Path] = []
    seen = empty_seen = empty_kept = 0
    try:
        for now, frame in read_frames(source, threading.Event()):
            seen += 1
            if seen % 50 == 0:
                log.info("已看到 %.0f 秒處，選了 %d 張", now, len(selected))
            people = perception.process(frame, every)
            if people:
                if not changes.accept(people):
                    continue
            else:
                empty_seen += 1
                if empty_kept + 1 > MAX_EMPTY_SHARE * (len(selected) + 1):
                    continue
                empty_kept += 1
            height, width = frame.shape[:2]
            stem = image_name(station_id, person_code, clip_id, now)
            path = batch.images_dir / f"{stem}.jpg"
            path.write_bytes(encode_jpeg(frame))
            written.append(path)
            selected.append((stem, (width, height), [to_labelled(p, width, height, sure_conf) for p in people]))

        if len(selected) > max_images:  # 平均抽稀，影片前後段都保留
            keep = set(np.linspace(0, len(selected) - 1, max_images).round().astype(int).tolist())
            for index, (stem, _, _) in enumerate(selected):
                if index not in keep:
                    (batch.images_dir / f"{stem}.jpg").unlink()
            selected = [item for index, item in enumerate(selected) if index in keep]

        for stem, (width, height), people in selected:
            batch.add_image(stem, width, height, people)
            if preview:
                folder = batch.folder / "preview"
                folder.mkdir(exist_ok=True)
                image = cv2.imdecode(np.fromfile(batch.images_dir / f"{stem}.jpg", np.uint8), cv2.IMREAD_COLOR)
                (folder / f"{stem}.jpg").write_bytes(encode_jpeg(draw_prelabel(image, people)))
        batch.clips.append(
            {"id": clip_id, "file": video.name, "station": station_id, "person": person_code, "images": len(selected)}
        )
        batch.save()
    except BaseException:  # 中途停止時清掉這段影片的圖片，避免留下沒有預標紀錄的檔案
        for path in written:
            path.unlink(missing_ok=True)
        raise
    log.info("%s：看了 %d 張，選出 %d 張；其中 %d 張沒有偵測到人", video.name, seen, len(selected), empty_seen)
    return len(selected)


def clip_id_of(video: Path) -> str:
    """檔名可能含中文，改用檔名和大小算出的短代碼。"""
    return hashlib.sha1(f"{video.name}|{video.stat().st_size}".encode()).hexdigest()[:8]


def encode_jpeg(image: np.ndarray) -> bytes:
    """cv2.imwrite 在 Windows 上不支援中文路徑，所以先編碼，再用一般的方式寫檔。"""
    import cv2

    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise LabelError("圖片無法轉成 JPEG")
    return data.tobytes()

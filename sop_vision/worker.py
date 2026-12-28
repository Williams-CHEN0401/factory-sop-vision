"""單一工位的處理流程：取畫面 → 找人、追蹤、骨架 → 判斷作業員 → 寫出結果。"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import Station
from .operator_lock import EMPTY, LOCKED, OperatorLock, point_in_polygon
from .person import KEYPOINT_NAMES, Person

log = logging.getLogger(__name__)


def run_station(
    station: Station,
    perception,
    frames: Iterable[tuple[float, np.ndarray]],
    out_dir: Path,
    save_video: bool = False,
    max_seconds: float | None = None,
    on_image: Callable[[str, np.ndarray], None] | None = None,
) -> Path:
    """處理一個工位，回傳結果檔路徑。結果檔每行一筆 JSON，第一行是說明，之後每張畫面一行。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{station.id}_{perception.mode}_{datetime.now():%Y%m%d_%H%M%S}"
    path = out_dir / f"{stem}.jsonl"

    # 沒有追蹤編號就無法鎖定作業員，所以 detect 模式不判斷。
    lock = OperatorLock(station.confirm_seconds, station.hold_seconds) if perception.mode != "detect" else None
    statuses: Counter[str] = Counter()
    track_ids: set[int] = set()
    durations: list[float] = []
    frame_count = person_frames = 0
    start = previous = None
    writer = None

    try:
        with path.open("w", encoding="utf-8") as output:
            for now, frame in frames:
                if start is None:
                    start = now
                    output.write(json.dumps(_header(station, perception, frame), ensure_ascii=False) + "\n")
                if max_seconds is not None and now - start > max_seconds:
                    break

                interval = now - previous if previous is not None else 1 / station.process_fps
                previous = now
                began = perf_counter()
                persons = perception.process(frame, interval)
                durations.append(perf_counter() - began)

                height, width = frame.shape[:2]
                for person in persons:
                    person.in_zone = point_in_polygon(person.foot[0] / width, person.foot[1] / height, station.zone)
                status = lock.update(now, persons) if lock else EMPTY
                operator_id = lock.operator_id if lock else None

                frame_count += 1
                person_frames += bool(persons)
                statuses[status] += 1
                track_ids.update(p.track_id for p in persons if p.track_id is not None)
                record = {
                    "type": "frame",
                    "time": round(now, 3),
                    "status": status if lock else None,
                    "operator_id": operator_id,
                    "persons": [_person_record(person) for person in persons],
                }
                output.write(json.dumps(record) + "\n")

                if save_video or on_image:
                    from .draw import draw

                    image = draw(
                        frame, station, persons, status if lock else "", operator_id, perception.settings.keypoint_conf
                    )
                    if save_video:
                        writer = writer or _open_writer(out_dir / f"{stem}.mp4", station.process_fps, width, height)
                        writer.write(image)
                    if on_image:
                        on_image(station.id, image)
    finally:
        if writer:
            writer.release()

    _log_summary(station, frame_count, person_frames, statuses if lock else None, track_ids, durations)
    return path


def _header(station: Station, perception, frame: np.ndarray) -> dict:
    height, width = frame.shape[:2]
    return {
        "type": "header",
        "station": station.id,
        "mode": perception.mode,
        "weights": str(perception.weights),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "time_base": "unix" if station.is_live else "video",
        "frame_size": [width, height],
        "process_fps": station.process_fps,
        "zone": station.zone,
        "keypoint_names": KEYPOINT_NAMES if perception.mode == "pose" else None,  # 17 點模型只用到前 17 個
    }


def _person_record(person: Person) -> dict:
    record = {
        "track_id": person.track_id,
        "conf": round(person.conf, 3),
        "box": [round(value, 1) for value in person.box],
        "foot": [round(value, 1) for value in person.foot],
        "foot_from": person.foot_from,
        "in_zone": person.in_zone,
    }
    if person.keypoints is not None:
        record["keypoints"] = [[round(float(x), 1), round(float(y), 1), round(float(c), 3)] for x, y, c in person.keypoints]
    return record


def _open_writer(path: Path, fps: float, width: int, height: int):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"無法建立影片檔：{path}")
    return writer


def _log_summary(
    station: Station,
    frame_count: int,
    person_frames: int,
    statuses: Counter | None,
    track_ids: set[int],
    durations: list[float],
) -> None:
    if not frame_count:
        log.warning("%s：沒有分析任何畫面", station.id)
        return
    timed = durations[1:] or durations  # 第一張包含模型暖機，不列入平均
    milliseconds = 1000 * sum(timed) / len(timed)
    log.info(
        "%s：分析 %d 張，平均每張 %.0f 毫秒，%.0f%% 的畫面有人",
        station.id, frame_count, milliseconds, 100 * person_frames / frame_count,
    )  # fmt: skip
    if statuses is not None:
        log.info(
            "%s：%.0f%% 的畫面已鎖定作業員，追蹤編號共 %d 個",
            station.id, 100 * statuses[LOCKED] / frame_count, len(track_ids),
        )  # fmt: skip
    if milliseconds > 1000 / station.process_fps:
        log.warning(
            "%s：每張 %.0f 毫秒，跟不上 %.0f fps；請用 GPU、較小的模型，或調低 process_fps",
            station.id, milliseconds, station.process_fps,
        )  # fmt: skip

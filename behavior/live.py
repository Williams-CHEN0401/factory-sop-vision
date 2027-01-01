"""現場鏡頭的即時骨架，用來確認鏡頭角度和遮擋。只供觀看，不存任何畫面。"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Iterator

import cv2
import numpy as np

from sop_vision.config import ModelSettings, Station
from sop_vision.draw import draw_people
from sop_vision.nx import Stream
from sop_vision.perception import PersonPerception
from sop_vision.person import Person
from sop_vision.video import read_frames

from .store import new_id

log = logging.getLogger(__name__)

PARTS = (
    ("頭部", (0, 1, 2, 3, 4)), ("肩膀", (5, 6)), ("手肘", (7, 8)), ("手腕", (9, 10)),
    ("髖部", (11, 12)), ("膝蓋", (13, 14)), ("腳踝", (15, 16)),
)  # fmt: skip
WINDOW = 60  # 用最近幾張畫面統計各部位看得到的比例
MAX_WIDTH = 1280
UNWATCHED_SECONDS = 60  # 沒有人在看時自動停止，不要一直佔用電腦


def visible_parts(person: Person, min_conf: float) -> list[float]:
    """各部位看得到的比例。頭部有五個點，側面或背面本來就看不全，看到任一點就算。"""
    seen = person.keypoints[:, 2] >= min_conf
    return [float(seen[list(points)].any() if name == "頭部" else seen[list(points)].mean()) for name, points in PARTS]


class LiveView:
    def __init__(self, camera_id: str, camera_name: str, stream: Stream, settings: ModelSettings) -> None:
        self.id, self.camera_id, self.camera_name = new_id(), camera_id, camera_name
        self._settings, self._stream = settings, stream
        self._station = Station(id="nx", name=camera_name, source=stream.url, zone=((0, 0), (1, 0), (1, 1), (0, 1)))
        self._stop = threading.Event()
        self._changed = threading.Condition()
        self._jpeg = b""
        self._number = 0
        self._people = 0
        self._error = ""
        self._started = self._updated = self._watched = time.monotonic()
        self._times: deque[float] = deque(maxlen=20)
        self._visible: deque[list[float]] = deque(maxlen=WINDOW)
        self._thread = threading.Thread(target=self._run, name="live", daemon=True)
        self._thread.start()

    @property
    def ready(self) -> bool:
        return self._number > 0 and not self._stop.is_set()

    def close(self) -> None:
        self._stop.set()
        with self._changed:
            self._changed.notify_all()

    def state(self) -> dict:
        self._watched = now = time.monotonic()
        with self._changed:
            times, visible = list(self._times), list(self._visible)
            return {
                "id": self.id,
                "camera": self.camera_id,
                "error": self._error,
                "closed": self._stop.is_set(),
                "waiting": round(now - (self._updated if self._number else self._started), 1),
                "started": self._number > 0,
                "fps": round((len(times) - 1) / (times[-1] - times[0]), 1) if len(times) > 1 else 0,
                "people": self._people,
                "parts": [
                    {"name": name, "visible": round(float(value), 3)}
                    for (name, _), value in zip(PARTS, np.mean(visible, axis=0) if visible else [])
                ],
            }

    def frames(self) -> Iterator[bytes]:
        """逐張產生 JPEG，跟不上時跳過舊畫面。"""
        number = 0
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._number != number or self._stop.is_set())
                if self._stop.is_set():
                    return
                number, jpeg = self._number, self._jpeg
            yield jpeg
            self._watched = time.monotonic()

    def _run(self) -> None:
        try:
            perception = PersonPerception("pose", self._settings)
            previous = None
            for now, frame in read_frames(self._station, self._stop):
                people = perception.process(frame, now - previous if previous else 1 / self._station.process_fps)
                previous = now
                self._publish(frame, people)
                if time.monotonic() - self._watched > UNWATCHED_SECONDS:
                    break
        except Exception:
            log.exception("即時骨架停止")
            self._error = "即時分析發生錯誤，詳細內容在執行視窗"
        finally:
            self._stream.close()
            self.close()

    def _publish(self, frame: np.ndarray, people: list[Person]) -> None:
        image = draw_people(frame, people, self._settings.keypoint_conf)
        if image.shape[1] > MAX_WIDTH:
            image = cv2.resize(image, None, fx=MAX_WIDTH / image.shape[1], fy=MAX_WIDTH / image.shape[1], interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        nearest = max(people, key=lambda person: person.height, default=None)
        with self._changed:
            self._jpeg, self._number, self._people = jpeg, self._number + 1, len(people)
            self._updated = time.monotonic()
            self._times.append(self._updated)
            if nearest is not None:
                self._visible.append(visible_parts(nearest, self._settings.keypoint_conf))
            self._changed.notify_all()

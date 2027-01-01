"""影像來源：影片檔逐張讀取，即時串流只取最新畫面並自動重連。"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator

import numpy as np

from .config import Station

log = logging.getLogger(__name__)

MAX_RETRY_SECONDS = 30.0


class VideoError(RuntimeError):
    """影像來源無法開啟。"""


class FrameSampler:
    """依時間抽出要分析的畫面，讓每秒分析張數接近 process_fps。"""

    def __init__(self, fps: float) -> None:
        self._interval = 1 / fps
        self._due: float | None = None

    def accept(self, time: float) -> bool:
        if self._due is not None and time < self._due - self._interval * 0.25:
            return False
        late = self._due is None or time - self._due > self._interval
        self._due = (time if late else self._due) + self._interval
        return True


def read_frames(station: Station, stop: threading.Event) -> Iterator[tuple[float, np.ndarray]]:
    """逐張產生 (時間, BGR 畫面)。影片檔的時間從 0 起算；即時串流是收到畫面時的 Unix 時間。"""
    return _read_live(station, stop) if station.is_live else _read_file(station, stop)


def _read_file(station: Station, stop: threading.Event) -> Iterator[tuple[float, np.ndarray]]:
    import cv2

    capture = cv2.VideoCapture(station.source)
    if not capture.isOpened():
        raise VideoError(f"{station.id}：無法開啟影片檔")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        step = 1 / fps if 0 < fps < 1000 else 1 / 25
        sampler = FrameSampler(station.process_fps)
        previous = None
        while not stop.is_set() and capture.grab():
            # 用影片自己的時間戳，缺格時時間才不會跑掉；時間戳不遞增時才用 fps 推算。
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if previous is not None and now <= previous:
                now = previous + step
            previous = now
            if sampler.accept(now):
                ok, frame = capture.retrieve()
                if ok:
                    yield now, frame
        if previous is None:
            raise VideoError(f"{station.id}：影片檔讀不到任何畫面")
    finally:
        capture.release()


def _read_live(station: Station, stop: threading.Event) -> Iterator[tuple[float, np.ndarray]]:
    """背景執行緒持續收畫面，分析跟不上時直接丟掉舊畫面，避免延遲越積越多。"""
    latest: list[tuple[float, np.ndarray]] = []
    arrived = threading.Condition()

    def publish(frame: np.ndarray) -> None:
        with arrived:
            latest[:] = [(time.time(), frame)]
            arrived.notify()

    done = threading.Event()  # 這個工位不再取畫面時，收畫面的執行緒也要停
    threading.Thread(target=_receive, args=(station, done, publish), name=f"{station.id}-reader", daemon=True).start()

    sampler = FrameSampler(station.process_fps)
    try:
        while not stop.is_set():
            with arrived:
                if not latest and not arrived.wait(timeout=0.5):
                    continue
                now, frame = latest.pop()
            if sampler.accept(now):
                yield now, frame
    finally:
        done.set()


def _receive(station: Station, done: threading.Event, publish) -> None:
    import cv2

    # 走 TCP，避免 UDP 掉封包造成缺格。使用者已自行設定時不覆蓋。
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    is_camera_index = isinstance(station.source, int)
    # 解碼執行緒每多一個，畫面就晚一張。預設會用到 16 個，15 fps 的鏡頭會因此慢 1 秒。
    options = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000, cv2.CAP_PROP_N_THREADS, 2]
    delay = 1.0
    while not done.is_set():
        if is_camera_index:
            capture = cv2.VideoCapture(station.source)
        else:
            capture = cv2.VideoCapture(station.source, cv2.CAP_FFMPEG, options)
        try:
            while not done.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                delay = 1.0
                publish(frame)
        finally:
            capture.release()
        if not done.is_set():
            # 只記工位代號，不記網址，避免帳號密碼進到記錄檔。
            log.warning("%s：影像中斷，%.0f 秒後重新連線", station.id, delay)
            done.wait(delay)
            delay = min(delay * 2, MAX_RETRY_SECONDS)

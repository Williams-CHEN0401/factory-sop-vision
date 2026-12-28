"""用 Ultralytics 做人形偵測、人員追蹤與骨架偵測。

detect：只找人。
track ：找人＋追蹤編號。
pose  ：找人＋追蹤編號＋骨架。骨架模型本身就會輸出人框，所以不必另外跑偵測模型。
"""

from __future__ import annotations

import numpy as np

from .config import ConfigError, ModelSettings
from .person import SUPPORTED_KEYPOINT_COUNTS, Person, locate_foot

MODES = ("detect", "track", "pose")
PERSON_CLASS = 0


class PersonPerception:
    """一支鏡頭用一個實例：追蹤狀態存在模型物件裡，不能讓多支鏡頭共用。"""

    def __init__(self, mode: str, settings: ModelSettings, tracking: bool = True) -> None:
        from ultralytics import YOLO

        self.mode = mode
        self.tracking = tracking and mode != "detect"  # 抽圖標註時畫面不連續，不需要追蹤
        self.settings = settings
        self.weights = settings.pose if mode == "pose" else settings.detect
        self.model = YOLO(self.weights)
        expected = "pose" if mode == "pose" else "detect"
        if self.model.task != expected:
            raise ConfigError(f"{self.weights} 是 {self.model.task} 模型，--mode {mode} 需要 {expected} 模型")
        self._interval = 1 / 30
        self.model.add_callback("on_predict_start", self._set_frame_interval)

    def _set_frame_interval(self, predictor) -> None:
        # 逐張傳入畫面時，追蹤器會假設影片是 30 fps。這裡改成實際間隔，
        # 否則 15 fps 的影片會把人的移動速度和保留時間都算錯。
        predictor.dataset.fps = 1 / self._interval

    def process(self, frame: np.ndarray, interval: float) -> list[Person]:
        """分析一張 BGR 畫面。interval 是和上一張畫面相隔的秒數。"""
        self._interval = min(max(interval, 1 / 240), 10.0)
        options = {
            "classes": [PERSON_CLASS],
            "imgsz": self.settings.imgsz,
            "device": self.settings.device,
            "verbose": False,
        }
        if not self.tracking:
            result = self.model.predict(frame, conf=self.settings.detect_conf, **options)[0]
        else:
            result = self.model.track(
                frame, persist=True, tracker=self.settings.tracker, conf=self.settings.track_conf, **options
            )[0]
        return self._to_persons(result)

    def _to_persons(self, result) -> list[Person]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        corners = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(corners)
        keypoints = self._read_keypoints(result) if self.mode == "pose" else [None] * len(corners)

        persons = []
        for box, conf, track_id, points in zip(corners, confidences, track_ids, keypoints):
            person = Person(tuple(map(float, box)), float(conf), track_id, points)
            locate_foot(person, self.settings.keypoint_conf)
            persons.append(person)
        return persons

    def _read_keypoints(self, result) -> np.ndarray:
        points = result.keypoints.data.cpu().numpy()
        if points.shape[1] not in SUPPORTED_KEYPOINT_COUNTS:
            raise ConfigError(f"{self.weights} 有 {points.shape[1]} 個關節點，本程式只支援 17 或 21 點")
        if points.shape[2] == 2:  # 沒有可見度的模型，一律當作看得到
            points = np.concatenate([points, np.ones((*points.shape[:2], 1), points.dtype)], axis=2)
        return points

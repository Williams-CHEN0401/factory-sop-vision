"""一個人的偵測結果、關節點定義，以及「站在哪裡」的計算。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 前 17 點是官方模型的順序，後 4 點是本案自訂。
KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_palm", "right_palm", "left_toe", "right_toe",
)  # fmt: skip
SUPPORTED_KEYPOINT_COUNTS = (17, 21)

SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (9, 17), (10, 18), (15, 19), (16, 20),
)  # fmt: skip

# 每隻腳依序嘗試：腳尖（21 點模型才有）、腳踝。
FEET = ((19, 15), (20, 16))


@dataclass
class Person:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2（像素）
    conf: float
    track_id: int | None = None
    keypoints: np.ndarray | None = None  # (K, 3)：x、y、信心值
    foot: tuple[float, float] = (0.0, 0.0)
    foot_from: str = "box"  # keypoints 或 box；box 代表腳被擋住，位置較不準
    in_zone: bool = False

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


def locate_foot(person: Person, keypoint_conf: float) -> None:
    """算出人站的位置：看得到腳就用腳的中點，看不到才用人框底部中央。"""
    points = []
    if person.keypoints is not None:
        for foot in FEET:
            for index in foot:
                if index < len(person.keypoints) and person.keypoints[index, 2] >= keypoint_conf:
                    points.append(person.keypoints[index, :2])
                    break
    if points:
        x, y = np.mean(points, axis=0)
        person.foot, person.foot_from = (float(x), float(y)), "keypoints"
    else:
        x1, _, x2, y2 = person.box
        person.foot, person.foot_from = ((x1 + x2) / 2, y2), "box"

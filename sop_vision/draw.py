"""把分析結果畫在畫面上，供人工核對。"""

from __future__ import annotations

import cv2
import numpy as np

from .config import Station
from .label_batch import SURE, LabelledPerson
from .person import SKELETON, Person

GREEN, GREY, ORANGE = (80, 200, 80), (190, 190, 190), (0, 165, 255)
WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def draw(
    frame: np.ndarray, station: Station, persons: list[Person], status: str, operator_id: int | None, keypoint_conf: float
) -> np.ndarray:
    image = frame.copy()
    height, width = image.shape[:2]
    thickness = max(1, round(height / 540))
    scale = height / 1080

    zone = np.array([(x * width, y * height) for x, y in station.zone], np.int32)
    cv2.polylines(image, [zone], True, ORANGE, thickness)

    for person in persons:
        color = GREEN if operator_id is not None and person.track_id == operator_id else GREY
        x1, y1, x2, y2 = map(int, person.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label = f"{person.conf:.2f}" if person.track_id is None else f"ID {person.track_id}  {person.conf:.2f}"
        _draw_text(image, label, (x1, max(y1 - 6, 14)), scale, color, thickness)
        if person.keypoints is not None:
            _draw_skeleton(image, person.keypoints, color, thickness, keypoint_conf)
        # 實心點：用腳算出的位置；空心圈：腳被擋住，改用人框底部。
        fill = -1 if person.foot_from == "keypoints" else thickness
        cv2.circle(image, tuple(map(int, person.foot)), thickness * 4, ORANGE, fill)

    _draw_text(image, f"{station.id}  {status}", (12, int(40 * scale) + 8), scale, WHITE, thickness)
    return image


def draw_people(frame: np.ndarray, persons: list[Person], keypoint_conf: float) -> np.ndarray:
    """只畫人框和骨架，用在還沒設定工位範圍的即時畫面。"""
    image = frame.copy()
    thickness = max(2, round(image.shape[0] / 360))
    for person in persons:
        x1, y1, x2, y2 = map(int, person.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), GREY, thickness)
        if person.keypoints is not None:
            _draw_skeleton(image, person.keypoints, GREEN, thickness, keypoint_conf)
    return image


def draw_prelabel(frame: np.ndarray, people: list[LabelledPerson]) -> np.ndarray:
    """白色實心點是模型有把握的，橘色空心圈是待人工確認的。"""
    image = frame.copy()
    thickness = max(2, round(image.shape[0] / 360))  # 縮圖上也要看得清楚
    for person in people:
        x1, y1, x2, y2 = map(int, person.box)
        cv2.rectangle(image, (x1, y1), (x2, y2), GREEN, thickness)
        points = [tuple(map(int, point)) for point in person.points[:, :2]]
        for start, end in SKELETON:
            cv2.line(image, points[start], points[end], GREEN, thickness)
        for point, visibility in zip(points, person.points[:, 2]):
            if visibility == SURE:
                cv2.circle(image, point, thickness * 2, WHITE, -1)
            else:
                cv2.circle(image, point, thickness * 3, ORANGE, thickness)
    return image


def _draw_text(image: np.ndarray, text: str, origin: tuple, scale: float, color: tuple, thickness: int) -> None:
    """文字加上黑色底框，亮的背景上也看得清楚。"""
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = origin
    cv2.rectangle(image, (x - 2, y - height - 2), (x + width + 2, y + baseline), BLACK, -1)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_skeleton(image: np.ndarray, keypoints: np.ndarray, color: tuple, thickness: int, min_conf: float) -> None:
    visible = keypoints[:, 2] >= min_conf
    points = [tuple(map(int, point)) for point in keypoints[:, :2]]
    for start, end in SKELETON:
        if end < len(points) and visible[start] and visible[end]:
            cv2.line(image, points[start], points[end], color, thickness)
    for point, is_visible in zip(points, visible):
        if is_visible:
            cv2.circle(image, point, thickness * 2, WHITE, -1)

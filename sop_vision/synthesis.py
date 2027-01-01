"""把剪下來的人貼到工廠照片上，生成骨架訓練圖片。

人和關節點用同樣的縮放和位移，所以答案不會跑掉。生成式 AI 重畫的圖片手腳常會變形，
和關節點對不上，所以這裡不用。

每個拍攝位置一個資料夾，放兩種照片：沒有人的空景，以及同一個角度、有人站在作業範圍不同位置的站位照。
站位照用來算出人在每個位置該多大、可以站在哪裡，不會出現在生成的圖片裡。
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cutout import ANKLES, EDGE, Cutout, Perspective, fit_perspective, mean_light, read_image
from .label_batch import SURE, UNCONFIRMED, LabelError, LabelledPerson

log = logging.getLogger(__name__)

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
PHONE_SUFFIXES = {".heic", ".heif"}  # iPhone 的預設格式，OpenCV 讀不到
MIN_SPOTS = 3
MAX_SIDE = 1920  # 訓練時會再縮小，不需要 4K
PEOPLE = (1, 1, 1, 2, 2, 3)  # 每張放幾個人，從這裡隨機選
MAX_ENLARGE = 1.3  # 放大超過這個倍數會糊
MAX_HIDDEN = 0.5  # 後面的人最多被擋住多少
SIMILAR_VIEW = 25  # 從幾個人裡挑俯視角度最接近的
TRIES = 40
BLURS = (0, 0, 0.6, 1.2)  # 邊緣處理要有變化，否則模型會學到「有剪貼痕跡的就是人」
LIGHT_LIMIT = np.array([40, 8, 8])  # 亮度、兩個顏色軸最多調整多少


@dataclass(frozen=True)
class Scene:
    name: str
    photos: list[Path]  # 沒有人的照片
    feet: np.ndarray  # 站位照裡的人站在哪裡，(n, 2)，以畫面寬高為 1
    perspective: Perspective

    def spot(self, rng: random.Random) -> tuple[float, float]:
        """在所有站位圍起來的範圍內，隨機選一個站的位置。"""
        weights = np.array([rng.gammavariate(0.7, 1) + 1e-9 for _ in self.feet])
        x, y = weights @ self.feet / weights.sum()
        return float(x), float(y)


def read_scene(folder: Path, perception, sure_conf: float) -> Scene:
    """用大模型看每張照片有沒有人：沒有人的當背景，有人的用來算透視。"""
    files = sorted(path for path in folder.iterdir() if path.is_file())
    phone = [path.name for path in files if path.suffix.lower() in PHONE_SUFFIXES]
    if phone:
        raise LabelError(f"「{folder.name}」有 {len(phone)} 張 HEIC 照片（例如 {phone[0]}），請先轉成 JPG")
    photos, feet, heights = [], [], []
    for path in files:
        if path.suffix.lower() not in PHOTO_SUFFIXES:
            continue
        image = read_image(path)
        height, width = image.shape[:2]
        people = perception.process(image, 1)
        if not people:
            photos.append(path)
        for person in people:
            x1, y1, x2, y2 = person.box
            if (person.keypoints[[0, *ANKLES], 2] >= sure_conf).all() and min(x1, y1, width - x2, height - y2) >= EDGE:
                feet.append((person.keypoints[ANKLES, 0].mean() / width, y2 / height))
                heights.append((y2 - y1) / height)
    if not photos:
        raise LabelError(f"「{folder.name}」沒有空景照片。請在同樣的角度，拍幾張完全沒有人的照片")
    view = fit_perspective(np.array([foot[1] for foot in feet]), np.array(heights)) if len(feet) >= MIN_SPOTS else None
    if view is None:
        raise LabelError(
            f"「{folder.name}」的站位照不夠，只找到 {len(feet)} 個全身的人。"
            f"請在同樣的角度，拍一個人分別站在作業範圍的前、後、左、右，至少 {MIN_SPOTS} 個位置，從頭到腳都要入鏡"
        )
    log.info("%s：%d 張空景、%d 個站位", folder.name, len(photos), len(feet))
    return Scene(folder.name, photos, np.array(feet), view)


def read_background(path: Path) -> np.ndarray:
    import cv2

    image = read_image(path)
    scale = min(MAX_SIDE / max(image.shape[:2]), 1)
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def compose(scene: Scene, background: np.ndarray, cutouts: list[Cutout], rng: random.Random) -> tuple[np.ndarray, list[LabelledPerson]]:
    """生成一張圖片，回傳圖片和每個人的答案。"""
    canvas, light = background.copy(), mean_light(background)
    wanted = rng.choice(PEOPLE)
    for _ in range(TRIES):
        placed: list[tuple[LabelledPerson, np.ndarray]] = []
        for spot in sorted((scene.spot(rng) for _ in range(wanted)), key=lambda spot: spot[1]):  # 先貼遠的，近的才會擋在前面
            _paste(canvas, light, scene.perspective, spot, _similar(cutouts, scene.perspective.view(spot[1]), rng), placed, rng)
        if placed:
            return canvas, [person for person, _ in placed]
    raise LabelError(f"「{scene.name}」放不進任何人：剪下來的人太小，或站位太靠近畫面邊緣")


def _similar(cutouts: list[Cutout], view: float, rng: random.Random) -> Cutout:
    """挑俯視角度相近的人：從高處拍的人貼到平視的照片，看起來會像躺著。"""
    some = rng.sample(cutouts, min(SIMILAR_VIEW, len(cutouts)))
    return min(some, key=lambda cut: abs(cut.view - view) if cut.view is not None else np.inf)


def _paste(
    canvas: np.ndarray, light: np.ndarray, view: Perspective, spot: tuple[float, float], cut: Cutout,
    placed: list[tuple[LabelledPerson, np.ndarray]], rng: random.Random,
) -> None:  # fmt: skip
    """把一個人貼到指定的位置。放不下、太糊或擋住別人太多時不貼。"""
    import cv2

    height, width = canvas.shape[:2]
    scale = view.height(spot[1]) * height * rng.uniform(0.95, 1.05) / cut.stature
    origin = np.array([spot[0] * width, spot[1] * height]) - np.array(cut.foot) * scale
    left, top = np.round(origin).astype(int)
    x1, y1, x2, y2 = (float(value) for value in np.array(cut.box) * scale + [left, top, left, top])
    if not 0 < scale <= MAX_ENLARGE or min(x1, y1, width - x2, height - y2) < 0:
        return

    picture = read_image(cut.path, cv2.IMREAD_UNCHANGED)
    alpha = cv2.erode(picture[:, :, 3], np.ones((3, 3), np.uint8))  # 去掉沾到原本背景的邊
    size = max(round(picture.shape[1] * scale), 1), max(round(picture.shape[0] * scale), 1)
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    color, alpha = cv2.resize(picture[:, :, :3], size, interpolation=how), cv2.resize(alpha, size, interpolation=how)
    blur = rng.choice(BLURS)
    if blur:
        alpha = cv2.GaussianBlur(alpha, (0, 0), blur)
    # 人框外的留白可能超出畫面，只取畫面內的部分
    inside = slice(max(-top, 0), min(height - top, size[1])), slice(max(-left, 0), min(width - left, size[0]))
    there = slice(top + inside[0].start, top + inside[0].stop), slice(left + inside[1].start, left + inside[1].stop)
    color, alpha = color[inside], alpha[inside]

    mask = np.zeros((height, width), bool)
    mask[there] = alpha > 127
    if any((other & mask).sum() > MAX_HIDDEN * other.sum() for _, other in placed):
        return
    for index, (person, other) in enumerate(placed):
        placed[index] = _hide(person, other, mask)

    shade = np.zeros((height, width), np.float32)  # 腳下的影子，沒有的話人會像浮在空中
    axes = max(int((x2 - x1) * 0.45), 1), max(int((x2 - x1) * 0.13), 1)
    cv2.ellipse(shade, (round(spot[0] * width), round(y2)), axes, 0, 0, 360, rng.uniform(0.15, 0.45), -1)
    row, column = slice(max(int(y2) - 3 * axes[1], 0), int(y2) + 3 * axes[1]), slice(max(int(x1) - axes[0], 0), int(x2) + axes[0])
    shade = cv2.GaussianBlur(shade[row, column], (0, 0), max(axes[1] * 0.5, 0.5))[..., None]
    canvas[row, column] = (canvas[row, column] * (1 - shade)).astype(np.uint8)

    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab += (rng.uniform(0.3, 0.7) * (light - cut.light)).clip(-LIGHT_LIMIT, LIGHT_LIMIT)
    color = cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    weight = alpha[..., None].astype(np.float32) / 255
    canvas[there] = (color * weight + canvas[there] * (1 - weight)).round().astype(np.uint8)

    points = cut.points * [scale, scale, 1] + [left, top, 0]
    placed.append((LabelledPerson((x1, y1, x2, y2), points), mask))


def _hide(person: LabelledPerson, mask: np.ndarray, front: np.ndarray) -> tuple[LabelledPerson, np.ndarray]:
    """後面的人被擋住時，擋住的關節點不再當成答案，人框縮到看得見的範圍。"""
    if not (mask & front).any():
        return person, mask
    seen = mask & ~front
    points = person.points.copy()
    spots = points[:, :2].astype(int).clip(0, [mask.shape[1] - 1, mask.shape[0] - 1])
    hidden = front[spots[:, 1], spots[:, 0]] & (points[:, 2] == SURE)
    points[hidden, 2] = UNCONFIRMED
    rows, columns = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
    return LabelledPerson((float(columns[0]), float(rows[0]), float(columns[-1] + 1), float(rows[-1] + 1)), points), seen

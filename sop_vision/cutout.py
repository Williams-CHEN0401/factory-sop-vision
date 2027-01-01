"""從每日取樣的圖片把人剪下來，供合成到工廠照片上。

只剪全身完整、沒有被擋住、不是騎車的人。剪好的人存在樣本資料夾的 cutouts/批次名稱，
之後換新的工廠照片時不必重剪。
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ConfigError
from .label_batch import SURE, LabelBatch, LabelledPerson, clip_of

MIN_HEIGHT = 200  # 像素；太小的人貼上去會糊
MIN_SURE = 13  # 前 17 點裡，模型有把握的至少要有幾點
ANKLES = [15, 16]
MAX_OVERLAP = 0.1  # 和別人重疊超過這個比例就不剪
EDGE = 5  # 離畫面邊緣幾像素以內，視為沒拍完整
MARGIN = 0.15  # 人框外多留身高的這個比例，再交給分割模型
MIN_MATCH = 0.85  # 剪下的範圍和原本的人框要夠接近
MIN_INSIDE = 0.95  # 有把握的關節點要落在剪下的範圍內
PERSON, VEHICLES = 0, (1, 3)  # COCO 的人；腳踏車、機車
MAX_VEHICLE = 0.15  # 車子蓋住人框超過這個比例，就當作正在騎車
MIN_SPREAD = 0.05  # 兩個人的前後距離太近時，算不出透視


@dataclass(frozen=True)
class Perspective:
    """鏡頭的透視：站在地面某個位置的人，在畫面上有多高。數值都以畫面高度為 1。"""

    slope: float
    offset: float

    def height(self, foot: float) -> float:
        return self.slope * foot + self.offset

    def view(self, foot: float) -> float:
        """腳離地平線多遠，代表從多高的角度往下看。用來挑角度相近的人。"""
        return foot + self.offset / self.slope


def fit_perspective(feet: np.ndarray, heights: np.ndarray) -> Perspective | None:
    """由腳的位置和人的高度推算透視。取中位數，所以少數人蹲下或彎腰不影響結果。算不出來時回傳 None。"""
    first, second = np.triu_indices(len(feet), 1)
    apart = np.abs(feet[first] - feet[second]) >= MIN_SPREAD
    if not apart.any():
        return None
    slope = float(np.median((heights[first] - heights[second])[apart] / (feet[first] - feet[second])[apart]))
    if slope <= 0:  # 越近的人應該越大
        return None
    return Perspective(slope, float(np.median(heights - slope * feet)))


@dataclass(frozen=True)
class Cutout:
    path: Path  # 去背的 PNG
    points: np.ndarray  # (21, 3)，座標從這張 PNG 的左上角算起
    box: tuple[float, float, float, float]
    light: np.ndarray  # 原本畫面的平均亮度和顏色（Lab）
    stature: float  # 這個人站直時在原本畫面有幾像素高
    view: float | None  # 原本鏡頭往下看的角度，算不出來時為 None

    @property
    def foot(self) -> tuple[float, float]:
        return float(self.points[ANKLES, 0].mean()), self.box[3]


class PersonCutter:
    def __init__(self, weights: str, device: str | int | None = None) -> None:
        from ultralytics import YOLO

        self.model, self.device = YOLO(weights), device
        if self.model.task != "segment":
            raise ConfigError(f"{weights} 是 {self.model.task} 模型，剪人需要 segment 模型，例如 yolo26x-seg.pt")

    def find(self, image: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """回傳每個人和車的類別、外框和遮罩。"""
        result = self.model.predict(
            image, classes=[PERSON, *VEHICLES], retina_masks=True, device=self.device, verbose=False
        )[0]
        if result.masks is None:
            return []
        boxes = result.boxes
        return list(zip(boxes.cls.int().tolist(), boxes.xyxy.cpu().numpy(), result.masks.data.cpu().numpy() > 0.5))


def worth_cutting(people: list[LabelledPerson], index: int, size: list[int]) -> bool:
    """全身完整、兩腳都看得到、旁邊沒有人重疊，才值得剪。"""
    person, (width, height) = people[index], size
    x1, y1, x2, y2 = person.box
    sure = person.points[:17, 2] == SURE
    return (
        y2 - y1 >= MIN_HEIGHT
        and min(x1, y1, width - x2, height - y2) >= EDGE
        and sure.sum() >= MIN_SURE
        and sure[ANKLES].all()
        and all(covered(person.box, other.box) <= MAX_OVERLAP for other in people if other is not person)
    )


def covered(box: tuple, other: tuple) -> float:
    """box 有多少比例被 other 蓋住。"""
    return _shared(box, other) / max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)


def _shared(a: tuple, b: tuple) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def cut_person(image: np.ndarray, person: LabelledPerson, cutter: PersonCutter) -> tuple[np.ndarray, LabelledPerson] | None:
    """剪出一個人，回傳去背的圖和換算後的關節點。剪得不完整或正在騎車時回傳 None。"""
    import cv2

    height, width = image.shape[:2]
    x1, y1, x2, y2 = person.box
    margin = MARGIN * (y2 - y1)
    left, top = int(max(x1 - margin, 0)), int(max(y1 - margin, 0))
    crop = image[top : int(min(y2 + margin, height)), left : int(min(x2 + margin, width))]
    points = person.points - [left, top, 0]
    box = (x1 - left, y1 - top, x2 - left, y2 - top)

    best, mask = MIN_MATCH, None
    for kind, found, shape in cutter.find(crop):
        if kind in VEHICLES and covered(box, found) > MAX_VEHICLE:
            return None
        shared = _shared(box, found)
        match = shared / max((box[2] - box[0]) * (box[3] - box[1]) + (found[2] - found[0]) * (found[3] - found[1]) - shared, 1e-6)
        if kind == PERSON and match >= best:
            best, mask = match, shape
    if mask is None:
        return None
    mask = mask.astype(np.uint8)
    sure = points[:17][points[:17, 2] == SURE].astype(int)
    near = cv2.dilate(mask, np.ones((9, 9), np.uint8))  # 關節點剛好在邊緣也算在內
    inside = near[sure[:, 1].clip(0, mask.shape[0] - 1), sure[:, 0].clip(0, mask.shape[1] - 1)]
    if inside.mean() < MIN_INSIDE:
        return None
    return np.dstack([crop, mask * 255]), LabelledPerson(box, points)


def cut_batch(
    batch: LabelBatch, folder: Path, cutter: PersonCutter, skip: set[str], step: Callable[[str], None]
) -> list[Cutout]:
    """剪出一批裡所有合用的人。每做完一段短片就存檔，中途停止時下次接著做。skip 是不能用的短片。"""
    import cv2

    record_path = folder / "people.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {"clips": [], "people": {}}
    stems = defaultdict(list)
    for stem in batch.images:
        stems[clip_of(stem)].append(stem)
    waiting = [clip["id"] for clip in batch.clips if clip["id"] not in skip and clip["id"] not in record["clips"]]
    for number, clip in enumerate(waiting, 1):
        folder.mkdir(parents=True, exist_ok=True)
        for stem in stems[clip]:
            step(f"剪人：第 {number}/{len(waiting)} 段短片，已剪 {len(record['people'])} 人")
            people, size = batch.people(stem), batch.images[stem]["size"]
            chosen = [index for index in range(len(people)) if worth_cutting(people, index, size)]
            if not chosen:
                continue
            image = read_image(batch.images_dir / f"{stem}.jpg")
            light = mean_light(image)
            for index in chosen:
                done = cut_person(image, people[index], cutter)
                if done is None:
                    continue
                name = f"{stem}__{index}"
                (folder / f"{name}.png").write_bytes(cv2.imencode(".png", done[0])[1].tobytes())
                record["people"][name] = {
                    "box": [round(float(value), 2) for value in done[1].box],
                    "points": [[round(float(x), 2), round(float(y), 2), int(v)] for x, y, v in done[1].points],
                    "light": [round(float(value), 1) for value in light],
                    "foot": round(people[index].box[3] / size[1], 4), "frame": size[1], "camera": stem.split("__")[0],
                }  # fmt: skip
        record["clips"].append(clip)
        record_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return _load(folder, {name: entry for name, entry in record["people"].items() if clip_of(name.rsplit("__", 1)[0]) not in skip})


def _load(folder: Path, people: dict[str, dict]) -> list[Cutout]:
    heights = {name: (entry["box"][3] - entry["box"][1]) / entry["frame"] for name, entry in people.items()}
    views = {}
    for camera in {entry["camera"] for entry in people.values()}:
        names = [name for name, entry in people.items() if entry["camera"] == camera][:500]
        views[camera] = fit_perspective(np.array([people[name]["foot"] for name in names]), np.array([heights[name] for name in names]))
    cutouts = []
    for name, entry in people.items():
        view = views[entry["camera"]]
        stature = (view.height(entry["foot"]) if view else heights[name]) * entry["frame"]
        cutouts.append(
            Cutout(
                folder / f"{name}.png", np.array(entry["points"], float), tuple(entry["box"]), np.array(entry["light"]),
                stature, view.view(entry["foot"]) if view else None,
            )
        )  # fmt: skip
    return cutouts


def read_image(path: Path, flags: int | None = None) -> np.ndarray:
    """cv2.imread 在 Windows 上不支援中文路徑。手機照片會依拍攝方向自動轉正。"""
    import cv2

    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR if flags is None else flags)
    if image is None:
        raise ConfigError(f"無法讀取圖片：{path}")
    return image


def mean_light(image: np.ndarray) -> np.ndarray:
    import cv2

    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)

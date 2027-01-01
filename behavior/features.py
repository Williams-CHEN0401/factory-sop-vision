"""把影片變成時序模型的輸入：每 0.2 秒一筆骨架、整個畫面和手部附近的影像特徵。

影像特徵直接取自骨架模型的中間層，不必另外跑一個模型，也不必先標註零件。
近距離拍攝、看不到全身時，骨架會是空的，仍然有影像特徵可以用。
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from sop_vision.config import ModelSettings, Station
from sop_vision.perception import PersonPerception
from sop_vision.person import Person
from sop_vision.video import read_frames

FPS = 5.0
VERSION = 1  # 特徵的算法改變時加一，舊的特徵檔就會重算
SCENE_STRIDE, HAND_STRIDE = 32, 16
WRISTS, PALMS = (9, 10), (17, 18)
HAND_CONF = 0.3
SAME_PERSON_IOU = 0.3
WHOLE_FRAME = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


class Stopped(Exception):
    """系統正在關閉，工作做到一半。"""


@dataclass
class Features:
    ARRAYS: ClassVar = ("times", "pose", "scene", "hands", "keypoints")

    times: np.ndarray  # (T,) 秒
    pose: np.ndarray  # (T, P) 骨架相對於人框的位置、信心值，以及人在畫面中的位置
    scene: np.ndarray  # (T, S) 整個畫面
    hands: np.ndarray  # (T, H) 兩手附近；看不到手時為 0
    keypoints: np.ndarray  # (T, K, 3) 畫面比例 0～1，給畫面疊圖用；沒有人時為 0
    signature: str  # 用哪個模型、哪個版本算的

    @property
    def blocks(self) -> list[int]:
        return [self.pose.shape[1], self.scene.shape[1], self.hands.shape[1]]

    @property
    def person_ratio(self) -> float:
        """看得到人的時間比例。"""
        return float((self.keypoints[:, :, 2] > 0).any(axis=1).mean()) if len(self.times) else 0.0

    def save(self, path: Path) -> None:
        small = {name: getattr(self, name).astype(np.float16) for name in ("pose", "scene", "hands", "keypoints")}
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, times=self.times.astype(np.float32), signature=self.signature, **small)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> Features:
        with np.load(path) as data:
            return cls(signature=str(data["signature"]), **{name: data[name] for name in cls.ARRAYS})



def signature_of(weights: str | Path) -> str:
    """骨架模型換掉以後，舊特徵和舊的時序模型都不能再用，靠這個值判斷。"""
    path = Path(weights)
    if not path.is_file():
        return f"v{VERSION}-{path.name}"
    with path.open("rb") as file:
        return f"v{VERSION}-{hashlib.file_digest(file, 'sha256').hexdigest()[:12]}"


class FeatureExtractor:
    def __init__(self, settings: ModelSettings) -> None:
        self._perception = PersonPerception("pose", settings, tracking=False)
        self._perception.process(np.zeros((settings.imgsz, settings.imgsz, 3), np.uint8), 1.0)  # 先建立推論用的網路
        self._maps: dict[int, np.ndarray] = {}
        self._watch_backbone(settings.imgsz)
        self.signature = signature_of(settings.pose)

    def _watch_backbone(self, size: int) -> None:
        """在骨幹網路中，找出每個解析度的最後一層。"""
        network = self._perception.model.predictor.model.model
        layers = network.model[: len(network.yaml["backbone"])]
        last: dict[int, object] = {}
        probes = [
            layer.register_forward_hook(lambda module, _, output: last.__setitem__(size // output.shape[-1], module))
            for layer in layers
        ]
        self._perception.process(np.zeros((size, size, 3), np.uint8), 1.0)
        for probe in probes:
            probe.remove()
        for stride in (SCENE_STRIDE, HAND_STRIDE):
            last[stride].register_forward_hook(
                lambda _module, _, output, stride=stride: self._maps.__setitem__(stride, output[0].float().cpu().numpy())
            )

    def extract(self, video: Path, duration: float, progress: Callable[[float], None], stop: threading.Event) -> Features:
        times, people, scenes, hand_maps, shape = [], [], [], [], (1, 1)
        source = Station("video", "", str(video), WHOLE_FRAME, process_fps=FPS)
        for now, frame in read_frames(source, stop):
            shape = frame.shape[:2]
            persons = self._perception.process(frame, 1 / FPS)
            times.append(now)
            people.append(persons)
            scenes.append(self._maps[SCENE_STRIDE].mean(axis=(1, 2)))
            # 哪一位是作業員要看完整段才知道，先把每個人的手部特徵都留著。
            hand_maps.append([self._around_hands(person, shape) for person in persons])
            progress(min(now / duration, 1.0) if duration else 0.0)
        if stop.is_set():
            raise Stopped
        return self._assemble(times, people, scenes, hand_maps, shape)

    def _around_hands(self, person: Person, shape: tuple[int, int]) -> np.ndarray | None:
        grid = self._maps[HAND_STRIDE]
        _, rows, columns = grid.shape
        height, width = shape
        scale = min(rows * HAND_STRIDE / height, columns * HAND_STRIDE / width)  # 和 YOLO 前處理的縮放、置中補邊相同
        left = (columns * HAND_STRIDE - width * scale) / 2
        top = (rows * HAND_STRIDE - height * scale) / 2
        patches = []
        for index in PALMS if len(person.keypoints) > max(PALMS) else WRISTS:
            x, y, conf = person.keypoints[index]
            if conf < HAND_CONF:
                continue
            column = int(np.clip((x * scale + left) / HAND_STRIDE, 0, columns - 1))
            row = int(np.clip((y * scale + top) / HAND_STRIDE, 0, rows - 1))
            patches.append(grid[:, max(row - 1, 0) : row + 2, max(column - 1, 0) : column + 2].mean(axis=(1, 2)))
        return np.mean(patches, axis=0) if patches else None

    def _assemble(self, times, people, scenes, hand_maps, shape) -> Features:
        height, width = shape
        count = self._perception.model.model.kpt_shape[0]
        chosen = pick_operator(people)
        pose = np.zeros((len(times), count * 3 + 5), np.float32)
        hands = np.zeros((len(times), self._maps[HAND_STRIDE].shape[0]), np.float32)
        keypoints = np.zeros((len(times), count, 3), np.float32)
        for index, pick in enumerate(chosen):
            if pick is None:
                continue
            person = people[index][pick]
            pose[index] = pose_vector(person, width, height)
            keypoints[index] = person.keypoints / (width, height, 1)
            if hand_maps[index][pick] is not None:
                hands[index] = hand_maps[index][pick]
        return Features(np.array(times), pose, np.array(scenes, np.float32), hands, keypoints, self.signature)


def pose_vector(person: Person, width: int, height: int) -> np.ndarray:
    """關節點改用「相對於人框中心、除以身高」，人站遠站近才不會影響。"""
    x1, y1, x2, y2 = person.box
    tall = max(y2 - y1, 1.0)
    points = person.keypoints.copy()
    points[:, :2] = np.clip((points[:, :2] - ((x1 + x2) / 2, (y1 + y2) / 2)) / tall, -2, 2)
    points[points[:, 2] < HAND_CONF, :2] = 0
    place = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, tall / height, 1.0)
    return np.concatenate([points.reshape(-1), place]).astype(np.float32)


def pick_operator(people: list[list[Person]]) -> list[int | None]:
    """找出每張畫面的作業員：把前後重疊的人框串起來，整段影片中佔畫面最多、最久的那位優先。"""
    tracks: list[list[tuple[int, int]]] = []  # 每條軌跡是（第幾張畫面、第幾個人）
    active: list[int] = []
    for index, persons in enumerate(people):
        links, used = [], set()
        for track in active:
            last_frame, last_person = tracks[track][-1]
            before = people[last_frame][last_person].box
            overlaps = [0.0 if n in used else _iou(before, person.box) for n, person in enumerate(persons)]
            if overlaps and max(overlaps) >= SAME_PERSON_IOU:
                best = int(np.argmax(overlaps))
                used.add(best)
                tracks[track].append((index, best))
                links.append(track)
        for n in range(len(persons)):
            if n not in used:
                tracks.append([(index, n)])
                links.append(len(tracks) - 1)
        if persons:  # 短暫偵測不到時，下一張仍然接得回來
            active = links

    chosen: list[int | None] = [None] * len(people)
    for track in sorted(tracks, key=lambda track: -sum(_area(people[i][n].box) for i, n in track)):
        for index, n in track:
            if chosen[index] is None:
                chosen[index] = n
    return chosen


def _area(box: tuple) -> float:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


def _iou(a: tuple, b: tuple) -> float:
    shared = _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return shared / max(_area(a) + _area(b) - shared, 1e-6)

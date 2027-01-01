"""一批待標註的圖片：檔名規則、預標紀錄，以及給 CVAT 匯入的檔案。

資料夾內容：
    images/               要上傳到 CVAT 的圖片
    cvat_labels.json      建立 CVAT 工作時貼到 Raw 分頁的骨架定義
    cvat_annotations.zip  預標結果，格式選 Ultralytics YOLO Pose 1.0
    batch.json            預標的原始紀錄，匯回時用來比對哪些點還沒有人確認
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .person import KEYPOINT_NAMES, SKELETON

BATCH_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
PERSON_CODE_PATTERN = re.compile(r"[A-Za-z0-9-]+")  # 不能有底線，才能從檔名切回來

# 可見度沿用 YOLO 格式的 0、1、2。預標時的 1 代表「位置只是參考，還沒有人確認」。
MISSING, UNCONFIRMED, SURE = 0, 1, 2

# CVAT 新增一個人時的預設姿勢，座標 0～100，順序同 KEYPOINT_NAMES。人面向鏡頭，所以左右相反。
TEMPLATE = (
    (50, 8), (53, 5), (47, 5), (57, 7), (43, 7),
    (62, 20), (38, 20), (68, 35), (32, 35), (71, 49), (29, 49),
    (57, 52), (43, 52), (58, 72), (42, 72), (58, 91), (42, 91),
    (72, 55), (28, 55), (60, 97), (40, 97),
)  # fmt: skip


class LabelError(ValueError):
    """標註資料有問題，需要人處理。"""


@dataclass
class LabelledPerson:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2（像素）
    points: np.ndarray  # (21, 3)：x、y（像素）、可見度


def image_name(station: str, person_code: str, clip_id: str, seconds: float) -> str:
    return f"{station}__{person_code}__{clip_id}__{round(seconds * 1000):08d}"


def person_code_of(stem: str) -> str:
    """從檔名取回作業員代號。不是本工具產生的檔名時回傳空字串。"""
    parts = stem.rsplit("__", 3)
    return parts[1] if len(parts) == 4 else ""


def clip_of(stem: str) -> str:
    """從檔名取回短片代碼。"""
    return stem.rsplit("__", 2)[1]


def to_yolo_row(person: LabelledPerson, width: int, height: int) -> str:
    x1, y1, x2, y2 = person.box
    values = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
    row = ["0", *(f"{min(max(value, 0), 1):.6f}" for value in values)]
    for x, y, visibility in person.points:
        row += [f"{x / width:.6f}", f"{y / height:.6f}", str(int(visibility))] if visibility else ["0", "0", "0"]
    return " ".join(row)


class LabelBatch:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.images_dir = folder / "images"
        self.clips: list[dict] = []
        self.images: dict[str, dict] = {}

    @classmethod
    def open(cls, root: Path, name: str, create: bool = False) -> LabelBatch:
        if not BATCH_PATTERN.fullmatch(name):
            raise LabelError(f"批次名稱「{name}」只能用英數、底線、連字號")
        batch = cls(root / name)
        record = batch.folder / "batch.json"
        if record.is_file():
            data = json.loads(record.read_text(encoding="utf-8"))
            batch.clips, batch.images = data["clips"], data["images"]
        elif not create:
            raise LabelError(f"找不到批次：{batch.folder}")
        return batch

    def add_image(self, stem: str, width: int, height: int, people: list[LabelledPerson]) -> None:
        self.images[stem] = {
            "size": [width, height],
            "people": [
                {
                    "box": [round(value, 2) for value in person.box],
                    "points": [[round(float(x), 2), round(float(y), 2), int(v)] for x, y, v in person.points],
                }
                for person in people
            ],
        }

    def people(self, stem: str) -> list[LabelledPerson]:
        return [
            LabelledPerson(tuple(entry["box"]), np.array(entry["points"], float))
            for entry in self.images[stem]["people"]
        ]

    def save(self) -> None:
        """寫出紀錄和給 CVAT 的檔案。每次都整批重寫，檔案之間才不會對不上。"""
        self.folder.mkdir(parents=True, exist_ok=True)
        record = {"clips": self.clips, "images": self.images}
        (self.folder / "batch.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        (self.folder / "cvat_labels.json").write_text(json.dumps([cvat_label()], indent=2), encoding="utf-8")

        with zipfile.ZipFile(self.folder / "cvat_annotations.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            # CVAT 會把不認得的欄位當成資料集名稱，所以這裡只放必要欄位，不能直接用 pose21.yaml。
            archive.writestr(
                "data.yaml",
                f"path: .\ntrain: train.txt\nkpt_shape: [{len(KEYPOINT_NAMES)}, 3]\nnames:\n  0: person\n",
            )
            archive.writestr("train.txt", "".join(f"images/train/{stem}.jpg\n" for stem in self.images))
            for stem, entry in self.images.items():
                rows = [to_yolo_row(person, *entry["size"]) for person in self.people(stem)]
                archive.writestr(f"labels/train/{stem}.txt", "".join(row + "\n" for row in rows))


def cvat_label() -> dict:
    """CVAT 的骨架定義。子標籤的順序就是匯出時關節點的順序，不能更動。"""
    lines = [
        f'<line x1="{TEMPLATE[a][0]}" y1="{TEMPLATE[a][1]}" x2="{TEMPLATE[b][0]}" y2="{TEMPLATE[b][1]}" '
        f'data-type="edge" data-node-from="{a + 1}" data-node-to="{b + 1}"></line>'
        for a, b in SKELETON
    ]
    circles = [
        f'<circle r="0.75" cx="{x}" cy="{y}" data-type="element node" data-element-id="{number}" '
        f'data-node-id="{number}" data-label-name="{name}"></circle>'
        for number, (name, (x, y)) in enumerate(zip(KEYPOINT_NAMES, TEMPLATE), start=1)
    ]
    return {
        "name": "person",
        "type": "skeleton",
        "attributes": [],
        "sublabels": [{"name": name, "type": "points", "attributes": []} for name in KEYPOINT_NAMES],
        "svg": "\n".join(lines + circles),
    }

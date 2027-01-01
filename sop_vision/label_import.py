"""把 CVAT 匯出的標註檢查後放進訓練資料集。"""

from __future__ import annotations

import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
import yaml

from .label_batch import (
    MISSING, SURE, UNCONFIRMED, LabelBatch, LabelError, LabelledPerson, person_code_of, to_yolo_row,
)  # fmt: skip
from .person import KEYPOINT_NAMES

COUNT = len(KEYPOINT_NAMES)
SAME_PLACE = 1.0  # 像素；CVAT 來回換算的誤差遠小於這個值
SAME_PERSON_IOU = 0.3
MOVED_FAR = 0.1  # 佔人框高度
# 新增的人沒有預標的人框可用，依關節點外擴，佔關節點範圍的高度。
HEAD_MARGIN, SIDE_MARGIN = 0.08, 0.04


@dataclass
class ImportReport:
    images: Counter = field(default_factory=Counter)  # 依 train／val
    people: int = 0
    added_people: int = 0
    unconfirmed: Counter = field(default_factory=Counter)  # 依關節點名稱
    outside: int = 0
    no_points: int = 0
    box_only: list[str] = field(default_factory=list)
    unreviewed: list[str] = field(default_factory=list)
    emptied: list[str] = field(default_factory=list)
    not_exported: list[str] = field(default_factory=list)


def import_labels(batch: LabelBatch, export: Path, dataset: Path, val_people: set[str]) -> ImportReport:
    """檢查全部通過才開始寫檔，避免資料集只更新一半。"""
    exported = _read_export(export)
    unknown = sorted(set(exported) - set(batch.images))
    if unknown:
        raise LabelError(f"匯出檔有 {len(unknown)} 張圖不屬於這個批次，例如 {unknown[0]}")
    strangers = val_people - {clip["person"] for clip in batch.clips}
    if strangers:
        raise LabelError(f"這個批次沒有作業員 {', '.join(sorted(strangers))}")

    report = ImportReport(not_exported=sorted(set(batch.images) - set(exported)))
    labels: dict[str, list[LabelledPerson]] = {}
    moved = sure = 0
    for stem, rows in exported.items():
        size, before = batch.images[stem]["size"], batch.people(stem)
        people = [person for row in rows if (person := _parse_row(row, stem, size, report))]
        if before and not people:
            report.emptied.append(stem)  # 分不出是刻意刪除還是漏了匯入預標，不能當成「沒有人」拿去訓練
            continue
        pairs = _match(before, people)
        if _is_untouched(before, people, pairs):
            report.unreviewed.append(stem)
            continue
        for index, person in enumerate(people):
            old = pairs.get(index)
            if old is not None:
                far = np.linalg.norm(person.points[:, :2] - old.points[:, :2], axis=1) > MOVED_FAR * _height(old.box)
                compare = (old.points[:, 2] == SURE) & (person.points[:, 2] != MISSING)
                moved, sure = moved + int((far & compare).sum()), sure + int(compare.sum())
            _finish(person, old, size, report)
            if not (person.points[:, 2] != MISSING).any():
                report.box_only.append(stem)  # 人還在畫面上，拿掉整個人會讓模型學成那裡沒有人
        labels[stem] = people
        report.people += len(people)
    if sure and moved > sure / 2:
        raise LabelError("超過一半的關節點和預標差很遠，可能是關節點順序不同。請確認 CVAT 工作是用這個批次的 cvat_labels.json 建立的")

    splits = {stem: "val" if person_code_of(stem) in val_people else "train" for stem in labels}
    _check_no_leak(dataset, splits)
    for stem, split in splits.items():
        image_dir, label_dir = dataset / "images" / split, dataset / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        rows = [to_yolo_row(person, *batch.images[stem]["size"]) for person in labels[stem]]
        shutil.copyfile(batch.images_dir / f"{stem}.jpg", image_dir / f"{stem}.jpg")
        (label_dir / f"{stem}.txt").write_text("".join(row + "\n" for row in rows), encoding="utf-8")
        report.images[split] += 1
    return report


def _read_export(export: Path) -> dict[str, list[str]]:
    """回傳每張圖的標註行。CVAT 不會為沒有標註的圖產生檔案，要從圖片清單才知道它有被匯出。"""
    if not zipfile.is_zipfile(export):
        raise LabelError(f"{export} 不是 zip 檔")
    with zipfile.ZipFile(export) as archive:
        names = [PurePosixPath(name) for name in archive.namelist()]
        if "data.yaml" not in archive.namelist():
            raise LabelError("匯出檔裡沒有 data.yaml，匯出格式要選 Ultralytics YOLO Pose 1.0")
        settings = yaml.safe_load(archive.read("data.yaml"))
        if settings.get("kpt_shape") != [COUNT, 3]:
            raise LabelError(f"匯出檔的 kpt_shape 是 {settings.get('kpt_shape')}，應該是 [{COUNT}, 3]")
        rows: dict[str, list[str]] = {}
        for name in names:
            if name.suffix == ".txt" and len(name.parts) == 1:
                for line in archive.read(str(name)).decode("utf-8").splitlines():
                    if line.strip():
                        rows.setdefault(PurePosixPath(line.strip()).stem, [])
        for name in names:
            if name.suffix == ".txt" and "labels" in name.parts:
                text = archive.read(str(name)).decode("utf-8")
                rows[name.stem] = [line for line in text.splitlines() if line.strip()]
    return rows


def _parse_row(row: str, stem: str, size: list[int], report: ImportReport) -> LabelledPerson | None:
    values = row.split()
    if len(values) not in (5 + COUNT * 3, 6 + COUNT * 3):  # 最後可能多一個追蹤編號
        raise LabelError(f"{stem} 有一行是 {len(values)} 個數值，應該是 {5 + COUNT * 3} 個")
    points = np.array(values[5 : 5 + COUNT * 3], float).reshape(COUNT, 3)
    outside = (points[:, 2] != MISSING) & ((points[:, :2] < 0) | (points[:, :2] > 1)).any(axis=1)
    report.outside += int(outside.sum())
    points[outside] = 0
    if not (points[:, 2] != MISSING).any():
        report.no_points += 1
        return None
    points[:, :2] *= size
    return LabelledPerson(_points_box(points), points)


def _match(before: list[LabelledPerson], after: list[LabelledPerson]) -> dict[int, LabelledPerson]:
    """找出每個人原本的預標。沒動過的點越多越可能是同一人，其次看重疊程度。"""
    candidates = []
    for new_index, new in enumerate(after):
        for old_index, old in enumerate(before):
            both = (new.points[:, 2] != MISSING) & (old.points[:, 2] != MISSING)
            same = int((np.linalg.norm(new.points[:, :2] - old.points[:, :2], axis=1)[both] <= SAME_PLACE).sum())
            overlap = _iou(new.box, _points_box(old.points))
            if same >= 3 or overlap >= SAME_PERSON_IOU:
                candidates.append((same, overlap, new_index, old_index))
    pairs, used = {}, set()
    for _, _, new_index, old_index in sorted(candidates, reverse=True):
        if new_index not in pairs and old_index not in used:
            pairs[new_index] = before[old_index]
            used.add(old_index)
    return pairs


def _is_untouched(before: list[LabelledPerson], after: list[LabelledPerson], pairs: dict[int, LabelledPerson]) -> bool:
    """還有待確認的點，卻和預標一模一樣，代表這張圖還沒有人修正過。"""
    if not len(before) == len(after) == len(pairs) or not any((p.points[:, 2] == UNCONFIRMED).any() for p in before):
        return False
    return all(
        (after[index].points[:, 2] == old.points[:, 2]).all()
        and (np.linalg.norm(after[index].points[:, :2] - old.points[:, :2], axis=1) <= SAME_PLACE).all()
        for index, old in pairs.items()
    )


def _finish(person: LabelledPerson, old: LabelledPerson | None, size: list[int], report: ImportReport) -> None:
    """去掉沒有人確認過的點，並還原人框（CVAT 匯出的人框只包住關節點，會切到頭頂和身體兩側）。"""
    x1, y1, x2, y2 = person.box
    if old is None:
        report.added_people += 1
        tall = y2 - y1
        has_head = (person.points[:5, 2] != MISSING).any()
        x1, x2 = x1 - SIDE_MARGIN * tall, x2 + SIDE_MARGIN * tall
        y1, y2 = y1 - (HEAD_MARGIN if has_head else SIDE_MARGIN) * tall, y2 + SIDE_MARGIN * tall
    else:
        untouched = (
            (old.points[:, 2] == UNCONFIRMED)
            & (person.points[:, 2] == UNCONFIRMED)
            & (np.linalg.norm(person.points[:, :2] - old.points[:, :2], axis=1) <= SAME_PLACE)
        )
        report.unconfirmed.update(KEYPOINT_NAMES[index] for index in np.flatnonzero(untouched))
        person.points[untouched] = 0
        if (person.points[:, 2] != MISSING).any():
            x1, y1, x2, y2 = _points_box(person.points)
        x1, y1 = min(x1, old.box[0]), min(y1, old.box[1])
        x2, y2 = max(x2, old.box[2]), max(y2, old.box[3])
    person.box = (max(x1, 0), max(y1, 0), min(x2, size[0]), min(y2, size[1]))


def _check_no_leak(dataset: Path, splits: dict[str, str]) -> None:
    """同一位作業員不能同時出現在訓練和驗證資料，否則成績會偏高。"""
    owners: dict[str, set[str]] = {}
    for stem, split in splits.items():
        owners.setdefault(person_code_of(stem), set()).add(split)
    for split in ("train", "val"):
        for path in (dataset / "images" / split).glob("*.jpg"):
            if code := person_code_of(path.stem):
                owners.setdefault(code, set()).add(split)
    mixed = sorted(code for code, used in owners.items() if len(used) > 1)
    if mixed:
        raise LabelError(f"作業員 {', '.join(mixed)} 會同時出現在訓練和驗證資料，請調整 --val")


def _points_box(points: np.ndarray) -> tuple[float, float, float, float]:
    used = points[points[:, 2] != MISSING, :2]
    return (*used.min(axis=0).tolist(), *used.max(axis=0).tolist())


def _height(box: tuple) -> float:
    return max(box[3] - box[1], 1.0)


def _iou(a: tuple, b: tuple) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)

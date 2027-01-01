"""把每日取樣的圖片整理成 17 點訓練資料集。標註來自大模型，讓小模型向它學習。

大模型沒有手掌和腳尖，所以這裡只有官方 17 點；21 點要用人工修正過的資料，由 train_pose.py 訓練。

驗證用的短片永遠不拿去訓練：同一段短片的畫面很像，混在一起成績會虛高。人工修正的也是這些短片，
所以修正過後，驗證成績就是和人的答案比，而不是和大模型比。
"""

from __future__ import annotations

import os
import shutil
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path

import numpy as np
import yaml

from .config import ROOT
from .label_batch import SURE, LabelBatch, LabelError, LabelledPerson, clip_of, to_yolo_row

POINTS = 17
HELD_OUT_SHARE = 0.1  # 每天留一成的短片當驗證
FIX_COUNT = 50  # 每天挑幾張給人修正
FIX_SUFFIX = "_fix"
MAX_SIDE = 1280  # 訓練時會縮到 640，保留兩倍就夠；4K 原圖每一輪都要重新解碼，會拖慢訓練


@dataclass
class AutoReport:
    data: Path
    images: Counter = field(default_factory=Counter)  # 依 train／val
    people: Counter = field(default_factory=Counter)
    clips: Counter = field(default_factory=Counter)
    checked_by_people: bool = False  # 驗證資料是不是人工修正過的
    same_model: int = 0
    synthetic: int = 0  # 訓練資料裡有幾張是合成的


def held_out(batch: LabelBatch) -> set[str]:
    """這一批裡留作驗證的短片。代碼是雜湊值，照它排序等於隨機，而且每次算出來都一樣。"""
    clips = sorted(clip["id"] for clip in batch.clips if clip["images"])
    return set(clips[: ceil(len(clips) * HELD_OUT_SHARE)]) if len(clips) > 1 else set()


def make_fix_batch(batch: LabelBatch, count: int = FIX_COUNT) -> LabelBatch | None:
    """從驗證用的短片平均挑幾張，另外成為一批，給人在 CVAT 修正。"""
    clips = held_out(batch)
    stems = [stem for stem in sorted(batch.images) if clip_of(stem) in clips]
    if not stems:
        return None
    picked = {stems[round(position)] for position in np.linspace(0, len(stems) - 1, min(count, len(stems)))}
    fix = LabelBatch(batch.folder.with_name(batch.folder.name + FIX_SUFFIX))
    fix.images_dir.mkdir(parents=True, exist_ok=True)
    for stem in sorted(picked):
        fix.images[stem] = batch.images[stem]
        target = fix.images_dir / f"{stem}.jpg"
        if not target.exists():
            try:
                os.link(batch.images_dir / target.name, target)  # 同一個檔案的另一個名字，不多佔空間
            except OSError:
                shutil.copyfile(batch.images_dir / target.name, target)
    fix.clips = [clip | {"images": sum(clip_of(stem) == clip["id"] for stem in picked)} for clip in batch.clips if clip["id"] in clips]
    fix.save()
    return fix


def build(samples: Path, corrected: Path, target: Path, student: str, pattern: str, synthetic: str = "") -> AutoReport:
    """samples 是每日取樣的資料夾，corrected 是人工修正過的 21 點資料集（可以還沒有）。

    synthetic 是要加入哪些合成批次，空字串代表不用。合成的只放進訓練，驗證一定要用真實的圖片。
    """
    report = AutoReport(target / "data.yaml")
    human = {split: sorted((corrected / "images" / split).glob("*.jpg")) for split in ("train", "val")}
    report.checked_by_people = bool(human["val"])
    human_clips = {clip_of(path.stem) for paths in human.values() for path in paths}

    wanted: dict[str, tuple[str, Path, list[str]]] = {}
    for split, paths in human.items():
        for path in paths:
            rows = (corrected / "labels" / split / f"{path.stem}.txt").read_text(encoding="utf-8").splitlines()
            wanted[path.stem] = split, path, [" ".join(row.split()[: 5 + POINTS * 3]) for row in rows if row.strip()]
    for batch in daily_batches(samples, pattern):
        aside = held_out(batch)
        labelers = {clip["id"]: clip.get("labeler") for clip in batch.clips}
        for stem in batch.images:
            clip = clip_of(stem)
            if labelers.get(clip) in (None, Path(student).stem):
                report.same_model += 1  # 用自己的答案教自己，不會變準
                continue
            split = "val" if clip in aside else "train"
            if clip in human_clips or (split == "val" and report.checked_by_people):
                continue  # 同一段短片有人工答案時只用人工的；有人工的驗證資料時，不再混入大模型的答案
            people = batch.people(stem)
            wanted[stem] = split, batch.images_dir / f"{stem}.jpg", [_row(person, batch.images[stem]["size"]) for person in people]
    for batch in daily_batches(samples, synthetic) if synthetic else ():
        report.synthetic += len(batch.images)
        for stem, entry in batch.images.items():
            wanted[stem] = "train", batch.images_dir / f"{stem}.jpg", [_row(person, entry["size"]) for person in batch.people(stem)]
    for split in ("train", "val"):
        chosen = {stem: item for stem, item in wanted.items() if item[0] == split}
        if not chosen:
            raise LabelError(f"沒有可以當{'訓練' if split == 'train' else '驗證'}資料的圖片。至少要有兩段由大模型標註的短片")
        _write(target, split, chosen)
        report.images[split] = len(chosen)
        report.people[split] = sum(len(rows) for _, _, rows in chosen.values())
        report.clips[split] = len({clip_of(stem) for stem in chosen})
    _write_settings(report.data)
    return report


def daily_batches(samples: Path, pattern: str) -> Iterator[LabelBatch]:
    for folder in sorted(samples.glob(pattern)):
        if (folder / "batch.json").is_file() and not folder.name.endswith(FIX_SUFFIX):
            yield LabelBatch.open(samples, folder.name)


def _row(person: LabelledPerson, size: list[int]) -> str:
    points = person.points[:POINTS].copy()
    points[points[:, 2] != SURE] = 0  # 大模型沒把握的點不當成答案
    return to_yolo_row(LabelledPerson(person.box, points), *size)


def _write(target: Path, split: str, chosen: dict[str, tuple[str, Path, list[str]]]) -> None:
    images, labels = target / "images" / split, target / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for folder in (images, labels):  # 上次整理的、這次不用的
        for path in folder.iterdir():
            if path.suffix in (".jpg", ".txt") and path.stem not in chosen:
                path.unlink()
    for stem, (_, _, rows) in chosen.items():
        (labels / f"{stem}.txt").write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda item: _shrink(item[1][1], images / f"{item[0]}.jpg"), chosen.items()))


def _shrink(source: Path, target: Path) -> None:
    import cv2

    if target.is_file():
        return
    image = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    scale = min(MAX_SIDE / max(image.shape[:2]), 1)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    target.write_bytes(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())


def _write_settings(path: Path) -> None:
    """前 17 點的設定和 21 點相同，直接取自 pose21.yaml，避免兩邊寫得不一樣。"""
    full = yaml.safe_load((ROOT / "config" / "pose21.yaml").read_text(encoding="utf-8"))
    data = {
        "path": str(path.parent.resolve()), "train": "images/train", "val": "images/val",
        "kpt_shape": [POINTS, 3], "flip_idx": full["flip_idx"][:POINTS], "kpt_oks_sigmas": full["kpt_oks_sigmas"][:POINTS],
        "names": full["names"], "kpt_names": {0: full["kpt_names"][0][:POINTS]},
    }  # fmt: skip
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

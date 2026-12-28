"""訓練前檢查骨架資料集，避免標註格式錯誤到訓練途中才發現。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_REPORTED = 20


@dataclass
class DatasetReport:
    images: dict[str, int] = field(default_factory=dict)
    people: dict[str, int] = field(default_factory=dict)
    unlabelled: dict[str, int] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def check_dataset(yaml_path: str | Path) -> DatasetReport:
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    report = DatasetReport()
    count, dims = data["kpt_shape"]
    _check_keypoint_settings(data, count, report)

    root = Path(data["path"])
    for split in ("train", "val"):
        folder = root / data[split]
        if not folder.is_dir():
            report.problems.append(f"找不到 {split} 圖片資料夾：{folder}")
            continue
        images = [path for path in sorted(folder.rglob("*")) if path.suffix.lower() in IMAGE_SUFFIXES]
        report.images[split], report.people[split], report.unlabelled[split] = len(images), 0, 0
        if not images:
            report.problems.append(f"{split} 沒有圖片：{folder}")
        for image in images:
            label = _label_path(image)
            if not label.is_file():
                report.unlabelled[split] += 1  # Ultralytics 會當成「沒有人」的背景圖
                continue
            for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                report.people[split] += 1
                problem = _check_row(line.split(), count, dims, len(data["names"]))
                if problem:
                    report.problems.append(f"{label} 第 {number} 行：{problem}")
    return report


def _check_keypoint_settings(data: dict, count: int, report: DatasetReport) -> None:
    flip = data.get("flip_idx") or []
    if sorted(flip) != list(range(count)):
        report.problems.append(f"flip_idx 必須剛好包含 0～{count - 1} 各一次")
    elif any(flip[flip[index]] != index for index in range(count)):
        report.problems.append("flip_idx 的左右沒有互相對應")
    if len(data.get("kpt_oks_sigmas") or []) != count:
        report.problems.append(f"kpt_oks_sigmas 必須有 {count} 個值")
    for name, points in (data.get("kpt_names") or {}).items():
        if len(points) != count:
            report.problems.append(f"kpt_names 的類別 {name} 必須有 {count} 個名稱")


def _label_path(image: Path) -> Path:
    """和 Ultralytics 相同：把路徑中最後一個 images 資料夾換成 labels。"""
    parts = list(image.parts)
    index = len(parts) - 1 - parts[::-1].index("images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def _check_row(values: list[str], count: int, dims: int, class_count: int) -> str | None:
    expected = 5 + count * dims
    if len(values) != expected:
        return f"有 {len(values)} 個數值，應該是 {expected} 個"
    try:
        numbers = [float(value) for value in values]
    except ValueError:
        return "含有不是數字的內容"
    if numbers[0] not in range(class_count):
        return f"類別 {values[0]} 不存在"
    if not all(0 <= value <= 1 for value in numbers[1:5]):
        return "人框座標要換算成 0～1"
    points = [numbers[start : start + dims] for start in range(5, expected, dims)]
    if any(not 0 <= value <= 1 for point in points for value in point[:2]):
        return "關節點座標要換算成 0～1"
    if dims == 3 and any(point[2] not in (0, 1, 2) for point in points):
        return "可見度只能是 0、1、2"
    return None

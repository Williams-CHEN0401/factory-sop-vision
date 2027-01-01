"""標註前置工具：抽圖並預標，人工在 CVAT 修正後再匯回訓練資料集。

範例：
    python label_tool.py extract videos\\a.mp4 --batch b01 --station station_1 --person op1 --preview
    python label_tool.py import  exports\\b01.zip --batch b01 --val op3
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from sop_vision.config import STATION_ID_PATTERN, ConfigError, ModelSettings, samples_folder
from sop_vision.label_batch import LabelBatch, LabelError
from sop_vision.label_import import ImportReport, import_labels
from sop_vision.video import VideoError

log = logging.getLogger("label_tool")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="骨架標註前置工具")
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="從影片抽圖並預標")
    extract.add_argument("videos", nargs="+", type=Path, help="同一位作業員的一段或多段影片檔")
    extract.add_argument("--batch", required=True, help="批次名稱；相同名稱會加到同一批")
    extract.add_argument("--station", required=True, help="工位代號，例如 station_1")
    extract.add_argument("--person", required=True, help="作業員的匿名代號，例如 op1；不要用姓名或工號")
    extract.add_argument("--weights", default="yolo26x-pose.pt", help="預標用的模型；有自訓 21 點模型後可改用它")
    extract.add_argument("--every", type=float, default=2.0, help="每隔幾秒看一張")
    extract.add_argument("--max-images", type=int, default=200, help="每段影片最多選幾張")
    extract.add_argument("--min-change", type=float, default=0.03, help="姿勢變動低於身高的這個比例就略過；0 為不略過")
    extract.add_argument("--conf", type=float, default=0.25, help="人框的最低信心值")
    extract.add_argument("--imgsz", type=int, default=640)
    extract.add_argument("--device", help="0 代表第一張 GPU；不填為自動")
    extract.add_argument("--preview", action="store_true", help="另存畫上預標結果的圖片")

    back = commands.add_parser("import", help="把 CVAT 匯出的標註放進訓練資料集")
    back.add_argument("export", type=Path, help="CVAT 匯出的 zip（Ultralytics YOLO Pose 1.0）")
    back.add_argument("--batch", required=True)
    back.add_argument("--val", required=True, nargs="*", metavar="PERSON", help="放進驗證資料的作業員；都不放就只寫 --val")
    back.add_argument("--data", default="config/pose21.yaml", help="資料集設定檔")

    for command in (extract, back):
        command.add_argument("--root", type=Path, help="批次的上層資料夾；不填就用 config/storage.yaml 的設定")
    return parser.parse_args()


def run_extract(args: argparse.Namespace) -> None:
    from sop_vision.perception import PersonPerception
    from sop_vision.prelabel import extract_clip

    if not STATION_ID_PATTERN.fullmatch(args.station):
        raise LabelError(f"工位代號「{args.station}」只能用英數、底線、連字號")
    if args.every <= 0 or args.max_images < 1:
        raise LabelError("--every 要大於 0，--max-images 至少是 1")
    for video in args.videos:
        if not video.is_file():
            raise LabelError(f"找不到影片檔：{video}")

    batch = LabelBatch.open(args.root, args.batch, create=True)
    settings = ModelSettings(pose=args.weights, imgsz=args.imgsz, device=args.device, detect_conf=args.conf)
    perception = PersonPerception("pose", settings, tracking=False)
    for video in args.videos:
        extract_clip(
            batch, perception, video, args.station, args.person,
            args.every, args.max_images, args.min_change, settings.keypoint_conf, args.preview,
        )  # fmt: skip
    people = sum(len(entry["people"]) for entry in batch.images.values())
    print(f"\n批次 {args.batch} 共 {len(batch.images)} 張圖、{people} 個人：{batch.folder.resolve()}")
    print("下一步：在 CVAT 建立工作並匯入 cvat_annotations.zip，步驟見 README。")


def run_import(args: argparse.Namespace) -> None:
    batch = LabelBatch.open(args.root, args.batch)
    dataset = Path(yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))["path"])
    report = import_labels(batch, args.export, dataset, set(args.val))
    print_report(report)
    if not report.images:
        raise LabelError("沒有任何圖片可以放進資料集")
    print(f"\n已放進 {dataset.resolve()}")
    print("下一步：python train_pose.py --check-only")


def print_report(report: ImportReport) -> None:
    print(f"訓練 {report.images['train']} 張、驗證 {report.images['val']} 張，共 {report.people} 個人")
    if report.added_people:
        print(f"- 人工新增 {report.added_people} 個人，人框依關節點推估")
    if report.unconfirmed:
        total = sum(report.unconfirmed.values())
        detail = "、".join(f"{name} {count}" for name, count in report.unconfirmed.most_common(6))
        print(f"- {total} 個待確認的點沒有人動過，不列入訓練（最多的是 {detail}）")
    if report.outside:
        print(f"- {report.outside} 個點在畫面外，不列入訓練")
    if report.no_points:
        print(f"- {report.no_points} 個人沒有任何可用的點，已略過")
    for title, stems in (
        ("個人的點都沒有人確認過，只保留人框，請到 CVAT 補標或刪除", report.box_only),
        ("張圖和預標完全相同，看起來還沒修正，已略過", report.unreviewed),
        ("張圖原本有人、匯出後沒有，已略過，請到 CVAT 確認", report.emptied),
        ("張圖不在匯出檔裡，已略過", report.not_exported),
    ):
        if stems:
            print(f"- {len(stems)} {title}：{', '.join(stems[:5])}{' …' if len(stems) > 5 else ''}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    try:
        args.root = args.root or samples_folder()
        (run_extract if args.command == "extract" else run_import)(args)
    except (ConfigError, LabelError, VideoError) as error:
        log.error("錯誤：%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

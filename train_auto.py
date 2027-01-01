"""用每日取樣的圖片微調 17 點骨架模型，再和原本的模型比較，確認變準才建議換上。

範例：
    python train_auto.py --build-only          只整理資料集，看有多少圖片
    python train_auto.py                       整理、訓練、比較
    python train_auto.py --device 0            用 NVIDIA GPU 訓練
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from sop_vision.auto_dataset import AutoReport, build
from sop_vision.config import ROOT, ConfigError, samples_folder
from sop_vision.label_batch import LabelError
from sop_vision.pose_dataset import MAX_REPORTED, check_dataset

RUNS = ROOT / "runs" / "pose"
CPU_EPOCHS, GPU_EPOCHS = 10, 100
CPU_SECONDS = 0.9  # 這台 Xeon Silver 4208 實測，不動特徵層時每張圖訓練一次的秒數
BACKBONE_LAYERS = 10  # 只有 CPU 時不動前面的特徵層，省時間，也較不會忘掉原本學會的
LEARNING_RATE = 0.0001  # 自動選的 0.002 適合從頭訓練，微調時會先把原本學會的沖掉；實測 0.0001 最好
FEW_PEOPLE = 200  # 驗證的人數少於這個數字時，成績的誤差很大
MIN_GAIN = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="用每日取樣的圖片微調 17 點骨架模型")
    parser.add_argument("--samples", type=Path, help="每日取樣的資料夾；不填就用 config/storage.yaml 的設定")
    parser.add_argument("--batches", default="daily_*", help="要用哪些批次，例如 daily_202701*")
    parser.add_argument("--synthetic", default="synth_*", help="要加入哪些合成批次，例如 synth_202701*；不用時填 \"\"")
    parser.add_argument("--corrected", type=Path, default=ROOT / "datasets" / "factory-pose", help="人工修正過的資料集")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "auto-pose", help="整理好的資料集放在哪裡")
    parser.add_argument("--weights", default=str(ROOT / "yolo26s-pose.pt"), help="起點模型，也是比較的對象")
    parser.add_argument("--epochs", type=int, help=f"不填時，GPU 為 {GPU_EPOCHS}，CPU 為 {CPU_EPOCHS}")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="顯示記憶體不足時調小；-1 為自動")
    parser.add_argument("--device", help="0 代表第一張 GPU，cpu 為不用 GPU；不填為自動")
    parser.add_argument("--build-only", action="store_true", help="只整理資料集，不訓練")
    return parser.parse_args()


def print_report(report: AutoReport) -> None:
    for split, title in (("train", "訓練"), ("val", "驗證")):
        print(f"{title}：{report.images[split]} 張圖片、{report.people[split]} 個人，來自 {report.clips[split]} 段短片")
    if report.synthetic:
        print(f"- 訓練圖片裡有 {report.synthetic} 張是合成的；驗證只用真實的圖片")
    if report.same_model:
        print(f"- {report.same_model} 張不是由大模型標註，已略過")
    if report.checked_by_people:
        print("- 驗證資料是人工修正過的，成績就是準確度")
    else:
        print("- 還沒有人工修正過的驗證資料，成績只代表和大模型有多接近，不是準確度")
    if report.people["val"] < FEW_PEOPLE:
        print(f"- 驗證資料不到 {FEW_PEOPLE} 個人，成績的誤差會很大，只能參考")


def score(weights: str | Path, data: Path, args: argparse.Namespace) -> dict[str, float]:
    from ultralytics import YOLO

    result = YOLO(weights).val(
        data=str(data), imgsz=args.imgsz, batch=8, device=args.device, plots=False, verbose=False, workers=0,
        project=str(RUNS), name="score", exist_ok=True,
    )  # fmt: skip
    return {"骨架": float(result.pose.map), "骨架（寬鬆）": float(result.pose.map50), "人框": float(result.box.map)}


def train(args: argparse.Namespace, report: AutoReport, name: str) -> Path:
    import torch
    from ultralytics import YOLO

    on_cpu = args.device == "cpu" or not torch.cuda.is_available()
    epochs = args.epochs or (CPU_EPOCHS if on_cpu else GPU_EPOCHS)
    if on_cpu:
        hours = report.images["train"] * epochs * CPU_SECONDS / 3600
        print(f"\n沒有使用 GPU，訓練 {epochs} 輪大約要 {hours:.1f} 小時")
    model = YOLO(args.weights)
    model.train(
        data=str(report.data),
        epochs=epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        freeze=BACKBONE_LAYERS if on_cpu else None,
        optimizer="AdamW",
        lr0=LEARNING_RATE,
        warmup_epochs=1,
        warmup_bias_lr=0.0,
        nbs=max(args.batch, 16),  # 每一批都更新一次，不累積到 64 張
        project=str(RUNS),
        name=name,
        workers=2,
    )
    return Path(model.trainer.best)


def main() -> int:
    args = parse_args()
    try:
        report = build(args.samples or samples_folder(), args.corrected, args.data, args.weights, args.batches, args.synthetic)
    except (ConfigError, LabelError) as error:
        print(f"錯誤：{error}", file=sys.stderr)
        return 1
    print_report(report)
    problems = check_dataset(report.data).problems
    if problems:
        print(f"\n資料集有 {len(problems)} 個問題：", *problems[:MAX_REPORTED], sep="\n  - ")
        return 1
    if args.build_only:
        return 0

    started = time.time()
    before = score(args.weights, report.data, args)
    best = train(args, report, f"auto_{datetime.now():%Y%m%d_%H%M%S}")
    after = score(best, report.data, args)

    print(f"\n訓練和比較共花 {(time.time() - started) / 60:.0f} 分鐘")
    print("成績（mAP，0～1，越高越好）")
    for key in before:
        print(f"  {key}：{before[key]:.3f} → {after[key]:.3f}（{after[key] - before[key]:+.3f}）")
    better = after["骨架"] - before["骨架"] >= MIN_GAIN
    record = {"before": before, "after": after, "checked_by_people": report.checked_by_people, "images": report.images, "people": report.people}
    (best.parent.parent / "comparison.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if not better:
        print(f"\n沒有明顯變好，請繼續用原本的模型。這次的結果留在 {best}")
    elif not report.checked_by_people:
        print(f"\n更接近大模型了，但還沒有人工答案可以驗收。請先修正 _fix 批次再重新比較，不要直接換上。模型在 {best}")
    else:
        print(f"\n變準了。要換上時，用這個指令啟動系統（影片會重新處理一次）：\npython app.py --weights \"{best}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())

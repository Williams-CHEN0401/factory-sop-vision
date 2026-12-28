"""以官方骨架模型為起點，用現場標註的圖片微調出 21 點骨架模型。

範例：
    python train_pose.py --check-only
    python train_pose.py --epochs 100 --batch 16 --device 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sop_vision.pose_dataset import MAX_REPORTED, check_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="微調 21 點骨架模型")
    parser.add_argument("--data", default="config/pose21.yaml", help="資料集設定檔")
    parser.add_argument("--weights", default="yolo26s-pose.pt", help="起點模型")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="顯示記憶體不足時調小；-1 為自動")
    parser.add_argument("--device", help="0 代表第一張 GPU；不填為自動")
    parser.add_argument("--name", default="pose21", help="訓練結果的資料夾名稱")
    parser.add_argument("--check-only", action="store_true", help="只檢查資料集，不訓練")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = check_dataset(args.data)
    for split, count in report.images.items():
        print(f"{split}：{count} 張圖片，{report.people[split]} 個人，{report.unlabelled[split]} 張沒有標註檔")
    if report.problems:
        print(f"\n發現 {len(report.problems)} 個問題：")
        for problem in report.problems[:MAX_REPORTED]:
            print(f"  - {problem}")
        if len(report.problems) > MAX_REPORTED:
            print(f"  …另外還有 {len(report.problems) - MAX_REPORTED} 個")
        return 1
    print("資料集檢查通過")
    if args.check_only:
        return 0

    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(Path("runs/pose").resolve()),
        name=args.name,
    )
    print(f"\n最佳模型：{model.trainer.best}")
    print("把這個路徑填到 config/stations.yaml 的 model.pose，就會改用自訓模型。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

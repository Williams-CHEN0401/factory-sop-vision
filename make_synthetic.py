"""把每日取樣的人貼到工廠照片上，生成骨架訓練圖片。

範例：
    python make_synthetic.py                       處理所有還沒生成過的每日批次
    python make_synthetic.py --redo                換了新照片，全部重新生成（剪好的人會沿用）
    python make_synthetic.py --count 50            先生成少量看看效果
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from sop_vision.auto_dataset import daily_batches, held_out
from sop_vision.config import ROOT, ConfigError, ModelSettings, samples_folder
from sop_vision.cutout import Cutout, PersonCutter, cut_batch
from sop_vision.draw import draw_prelabel
from sop_vision.label_batch import LabelBatch, LabelError, image_name
from sop_vision.prelabel import encode_jpeg
from sop_vision.synthesis import Scene, compose, read_background, read_scene

PREVIEWS = 30
FEW_PEOPLE = 50

HOW_TO = """找不到工廠照片。請在 {folder} 裡，為每個拍攝位置建一個資料夾，放入：
  1. 空景：完全沒有人的照片，5 張以上，包含不同時間的光線
  2. 站位照：同樣的角度，一個人分別站在作業範圍的前、後、左、右，從頭到腳都要入鏡
最好直接從監視器截圖；用手機拍時，位置、高度和角度要和監視器相同，並用腳架固定。"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="把每日取樣的人貼到工廠照片上，生成骨架訓練圖片")
    parser.add_argument("--samples", type=Path, help="每日取樣的資料夾；不填就用 config/storage.yaml 的設定")
    parser.add_argument("--backgrounds", type=Path, help="工廠照片的資料夾；不填就是樣本資料夾裡的 backgrounds")
    parser.add_argument("--batches", default="daily_*", help="要用哪些批次的人，例如 daily_202701*")
    parser.add_argument("--count", type=int, default=1000, help="每個批次生成幾張")
    parser.add_argument("--redo", action="store_true", help="已經生成過的批次也重新生成")
    parser.add_argument("--cutter", default=str(ROOT / "yolo26x-seg.pt"), help="剪人用的分割模型；檔案不在時會自動下載約 142 MB")
    parser.add_argument("--labeler", default=str(ROOT / "yolo26x-pose.pt"), help="看照片裡有沒有人用的骨架模型")
    parser.add_argument("--device", help="0 代表第一張 GPU；不填為自動")
    return parser.parse_args()


def generate(target: LabelBatch, scenes: list[Scene], people: list[Cutout], count: int, labeler: str, show) -> None:
    """生成一批圖片。重新生成時，先清掉這一批上次生成的。"""
    import cv2

    rng = random.Random(target.folder.name)  # 同樣的資料每次生成的結果相同
    for folder in (target.images_dir, target.folder / "preview"):
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.glob("*.jpg"):
            path.unlink()
    target.clips, target.images = [], {}
    shown = {round(position) for position in np.linspace(0, count - 1, min(PREVIEWS, count))}
    made, done = f"{int(time.time()):x}", 0  # 每次生成都用新的代碼：訓練資料集看到相同檔名時，會沿用舊圖片
    for number, scene in enumerate(scenes, 1):
        share = count // len(scenes) + (number <= count % len(scenes))
        backgrounds = [read_background(path) for path in scene.photos]
        clip = f"{made}s{number}"
        for index in range(share):
            show(f"合成：第 {done + 1}/{count} 張（{scene.name}）")
            # 每張空景先原樣放一張，讓模型學會現場的機台和設備不是人
            empty = index < min(len(backgrounds), share // 10)
            image, labels = (backgrounds[index], []) if empty else compose(scene, rng.choice(backgrounds), people, rng)
            stem = image_name(f"scene{number}", "synth", clip, index / 1000)
            (target.images_dir / f"{stem}.jpg").write_bytes(encode_jpeg(image))
            target.add_image(stem, image.shape[1], image.shape[0], labels)
            if done in shown:
                small = cv2.resize(draw_prelabel(image, labels), None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA)
                (target.folder / "preview" / f"{stem}.jpg").write_bytes(encode_jpeg(small))
            done += 1
        target.clips.append({"id": clip, "file": "", "station": scene.name, "person": "synth", "images": share, "labeler": labeler})
    target.save()


def main() -> int:
    from sop_vision.perception import PersonPerception

    args = parse_args()
    if sys.platform == "win32":  # 讓同一台電腦上的每日取樣和網站優先
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    started, last = time.time(), [0.0]

    def show(text: str) -> None:
        if time.time() - last[0] >= 1:
            last[0] = time.time()
            print(f"\r{text:<60}", end="", flush=True)

    try:
        if args.count < 1:
            raise LabelError("--count 至少要 1")
        samples = args.samples or samples_folder()
        photos = args.backgrounds or samples / "backgrounds"
        folders = sorted(path for path in photos.iterdir() if path.is_dir()) if photos.is_dir() else []
        if not folders:
            raise LabelError(HOW_TO.format(folder=photos))
        batches = list(daily_batches(samples, args.batches))
        if not batches:
            raise LabelError(f"在 {samples} 找不到符合 {args.batches} 的每日批次")
        waiting = [(batch, f"synth_{batch.folder.name.removeprefix('daily_')}") for batch in batches]
        waiting = [(batch, name) for batch, name in waiting if args.redo or not (samples / name / "batch.json").is_file()]
        if not waiting:
            print("每個批次都生成過了。換了新照片要重新生成時，請加上 --redo")
            return 0

        settings = ModelSettings(pose=args.labeler, device=args.device)
        perception = PersonPerception("pose", settings, tracking=False)
        scenes = [read_scene(folder, perception, settings.keypoint_conf) for folder in folders]
        for scene in scenes:
            print(f"{scene.name}：{len(scene.photos)} 張空景、{len(scene.feet)} 個站位")
        cutter = PersonCutter(args.cutter, args.device)
        for batch, name in waiting:
            # 留作驗證的短片不能拿來生成，否則同一個人會同時出現在訓練和驗證
            people = cut_batch(batch, samples / "cutouts" / batch.folder.name, cutter, held_out(batch), show)
            print(f"\r{batch.folder.name}：剪出 {len(people)} 個合用的人{'':<40}")
            if not people:
                print("  沒有合用的人，略過。需要全身入鏡、沒有被擋住、不是騎車的人")
                continue
            if len(people) < FEW_PEOPLE:
                print(f"  少於 {FEW_PEOPLE} 人，生成的圖片會很像，幫助有限")
            target = LabelBatch(samples / name)
            generate(target, scenes, people, args.count, Path(args.labeler).stem, show)
            print(f"\r{name}：生成 {len(target.images)} 張，放在 {target.folder}{'':<20}")
    except (ConfigError, LabelError) as error:
        print(f"\n錯誤：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已停止。剪好的人會保留，下次接著做")
        return 1
    print(f"完成，共 {(time.time() - started) / 60:.0f} 分鐘。請先看 preview 資料夾，覺得合理再執行 train_auto.py")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    sys.exit(main())

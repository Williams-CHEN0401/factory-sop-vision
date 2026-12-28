"""執行人形偵測、人員追蹤或骨架偵測。

範例：
    python run.py --mode pose --station station_1 --show
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from pathlib import Path

from sop_vision.config import ConfigError, load_config
from sop_vision.perception import MODES, PersonPerception
from sop_vision.video import VideoError, read_frames
from sop_vision.worker import run_station

log = logging.getLogger("run")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="工位人員分析")
    parser.add_argument("--mode", choices=MODES, default="pose", help="detect 找人；track 加上追蹤；pose 再加上骨架")
    parser.add_argument("--config", default="config/stations.yaml", help="工位設定檔")
    parser.add_argument("--station", action="append", help="只執行指定工位，可重複使用；不填就全部執行")
    parser.add_argument("--out", type=Path, default=Path("output"), help="結果資料夾")
    parser.add_argument("--show", action="store_true", help="開視窗顯示結果，按 q 或 Esc 結束")
    parser.add_argument("--save-video", action="store_true", help="另存畫上結果的影片（會拍到人，注意保存規定）")
    parser.add_argument("--max-seconds", type=float, help="每個工位只處理前幾秒")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings, stations = load_config(args.config, args.station)
        # 逐一載入，避免多個執行緒同時下載同一個模型檔。
        perceptions = [PersonPerception(args.mode, settings) for _ in stations]
    except (ConfigError, OSError) as error:
        log.error("%s", error)
        return 2

    stop = threading.Event()
    failed: list[str] = []
    images: dict = {}

    def work(station, perception) -> None:
        try:
            path = run_station(
                station,
                perception,
                read_frames(station, stop),
                args.out,
                save_video=args.save_video,
                max_seconds=args.max_seconds,
                on_image=images.__setitem__ if args.show else None,
            )
            log.info("%s：結果已存到 %s", station.id, path)
        except VideoError as error:
            failed.append(station.id)
            log.error("%s", error)
        except Exception:  # 一個工位出錯，不影響其他工位
            failed.append(station.id)
            log.exception("%s：處理失敗", station.id)

    threads = [
        threading.Thread(target=work, args=pair, name=pair[0].id, daemon=True) for pair in zip(stations, perceptions)
    ]
    for thread in threads:
        thread.start()
    try:
        while any(thread.is_alive() for thread in threads):
            if args.show:
                show(images, stop)
            else:
                stop.wait(0.2)
    except KeyboardInterrupt:
        log.info("收到中斷，正在結束")
        stop.set()
    for thread in threads:
        thread.join(timeout=15)
    return 1 if failed else 0


def show(images: dict, stop: threading.Event) -> None:
    import cv2

    for station_id, image in list(images.items()):
        cv2.namedWindow(station_id, cv2.WINDOW_NORMAL)
        cv2.imshow(station_id, image)
    if images:
        if cv2.waitKey(15) & 0xFF in (27, ord("q")):
            stop.set()
    else:
        stop.wait(0.05)


if __name__ == "__main__":
    sys.exit(main())

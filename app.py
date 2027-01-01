"""啟動行為分析系統，然後用瀏覽器開啟 http://localhost:8096

範例：
    python app.py
    python app.py --weights runs/pose/<名稱>/weights/best.pt --device 0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import psutil

from sop_vision.config import ConfigError, ModelSettings, samples_folder

ROOT = Path(__file__).parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="作業行為分析系統")
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--data", type=Path, default=ROOT / "projects", help="影片、標記和模型存放的資料夾")
    parser.add_argument("--labeling", type=Path, help="每日取樣的短片和圖片存放的資料夾；不填就用 config/storage.yaml 的設定")
    parser.add_argument("--weights", default=str(ROOT / "yolo26s-pose.pt"), help="骨架模型；換掉後會重新處理所有影片")
    parser.add_argument("--labeler", default=str(ROOT / "yolo26x-pose.pt"), help="每日取樣用來標註的大模型；檔案不在時會自動下載約 126 MB")
    parser.add_argument("--device", help="0 代表第一張 GPU；不填為自動")
    return parser.parse_args()


def main() -> int:
    from behavior.capture import Capture
    from behavior.daily import Daily
    from behavior.server import Server
    from behavior.service import Service
    from behavior.store import Workspace

    if sys.platform == "win32":  # 處理影片很吃 CPU，讓這台電腦上的其他服務優先
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    try:
        labeling = args.labeling or samples_folder()
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    service = Service(Workspace(args.data), ModelSettings(pose=args.weights, device=args.device))
    capture = Capture(service)
    daily = Daily(service, labeling, args.labeler)
    try:
        server = Server(args.port, service, capture, daily)
    except OSError:
        print(f"埠 {args.port} 已被使用。系統可能已經開著，或用 --port 換一個埠。", file=sys.stderr)
        return 1
    service.start()
    daily.start()
    print(f"系統已啟動：http://localhost:{args.port}（按 Ctrl+C 結束）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("正在結束…", flush=True)
    finally:
        server.server_close()
        capture.close()
        daily.close()
        service.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

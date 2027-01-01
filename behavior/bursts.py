"""從長短片取出訓練圖片：先跳著找出有人的時段，再把那些時段逐張看，挑出姿勢不同的畫面。

30 分鐘的短片以 15 fps 計有 2 萬 7 千張，沒有 GPU 時全部分析要一個多小時，而且相鄰畫面幾乎一樣。
所以只在有人的時段用完整的速率取樣。
"""

from __future__ import annotations

import logging
import subprocess
import threading
from bisect import bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import groupby
from math import ceil
from pathlib import Path

import numpy as np

from sop_vision.config import Station
from sop_vision.draw import draw_prelabel
from sop_vision.label_batch import UNCONFIRMED, LabelBatch, LabelledPerson, image_name
from sop_vision.prelabel import WHOLE_FRAME, PoseChangeFilter, clip_id_of, encode_jpeg, to_labelled
from sop_vision.video import read_frames

log = logging.getLogger(__name__)

MAX_LOOKS = 150  # 找人時最多看幾張，平均分布在整段短片
WINDOW_SECONDS = 2.0  # 每個有人的時段逐張看多久
PER_WINDOW = 5  # 一個時段最多選幾張；太多會集中在同一個動作
MIN_CHANGE = 0.03  # 關節點平均移動不到身高的這個比例，視為同樣的姿勢
HARD_SHARE = 0.5  # 一半的名額優先給模型沒把握的畫面
BACKGROUNDS = (1 / 6, 3 / 6, 5 / 6)  # 每段留最多三張沒有人的畫面，讓模型學會不要誤認
ALL_FRAMES = 1000  # 檔案裡只剩要看的畫面，全部讀出來
PREVIEWS = 10  # 每段畫出幾張預標結果，給網頁看
PREVIEW_WIDTH = 1280


@dataclass(frozen=True)
class Models:
    finder: object  # 小模型：快，用來找人和挑畫面
    labeler: object  # 大模型：慢但較準，只標選出來的圖片


def extract_bursts(
    batch: LabelBatch, models: Models, clip: Path, length: float, station: str, person: str, goal: int, fps: float,
    sure_conf: float, step: Callable[[str], None],
) -> int:  # fmt: skip
    """從一段短片選出大約 goal 張圖片並標註，加入批次。整段都沒有人時回傳 0，不留下任何東西。

    step：每做一小步就呼叫，用來顯示進度；要中途停止時由它丟出例外。
    """
    import cv2

    clip_id, looks_file, windows_file = clip_id_of(clip), clip.with_name("looks.mkv"), clip.with_name("windows.mkv")
    chosen: dict[float, bytes] = {}
    written: list[Path] = []
    try:
        every = max(WINDOW_SECONDS, length / MAX_LOOKS)
        times = pick_keyframes(clip, looks_file, every)
        backgrounds = {int(len(times) * share) for share in BACKGROUNDS}
        busy, empty = [], {}
        for index, (now, (_, frame)) in enumerate(zip(times, _read(looks_file, ALL_FRAMES))):
            step(f"找有人的時段 {index + 1}/{len(times)}")
            if models.finder.process(frame, every):
                busy.append(now)
            elif index in backgrounds:
                empty[now] = encode_jpeg(frame)
        if not busy:
            return 0

        limit = max(PER_WINDOW, ceil(goal / len(busy)))
        changes, order = PoseChangeFilter(MIN_CHANGE), spread(busy)
        while order and len(chosen) < goal:
            need = ceil((goal - len(chosen)) / limit)
            starts, order = sorted(order[:need]), order[need:]
            cut_windows(clip, windows_file, starts)
            for frames in _by_window(windows_file, starts, fps):
                found = []
                for now, frame in frames:
                    step(f"挑選畫面 {len(chosen)}/{goal}")
                    people = models.finder.process(frame, 1 / fps)
                    if people and changes.accept(people):
                        labels = [to_labelled(p, frame.shape[1], frame.shape[0], sure_conf) for p in people]
                        found.append((now, encode_jpeg(frame), unsure(labels)))
                keep = thin([item[2] for item in found], limit, HARD_SHARE) if len(found) > limit else range(len(found))
                chosen |= {found[index][0]: found[index][1] for index in keep}
        if not chosen:
            return 0

        images = sorted((chosen | empty).items())
        shown = {round(position) for position in np.linspace(0, len(images) - 1, PREVIEWS)}
        batch.images_dir.mkdir(parents=True, exist_ok=True)
        (batch.folder / "preview").mkdir(exist_ok=True)
        entries = []
        for index, (now, data) in enumerate(images):
            step(f"標註 {index + 1}/{len(images)}")
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            height, width = frame.shape[:2]
            labels = [to_labelled(p, width, height, sure_conf) for p in models.labeler.process(frame, 1)]
            stem = image_name(station, person, clip_id, now)
            written.append(batch.images_dir / f"{stem}.jpg")
            written[-1].write_bytes(data)
            entries.append((stem, width, height, labels))
            if index in shown:
                scale = min(PREVIEW_WIDTH / width, 1)
                small = cv2.resize(draw_prelabel(frame, labels), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                written.append(batch.folder / "preview" / f"{stem}.jpg")
                written[-1].write_bytes(encode_jpeg(small))
    except BaseException:  # 中途停止時清掉這段的圖片，避免留下沒有紀錄的檔案
        for path in written:
            path.unlink(missing_ok=True)
        raise
    finally:
        looks_file.unlink(missing_ok=True)
        windows_file.unlink(missing_ok=True)
    for entry in entries:
        batch.add_image(*entry)
    batch.clips.append(
        {
            "id": clip_id, "file": clip.name, "station": station, "person": person, "images": len(entries),
            "labeler": Path(models.labeler.weights).stem,
        }
    )  # fmt: skip
    log.info("%s：%d 個時間點有人，選出 %d 張", clip.name, len(busy), len(entries))
    return len(entries)


def unsure(people: list[LabelledPerson]) -> int:
    """模型沒把握的關節點數量。修正這種畫面，對提高準確度的幫助最大。"""
    return sum(int((person.points[:, 2] == UNCONFIRMED).sum()) for person in people)


def thin(scores: list[int], limit: int, hard_share: float) -> set[int]:
    """選出要保留的畫面編號：先留最沒把握的幾張，其餘平均抽，影片前後段都保留。"""
    hardest = sorted(range(len(scores)), key=lambda index: -scores[index])[: round(limit * hard_share)]
    others = [index for index in range(len(scores)) if index not in hardest]
    evenly = np.linspace(0, len(others) - 1, limit - len(hardest)).round().astype(int)
    return {*hardest, *(others[position] for position in evenly)}


def spread(items: list) -> list:
    """重新排列，讓前面任意幾個都大致平均分布在整段時間。"""
    order, waiting = [], [(0, len(items))]
    while waiting:
        begin, end = waiting.pop(0)
        if begin < end:
            middle = (begin + end) // 2
            order.append(items[middle])
            waiting += [(begin, middle), (middle + 1, end)]
    return order


def _read(path: Path, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    return read_frames(Station("clip", "clip", str(path), WHOLE_FRAME, process_fps=fps), threading.Event())


def _by_window(path: Path, starts: list[float], fps: float) -> Iterator[Iterator[tuple[float, np.ndarray]]]:
    """依時段分組，一次只處理一組：4K 畫面一張 25 MB，不能全部留在記憶體。"""
    # OpenCV 把檔案的第一張畫面當成 0 秒，要加回第一個時段的開始時間。
    frames = ((starts[0] + now, frame) for now, frame in _read(path, fps))
    for _, group in groupby(frames, key=lambda item: bisect_right(starts, item[0] + 0.02)):
        yield group


def pick_keyframes(source: Path, target: Path, every: float) -> list[float]:
    """只留下大約每 every 秒一張的關鍵畫面，不重新壓縮。回傳每一張在短片裡的時間。

    關鍵畫面可以單獨解碼。4K 的長影片要跳著看時，不必把中間每一張都解開。
    """
    # 0.9：關鍵畫面的間隔會有小誤差
    _keep(source, target, f"if(key*gte(pts*tb,ld(0)),1+0*st(0,pts*tb+{every * 0.9:.3f}),0)")
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(target)]
    return [float(row) for row in subprocess.run(command, capture_output=True, text=True).stdout.replace(",", " ").split()]


def cut_windows(source: Path, target: Path, starts: list[float]) -> None:
    """只留下從每個開始時間起的一小段，時間不變、不重新壓縮。開始時間必須是關鍵畫面。"""
    _keep(source, target, "+".join(f"between(pts*tb,{start - 0.005:.3f},{start + WINDOW_SECONDS:.3f})" for start in starts))


def _keep(source: Path, target: Path, condition: str) -> None:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source), "-map", "0:v:0", "-c", "copy", "-bsf:v", f"noise=drop='not({condition})'", str(target)]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        log.warning("ffmpeg：%s", done.stderr[-1000:])

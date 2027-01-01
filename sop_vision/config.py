"""讀取並檢查 config 資料夾裡的設定。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

ENV_PATTERN = re.compile(r"\$\{(\w+)\}")
STATION_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
ROOT = Path(__file__).resolve().parent.parent
STORAGE_CONFIG = ROOT / "config" / "storage.yaml"
LIVE_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


class ConfigError(ValueError):
    """設定檔內容有誤。"""


@dataclass(frozen=True)
class ModelSettings:
    detect: str = "yolo26s.pt"
    pose: str = "yolo26s-pose.pt"
    tracker: str = "ultralytics-tracker.yaml"
    imgsz: int = 640
    device: str | int | None = None
    detect_conf: float = 0.25
    track_conf: float = 0.1
    keypoint_conf: float = 0.5


@dataclass(frozen=True)
class Station:
    id: str
    name: str
    source: str | int
    zone: tuple[tuple[float, float], ...]
    process_fps: float = 15.0
    confirm_seconds: float = 1.0
    hold_seconds: float = 2.0

    @property
    def is_live(self) -> bool:
        return isinstance(self.source, int) or self.source.lower().startswith(LIVE_PREFIXES)


def samples_folder(path: Path = STORAGE_CONFIG) -> Path:
    """骨架樣本存放的資料夾；沒有設定時放在專案的 labeling。"""
    try:
        data = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}
    except yaml.YAMLError:
        data = None
    folder = data.get("samples", "labeling") if isinstance(data, dict) else None
    if not isinstance(folder, str) or not folder.strip():
        raise ConfigError(f"{path.name} 的 samples 要填資料夾路徑")
    return ROOT / folder  # folder 是完整路徑時，ROOT 不會有作用


def load_config(path: str | Path, only: list[str] | None = None) -> tuple[ModelSettings, list[Station]]:
    """讀取設定。only 有值時只載入指定工位，其他工位的環境變數可以不設。"""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    try:
        settings = ModelSettings(**(data.get("model") or {}))
    except TypeError as error:
        raise ConfigError(f"model 區段有不認得的欄位：{error}") from None

    entries = data.get("stations") or []
    ids = [str(entry.get("id", "")) for entry in entries]
    if len(set(ids)) != len(ids):
        raise ConfigError("stations 的 id 重複")
    if only:
        missing = sorted(set(only) - set(ids))
        if missing:
            raise ConfigError(f"找不到工位：{', '.join(missing)}")
        entries = [entry for entry in entries if str(entry["id"]) in only]
    if not entries:
        raise ConfigError("沒有設定任何工位")
    return settings, [_parse_station(entry) for entry in entries]


def _parse_station(entry: dict) -> Station:
    station_id = str(entry.get("id", ""))
    if not STATION_ID_PATTERN.fullmatch(station_id):
        raise ConfigError(f"工位 id「{station_id}」只能用英數、底線、連字號")

    zone = tuple((float(x), float(y)) for x, y in entry.get("zone") or [])
    if len(zone) < 3 or any(not 0 <= value <= 1 for point in zone for value in point):
        raise ConfigError(f"{station_id} 的 zone 至少要三個頂點，而且座標要在 0～1 之間")

    numbers = {key: float(entry[key]) for key in ("process_fps", "confirm_seconds", "hold_seconds") if key in entry}
    if numbers.get("process_fps", 1) <= 0 or min(numbers.values(), default=0) < 0:
        raise ConfigError(f"{station_id} 的 process_fps 要大於 0，秒數不能是負的")

    return Station(
        id=station_id,
        name=str(entry.get("name", station_id)),
        source=_resolve_source(station_id, entry.get("source")),
        zone=zone,
        **numbers,
    )


def _resolve_source(station_id: str, raw: object) -> str | int:
    if raw is None or raw == "":
        raise ConfigError(f"{station_id} 沒有設定 source")

    def expand(match: re.Match) -> str:
        value = os.environ.get(match[1])
        if not value:
            raise ConfigError(f"{station_id} 需要環境變數 {match[1]}，目前沒有設定")
        return value

    source = ENV_PATTERN.sub(expand, str(raw))
    return int(source) if source.isdigit() else source

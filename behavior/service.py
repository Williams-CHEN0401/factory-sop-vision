"""背景工作（處理影片、訓練）和畫面需要的資料。一次只做一件背景工作，避免佔滿電腦。"""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from sop_vision.config import ConfigError, ModelSettings
from sop_vision.video import VideoError

from .features import FeatureExtractor, Features, Stopped, signature_of
from .segmenter import ARCHITECTURES, BehaviorModel, Example, train
from .sop import Segment, check
from .store import (
    ERROR, PROCESSING, QUEUED, READY, NotFound, Project, StoreError, Video, Workspace, known_steps, new_id, read_json,
    write_json,
)  # fmt: skip

log = logging.getLogger(__name__)

BROWSER_CODECS = {"avc1", "h264", "vp09", "vp90", "av01"}
BROWSER_SUFFIXES = {".mp4", ".m4v", ".mov", ".webm"}
MIN_TRAINING_VIDEOS = 2


class Service:
    def __init__(self, workspace: Workspace, settings: ModelSettings) -> None:
        self.workspace, self.settings = workspace, settings
        self.signature = signature_of(settings.pose)
        self._extractor: FeatureExtractor | None = None
        self._models: dict[str, BehaviorModel] = {}
        self._model_lock = threading.Lock()
        self._jobs: queue.Queue[tuple[str, str, Callable[[dict], None]]] = queue.Queue()
        self._training: dict[str, dict] = {}  # 作業 → 狀態
        self._active: dict = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, name="jobs", daemon=True)

    def start(self) -> None:
        for project in self.workspace.projects():
            for video in project.videos():
                info = video.info
                if info["status"] in (QUEUED, PROCESSING) or (
                    info["status"] == READY and info.get("signature") != self.signature
                ):
                    self.queue_video(project, video)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._jobs.put(("", "", lambda job: None))
        self._thread.join(timeout=30)

    # ---- 背景工作 ----

    def submit(self, run: Callable[[dict], None]) -> None:
        """和影片處理、訓練排在同一個隊伍，不會同時搶用電腦。"""
        self._jobs.put(("", "", run))

    def queue_video(self, project: Project, video: Video) -> None:
        try:
            duration, playable = probe(video.source)
        except StoreError as error:
            video.update(status=ERROR, error=str(error))
            return
        # 能直接播放的影片，排隊時就可以先標記；其他格式要等轉檔。
        media = video.source.name if playable else video.info["media"]
        video.update(status=QUEUED, error="", duration=round(duration, 2), media=media)
        self._jobs.put((project.id, video.id, lambda job: self._process_video(video, job)))

    def queue_training(self, project: Project) -> None:
        state = self._training.get(project.id)
        if state and state["status"] in ("queued", "running"):
            raise StoreError("已經在訓練了")
        problem = self.readiness(project)["blocking"]
        if problem:
            raise StoreError(problem)
        self._training[project.id] = {"status": "queued", "progress": 0.0, "error": ""}
        self._jobs.put((project.id, "", lambda job: self._train(project, job)))

    def _work(self) -> None:
        while not self._stop.is_set():
            project_id, video_id, run = self._jobs.get()
            self._active = {"project": project_id, "video": video_id, "progress": 0.0}
            try:
                run(self._active)
            except Stopped:
                pass
            except Exception:
                log.exception("背景工作失敗")
            self._active = {}

    def _process_video(self, video: Video, job: dict) -> None:
        try:
            video.update(status=PROCESSING)
        except NotFound:
            return  # 排隊時被刪掉了
        try:
            duration = video.info["duration"]
            if not video.info["media"]:
                video.update(media=make_preview(video.source, video.folder / "preview.mp4"))
            if self._extractor is None:
                self._extractor = FeatureExtractor(self.settings)
            features = self._extractor.extract(video.source, duration, lambda value: job.update(progress=value), self._stop)
            features.save(video.features_path)
            video.result_path.unlink(missing_ok=True)
            video.update(
                status=READY,
                signature=features.signature,
                duration=round(max(duration, float(features.times[-1])), 2),
                person_ratio=round(features.person_ratio, 3),
            )
        except Stopped:
            raise
        except (VideoError, ConfigError, StoreError) as error:
            video.update(status=ERROR, error=str(error).removeprefix("video："))
        except Exception as error:
            log.exception("處理影片失敗")
            video.update(status=ERROR, error=f"處理失敗：{error}")

    def _train(self, project: Project, job: dict) -> None:
        state = self._training[project.id]
        state["status"] = "running"

        def progress(value: float) -> None:
            if self._stop.is_set():
                raise Stopped
            job["progress"] = state["progress"] = value

        try:
            videos = self._training_videos(project)
            examples = [
                Example(Features.load(video.features_path), video.segments, video.info["person"] or video.id)
                for video in videos
            ]
            used = {segment.step for example in examples for segment in example.segments}
            step_ids = [step.id for step in project.steps if step.id in used]
            started = time.monotonic()
            model, report = train(examples, step_ids, new_id(), progress)
            model.save(project.model_path)
            with self._model_lock:
                self._models[project.id] = model
            report |= {
                "trained_at": time.time(),
                "seconds": round(time.monotonic() - started),
                "trained_on": [video.id for video in videos],
                "classes": step_ids,
                "by_person": any(video.info["person"] for video in videos),
            }
            project.update(report=report)
            state.update(status="done", progress=1.0)
        except Stopped:
            raise
        except Exception as error:
            log.exception("訓練失敗")
            state.update(status="error", error=f"訓練失敗：{error}")

    # ---- 分析 ----

    def model(self, project: Project) -> BehaviorModel | None:
        with self._model_lock:
            if project.id not in self._models and project.model_path.is_file():
                self._models[project.id] = BehaviorModel.load(project.model_path)
            model = self._models.get(project.id)
        return model if model and model.signature == self.signature else None

    def predict(self, project: Project, video: Video) -> list[dict]:
        """模型判斷的片段。同一個模型的結果會存起來。"""
        if video.info["status"] != READY:
            raise StoreError("影片還沒處理完")
        model = self.model(project)
        if model is None:
            raise StoreError("還沒有可用的模型，請先訓練")
        saved = read_json(video.result_path)
        if saved is None or saved["model_id"] != model.id:
            segments = model.predict(Features.load(video.features_path))
            duration = video.info["duration"]
            segments = [asdict(replace(segment, end=min(segment.end, duration))) for segment in segments]
            saved = {"model_id": model.id, "segments": segments}
            write_json(video.result_path, saved)
        return saved["segments"]

    def result(self, project: Project, video: Video) -> dict:
        segments = self.predict(project, video)
        verdict, findings = check(project.steps, [Segment(**segment) for segment in segments])
        report = project.data["report"]
        untrained = [step.name for step in project.steps if step.id not in report["classes"]]
        return {
            "verdict": verdict,
            "findings": [asdict(finding) for finding in findings],
            "segments": segments,
            "untrained": untrained,
            "used_for_training": video.id in report["trained_on"],
        }

    def suggest(self, project: Project, video: Video) -> list[dict]:
        """用目前的模型先標一遍，人只要修正。"""
        segments = [Segment(**segment) for segment in self.predict(project, video)]
        ids = {step.id for step in project.steps}
        return [asdict(segment) for segment in known_steps(segments) if segment.step in ids]

    # ---- 畫面資料 ----

    def _training_videos(self, project: Project) -> list[Video]:
        return [video for video in project.videos() if video.info["status"] == READY and video.labels["done"]]

    def readiness(self, project: Project) -> dict:
        videos = self._training_videos(project)
        counts: Counter[str] = Counter()
        for video in videos:
            counts.update({segment.step for segment in video.segments})
        blocking = ""
        if not project.steps:
            blocking = "還沒有建立標準流程"
        elif len(videos) < MIN_TRAINING_VIDEOS:
            blocking = f"至少要有 {MIN_TRAINING_VIDEOS} 段標記完成的影片，目前 {len(videos)} 段"
            waiting = sum(video.labels["done"] and video.info["status"] in (QUEUED, PROCESSING) for video in project.videos())
            if waiting:
                blocking += f"，另有 {waiting} 段還在處理"
        report = project.data["report"]
        return {
            "videos": len(videos),
            "counts": {step.id: counts[step.id] for step in project.steps},
            "blocking": blocking,
            "new_videos": len({video.id for video in videos} - set(report["trained_on"])) if report else 0,
        }

    def state(self, project: Project) -> dict:
        data = project.data
        active = self._active if self._active.get("project") == project.id else {}
        has_model = self.model(project) is not None
        videos = []
        for video in project.videos():
            info, labels = video.info, video.labels
            row = {key: info.get(key) for key in ("title", "person", "status", "error", "duration", "person_ratio", "note")}
            row |= {"id": video.id, "playable": bool(info["media"]), "labels": len(labels["segments"]), "done": labels["done"]}
            if active.get("video") == video.id:
                row["progress"] = active["progress"]
            videos.append(row)
        return {
            "id": project.id,
            "name": data["name"],
            "steps": data["steps"],
            "videos": videos,
            "readiness": self.readiness(project),
            "training": self._training.get(project.id),
            "report": data["report"] if has_model else None,
            "architectures": ARCHITECTURES,
        }


def probe(path: Path) -> tuple[float, bool]:
    """回傳影片長度，以及瀏覽器能不能直接播放。"""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise StoreError("無法開啟影片檔，可能已損壞或格式不支援")
        fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        code = int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little", signed=False).decode("latin-1").lower()
    finally:
        capture.release()
    duration = frames / fps if fps > 0 and frames > 0 else 0.0
    return duration, code in BROWSER_CODECS and path.suffix.lower() in BROWSER_SUFFIXES


def make_preview(source: Path, target: Path) -> str:
    """瀏覽器不能播放的格式（例如 H.265、AVI），另外轉一份只供觀看。分析仍使用原始檔。"""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise StoreError("瀏覽器不能播放這種格式。請先安裝 ffmpeg，或把影片轉成 H.264 的 mp4 再匯入")
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source), "-an", "-vf", "scale=-2:'trunc(min(720,ih)/2)*2'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
    ]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        log.error("ffmpeg：%s", done.stderr[-2000:])
        raise StoreError("影片轉檔失敗，檔案可能已損壞")
    return target.name

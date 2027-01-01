"""時序模型：看一段時間的特徵，判斷每個時間點在做哪個步驟。

訓練時會把步驟片段的先後打亂。範例影片幾乎都照標準順序做，不打亂的話模型會把順序背起來，
之後遇到順序做錯的影片，反而會回報成「正確的順序」。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from .features import FPS, Features
from .sop import OTHER, UNKNOWN, Segment

ARCHITECTURES = {"tcn": "TCN", "lstm": "LSTM"}
HIDDEN = 64
TRAIN_STEPS = 300
MAX_FRAMES = 1024  # 每次訓練取的長度，約 3 分 25 秒
MAX_FOLDS = 5
SWITCH_COST = 6.0  # 換步驟的代價，越大越不會在步驟之間來回跳動
MIN_CONFIDENCE = 0.5
FOUND_IOU = 0.5  # 預測和標記重疊過半才算找到
MAX_DEVIATION = 3.0  # 標準化後的上下限。只看過一兩個人時，有些特徵幾乎不變，換人後會偏離幾十倍


class SequenceModel(nn.Module):
    def __init__(self, architecture: str, blocks: list[int], classes: int) -> None:
        super().__init__()
        self.blocks = blocks
        # 骨架只有幾十個數值、影像特徵有幾百個，各自壓縮後再合併，避免影像特徵蓋過骨架。
        self.inputs = nn.ModuleList(nn.Linear(size, HIDDEN // 2) for size in blocks)
        self.drop = nn.Dropout(0.3)
        width = HIDDEN // 2 * len(blocks)
        if architecture == "lstm":
            self.body = nn.LSTM(width, HIDDEN, batch_first=True, bidirectional=True)
            self.output = nn.Linear(HIDDEN * 2, classes)
        else:
            self.enter = nn.Linear(width, HIDDEN)
            self.body = nn.ModuleList(
                nn.Conv1d(HIDDEN, HIDDEN, 3, padding=2**level, dilation=2**level) for level in range(5)
            )
            self.output = nn.Linear(HIDDEN, classes)
        self.architecture = architecture

    def forward(self, values: torch.Tensor) -> torch.Tensor:  # (T, D) → (T, C)
        parts = [functional.relu(layer(part)) for layer, part in zip(self.inputs, values.split(self.blocks, dim=1))]
        mixed = self.drop(torch.cat(parts, dim=1))
        if self.architecture == "lstm":
            return self.output(self.drop(self.body(mixed[None])[0][0]))
        hidden = self.enter(mixed).T[None]
        for layer in self.body:
            hidden = hidden + self.drop(functional.relu(layer(hidden)))
        return self.output(hidden[0].T)


def prepare(features: Features) -> np.ndarray:
    """扣掉這段影片自己的中位數，留下「和平常有什麼不同」，減少換人、換衣服和光線的影響。"""
    parts = []
    for part in (features.pose, features.scene, features.hands):
        part = part.astype(np.float32)
        seen = part.any(axis=1)  # 全為 0 代表當時看不到人或手
        if seen.any():
            part[seen] -= np.median(part[seen], axis=0)
        parts.append(part)
    return np.concatenate(parts, axis=1)


def standardize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((values - mean) / std, -MAX_DEVIATION, MAX_DEVIATION)


@dataclass
class Example:
    """一段已標記的影片。"""

    features: Features
    segments: list[Segment]
    group: str  # 同一組不會同時出現在訓練和驗證；有填作業員時是作業員，沒有就是影片


@dataclass
class BehaviorModel:
    id: str
    architecture: str
    classes: list[str]  # 第一個固定是 OTHER
    signature: str
    mean: np.ndarray
    std: np.ndarray
    network: SequenceModel

    def predict(self, features: Features) -> list[Segment]:
        if features.signature != self.signature:
            raise ValueError("影片特徵和模型使用的骨架模型不同")
        if not len(features.times):
            return []
        self.network.eval()
        with torch.inference_mode():
            scores = self.network(torch.from_numpy(standardize(prepare(features), self.mean, self.std)))
            log_probabilities = torch.log_softmax(scores, dim=1).numpy()
        return decode(log_probabilities, features.times, self.classes)

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        content = {
            "id": self.id,
            "architecture": self.architecture,
            "classes": self.classes,
            "signature": self.signature,
            "mean": torch.from_numpy(self.mean),
            "std": torch.from_numpy(self.std),
            "blocks": self.network.blocks,
            "state": self.network.state_dict(),
        }
        torch.save(content, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> BehaviorModel:
        data = torch.load(path, map_location="cpu", weights_only=True)
        network = SequenceModel(data["architecture"], data.pop("blocks"), len(data["classes"]))
        network.load_state_dict(data.pop("state"))
        return cls(**{**data, "mean": data["mean"].numpy(), "std": data["std"].numpy()}, network=network)


def decode(log_probabilities: np.ndarray, times: np.ndarray, classes: list[str]) -> list[Segment]:
    """把逐點的機率整理成一段一段的步驟。只懲罰頻繁切換，不假設標準順序。"""
    count = len(log_probabilities)
    came_from = np.zeros_like(log_probabilities, dtype=np.int64)
    score = log_probabilities[0].copy()
    stay = np.arange(len(classes))
    for index in range(1, count):
        best = int(score.argmax())
        switch = score[best] - SWITCH_COST
        came_from[index] = np.where(score >= switch, stay, best)
        score = np.maximum(score, switch) + log_probabilities[index]
    path = np.empty(count, np.int64)
    path[-1] = score.argmax()
    for index in range(count - 1, 0, -1):
        path[index - 1] = came_from[index, path[index]]

    segments: list[Segment] = []
    for first, last in runs(path):
        start = float(times[first]) if first else 0.0
        end = float(times[last]) if last < count else float(times[-1]) + 1 / FPS
        confidence = float(np.exp(log_probabilities[first:last, path[first]]).mean())
        step = classes[path[first]] if confidence >= MIN_CONFIDENCE else UNKNOWN
        if segments and segments[-1].step == step:  # 相鄰兩段都沒把握時合併
            before = segments.pop()
            weight = before.seconds / max(end - before.start, 1e-6)
            confidence = before.confidence * weight + confidence * (1 - weight)
            start = before.start
        segments.append(Segment(round(start, 2), round(end, 2), step, round(confidence, 3)))
    return segments


def runs(values: np.ndarray) -> list[tuple[int, int]]:
    """連續相同值的範圍（不含結尾）。"""
    if not len(values):
        return []
    cuts = [0, *(np.flatnonzero(np.diff(values)) + 1).tolist(), len(values)]
    return list(zip(cuts[:-1], cuts[1:]))


def frame_labels(example: Example, classes: list[str]) -> np.ndarray:
    labels = np.zeros(len(example.features.times), np.int64)
    for segment in example.segments:
        inside = (example.features.times >= segment.start) & (example.features.times < segment.end)
        labels[inside] = classes.index(segment.step)
    return labels


def fit(
    architecture: str,
    examples: list[Example],
    classes: list[str],
    tick: Callable[[], None] = lambda: None,
    steps: int = TRAIN_STEPS,
    model_id: str = "",
) -> BehaviorModel:
    torch.manual_seed(0)
    random = np.random.default_rng(0)
    inputs = [prepare(example.features) for example in examples]
    targets = [frame_labels(example, classes) for example in examples]
    stacked = np.concatenate(inputs)
    mean, std = stacked.mean(axis=0), np.maximum(stacked.std(axis=0), 1e-3)
    inputs = [standardize(values, mean, std) for values in inputs]

    # 時間短的步驟給較高權重，否則模型只會學到時間長的步驟。
    counts = np.bincount(np.concatenate(targets), minlength=len(classes)).astype(np.float32)
    weights = np.where(counts > 0, 1 / np.sqrt(np.maximum(counts, 1)), 0)
    loss_of = nn.CrossEntropyLoss(torch.tensor(weights / weights.max(), dtype=torch.float32), label_smoothing=0.05)

    blocks = examples[0].features.blocks
    network = SequenceModel(architecture, blocks, len(classes))
    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    network.train()
    for _ in range(steps):
        pick = int(random.integers(len(inputs)))
        values, labels = augment(inputs[pick], targets[pick], blocks, random)
        scores = network(torch.from_numpy(values))
        change = functional.log_softmax(scores, dim=1).diff(dim=0)
        loss = loss_of(scores, torch.from_numpy(labels)) + 0.15 * change.square().clamp(max=16).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        tick()
    return BehaviorModel(model_id, architecture, classes, examples[0].features.signature, mean, std, network)


def augment(values: np.ndarray, labels: np.ndarray, blocks: list[int], random) -> tuple[np.ndarray, np.ndarray]:
    order = np.arange(len(labels))
    if random.random() < 0.7:
        pieces = [order[first:last] for first, last in runs(labels)]
        kept = [piece for piece in pieces if random.random() > 0.1] or pieces
        order = np.concatenate([kept[index] for index in random.permutation(len(kept))])
    speed = random.uniform(0.8, 1.25)  # 每個人做的快慢不同
    order = order[np.minimum(np.arange(0, len(order), speed).astype(int), len(order) - 1)]
    if len(order) > MAX_FRAMES:
        first = int(random.integers(len(order) - MAX_FRAMES))
        order = order[first : first + MAX_FRAMES]
    result = values[order] + random.normal(0, 0.1, (len(order), values.shape[1])).astype(np.float32)
    result += random.normal(0, 0.5, values.shape[1]).astype(np.float32)  # 模擬換人、鏡頭稍微移動
    np.clip(result, -MAX_DEVIATION, MAX_DEVIATION, out=result)
    if random.random() < 0.3:  # 偶爾拿掉一種資訊，避免只依賴背景或只依賴骨架
        block = int(random.integers(len(blocks)))
        start = sum(blocks[:block])
        result[:, start : start + blocks[block]] = 0
    return result.astype(np.float32), labels[order]


def split_groups(examples: list[Example]) -> list[set[str]]:
    """分成幾份輪流當驗證資料。同一位作業員（或同一段影片）只會在其中一份。"""
    sizes = Counter(example.group for example in examples)
    folds: list[set[str]] = [set() for _ in range(min(MAX_FOLDS, len(sizes)))]
    for number, (group, _) in enumerate(sizes.most_common()):
        folds[number % len(folds)].add(group)
    return folds if len(folds) > 1 else []


def evaluate(pairs: list[tuple[list[Segment], list[Segment]]], step_ids: list[str]) -> dict:
    """比對人工標記和模型結果。pairs 是（標記、預測）。"""
    rows = {step: {"step": step, "total": 0, "found": 0, "extra": 0, "confused": Counter()} for step in step_ids}
    for truth, predicted in pairs:
        unused = [segment for segment in predicted if segment.step in rows]
        for segment in truth:
            row = rows[segment.step]
            row["total"] += 1
            match = max(
                (item for item in unused if item.step == segment.step), key=lambda item: _iou(item, segment), default=None
            )
            if match and _iou(match, segment) >= FOUND_IOU:
                row["found"] += 1
                unused.remove(match)
            else:
                closest = max(predicted, key=lambda item: _overlap(item, segment), default=None)
                if closest and closest.step != segment.step and _overlap(closest, segment) > 0:
                    row["confused"][closest.step] += 1
        for segment in unused:
            rows[segment.step]["extra"] += 1
    total, found, extra = (sum(row[key] for row in rows.values()) for key in ("total", "found", "extra"))
    for row in rows.values():
        row["confused"] = [step for step, _ in row["confused"].most_common(2)]
    score = 2 * found / (total + found + extra) if total else 0.0
    return {"score": round(score, 4), "total": total, "found": found, "extra": extra, "steps": list(rows.values())}


def _overlap(a: Segment, b: Segment) -> float:
    return max(min(a.end, b.end) - max(a.start, b.start), 0.0)


def _iou(a: Segment, b: Segment) -> float:
    shared = _overlap(a, b)
    return shared / max(a.seconds + b.seconds - shared, 1e-6)


def train(
    examples: list[Example], step_ids: list[str], model_id: str, progress: Callable[[float], None], steps: int = TRAIN_STEPS
) -> tuple[BehaviorModel, dict]:
    """比較兩種模型並選出較好的，再用全部影片訓練一次。

    成績來自「輪流留一份不訓練」的測試，不是在訓練過的影片上自己考自己。
    """
    classes = [OTHER, *step_ids]
    folds = split_groups(examples)
    rounds = len(folds) * len(ARCHITECTURES) + 1
    done = 0

    def tick() -> None:
        nonlocal done
        done += 1
        progress(done / (rounds * steps))

    results = {}
    for architecture in ARCHITECTURES if folds else ():
        pairs = []
        for held_out in folds:
            seen = [example for example in examples if example.group not in held_out]
            model = fit(architecture, seen, classes, tick, steps)
            pairs += [(item.segments, model.predict(item.features)) for item in examples if item.group in held_out]
        results[architecture] = evaluate(pairs, step_ids)
    best = max(results, key=lambda name: results[name]["score"], default="tcn")
    model = fit(best, examples, classes, tick, steps, model_id)
    report = {
        "model_id": model_id,
        "architecture": best,
        "videos": len(examples),
        "groups": len({example.group for example in examples}),
        "scores": {name: result["score"] for name, result in results.items()},
        "evaluation": results.get(best),  # 只有一份資料時無法評估，為 None
    }
    return model, report

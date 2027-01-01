"""標準流程的定義，以及把「影片裡實際做了什麼」和標準流程比對。

這裡只用規則判斷，不靠模型：模型回報每段時間在做哪個步驟，對錯由這裡決定。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass

STEP, ABNORMAL = "step", "abnormal"
OTHER = ""  # 不屬於任何步驟：等待、走動、步驟之間的空檔
UNKNOWN = "?"  # 模型沒把握，需要人看

STEP_ID_PATTERN = re.compile(r"[a-z0-9]{1,16}")
MAX_STEPS = 60
UNKNOWN_SECONDS = 2.0  # 比這更短的無法判定片段不列出，多半是步驟交接的瞬間

PASS, REVIEW, FAIL = "pass", "review", "fail"


class SopError(ValueError):
    """標準流程內容有誤。"""


@dataclass(frozen=True)
class Step:
    id: str  # 建立後不變；影片標記和模型都用它對應，所以可以隨時改名
    name: str
    kind: str = STEP
    min_seconds: float | None = None
    max_seconds: float | None = None
    swap_group: str = ""  # 相鄰而且代號相同的步驟，先後可以對調
    optional: bool = False


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    step: str  # Step.id、OTHER 或 UNKNOWN
    confidence: float = 1.0

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Finding:
    kind: str  # missing、order、abnormal、too_short、too_long、repeated、unknown
    level: str  # FAIL 或 REVIEW
    text: str
    step: str = OTHER
    start: float | None = None  # 對應的影片時間；漏步驟沒有時間
    end: float | None = None


def parse_steps(entries: object) -> list[Step]:
    if not isinstance(entries, list) or len(entries) > MAX_STEPS:
        raise SopError(f"步驟最多 {MAX_STEPS} 個")
    steps = [_parse_step(number, entry) for number, entry in enumerate(entries, start=1)]
    for field, label in (("id", "代號"), ("name", "名稱")):
        values = [getattr(step, field) for step in steps]
        repeated = next((value for value in values if values.count(value) > 1), None)
        if repeated:
            raise SopError(f"步驟{label}重複：{repeated}")
    return steps


def _parse_step(number: int, entry: object) -> Step:
    if not isinstance(entry, dict):
        raise SopError(f"第 {number} 個步驟格式不對")
    name = str(entry.get("name") or "").strip()
    if not name or len(name) > 60:
        raise SopError(f"第 {number} 個步驟的名稱要填，而且不超過 60 個字")
    step_id = str(entry.get("id") or "")
    if not STEP_ID_PATTERN.fullmatch(step_id):
        raise SopError(f"「{name}」的代號不對")
    kind = entry.get("kind") or STEP
    if kind not in (STEP, ABNORMAL):
        raise SopError(f"「{name}」的種類不對")
    low, high = (_seconds(name, entry.get(key)) for key in ("min_seconds", "max_seconds"))
    if low is not None and high is not None and low > high:
        raise SopError(f"「{name}」的最短秒數大於最長秒數")
    if kind == ABNORMAL:
        return Step(step_id, name, ABNORMAL)
    return Step(step_id, name, STEP, low, high, str(entry.get("swap_group") or "").strip()[:10], bool(entry.get("optional")))


def _seconds(name: str, value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise SopError(f"「{name}」的秒數要填數字") from None
    if not 0 <= seconds <= 86400:
        raise SopError(f"「{name}」的秒數要在 0～86400 之間")
    return seconds


def steps_to_json(steps: Iterable[Step]) -> list[dict]:
    return [asdict(step) for step in steps]


def check(steps: list[Step], segments: list[Segment]) -> tuple[str, list[Finding]]:
    """一段影片視為一次完整作業。回傳整體結論和所有發現，依時間排序。"""
    findings = [
        *_missing(steps, segments),
        *_order(steps, segments),
        *_durations(steps, segments),
        *_others(steps, segments),
    ]
    findings.sort(key=lambda item: (item.start is None, item.start or 0))
    levels = {item.level for item in findings}
    return (FAIL if FAIL in levels else REVIEW if REVIEW in levels else PASS), findings


def _missing(steps: list[Step], segments: list[Segment]) -> list[Finding]:
    seen = {segment.step for segment in segments}
    # 有看不清楚的片段時，不能斷定沒做，只請人確認。
    unclear = any(segment.step == UNKNOWN and segment.seconds >= UNKNOWN_SECONDS for segment in segments)
    level, note = (REVIEW, "，可能在無法判定的片段裡") if unclear else (FAIL, "")
    return [
        Finding("missing", level, f"沒有看到「{step.name}」{note}", step.id)
        for step in steps
        if step.kind == STEP and not step.optional and step.id not in seen
    ]


def _ranks(steps: list[Step]) -> dict[str, int]:
    """每個步驟該排第幾。可以對調的步驟名次相同。"""
    ranks: dict[str, int] = {}
    previous: Step | None = None
    for step in (step for step in steps if step.kind == STEP):
        same = previous is not None and step.swap_group and step.swap_group == previous.swap_group
        ranks[step.id] = ranks[previous.id] if same else len(set(ranks.values()))
        previous = step
    return ranks


def _order(steps: list[Step], segments: list[Segment]) -> list[Finding]:
    ranks, names = _ranks(steps), {step.id: step.name for step in steps}
    first: list[Segment] = []  # 每個步驟第一次出現，依時間
    findings = []
    previous = None
    for segment in segments:
        if segment.step not in ranks:
            continue
        if segment.step not in {item.step for item in first}:
            first.append(segment)
        elif segment.step != previous:
            text = f"「{names[segment.step]}」做完後又再做一次"
            findings.append(Finding("repeated", REVIEW, text, segment.step, segment.start, segment.end))
        previous = segment.step

    # 保留最長的正確順序，只指出真正放錯位置的步驟，而不是後面全部都算錯。
    kept = _longest_ordered([ranks[item.step] for item in first])
    for index, item in enumerate(first):
        if index in kept:
            continue
        late = [other for other in first[:index] if ranks[other.step] > ranks[item.step]]
        early = [other for other in first[index + 1 :] if ranks[other.step] < ranks[item.step]]
        if late:
            text = f"「{names[item.step]}」做得太晚，應該在「{names[late[0].step]}」之前"
        else:
            text = f"「{names[item.step]}」做得太早，應該在「{names[early[-1].step]}」之後"
        findings.append(Finding("order", FAIL, text, item.step, item.start, item.end))
    return findings


def _longest_ordered(ranks: list[int]) -> set[int]:
    """最長不遞減子序列的位置。"""
    best: list[list[int]] = []
    for index, rank in enumerate(ranks):
        earlier = [chain for chain in best if ranks[chain[-1]] <= rank]
        best.append([*max(earlier, key=len, default=[]), index])
    return set(max(best, key=len, default=[]))


def _durations(steps: list[Step], segments: list[Segment]) -> list[Finding]:
    findings = []
    for step in steps:
        own = [segment for segment in segments if segment.step == step.id]
        if step.kind != STEP or not own:
            continue
        total = sum(segment.seconds for segment in own)
        place = (step.id, own[0].start, own[-1].end)
        if step.min_seconds is not None and total < step.min_seconds:
            text = f"「{step.name}」只做了 {total:.1f} 秒，標準至少 {step.min_seconds:g} 秒"
            findings.append(Finding("too_short", REVIEW, text, *place))
        if step.max_seconds is not None and total > step.max_seconds:
            text = f"「{step.name}」做了 {total:.1f} 秒，標準最多 {step.max_seconds:g} 秒"
            findings.append(Finding("too_long", REVIEW, text, *place))
    return findings


def _others(steps: list[Step], segments: list[Segment]) -> list[Finding]:
    abnormal = {step.id: step.name for step in steps if step.kind == ABNORMAL}
    findings = []
    for segment in segments:
        place = (segment.start, segment.end)
        if segment.step in abnormal:
            text = f"出現異常動作「{abnormal[segment.step]}」，{segment.seconds:.1f} 秒"
            findings.append(Finding("abnormal", FAIL, text, segment.step, *place))
        elif segment.step == UNKNOWN and segment.seconds >= UNKNOWN_SECONDS:
            text = f"有 {segment.seconds:.1f} 秒看不出在做哪個步驟，請人工確認"
            findings.append(Finding("unknown", REVIEW, text, UNKNOWN, *place))
    return findings

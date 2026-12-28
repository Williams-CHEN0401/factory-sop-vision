"""判斷誰是這個工位的作業員。

追蹤編號會因為遮擋而改變，也會有人路過，所以不能直接拿某個編號當作業員。
這裡只看「腳站在工位區域內」和時間，不使用外觀或人臉。
"""

from __future__ import annotations

from .person import Person

LOCKED = "locked"  # 已鎖定作業員
HOLDING = "holding"  # 作業員短暫看不到，或剛離開區域，暫時保留
CONFIRMING = "confirming"  # 有人在區域內，但還沒站滿確認時間
AMBIGUOUS = "ambiguous"  # 區域內不只一個人，分不出誰是作業員
EMPTY = "empty"  # 區域內沒有人


def point_in_polygon(x: float, y: float, polygon: tuple[tuple[float, float], ...]) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


class OperatorLock:
    """鎖定一位作業員，直到他離開超過 hold_seconds。"""

    HANDOVER_DISTANCE = 0.25  # 編號改變時，新舊位置的距離上限（身高的倍數）

    def __init__(self, confirm_seconds: float, hold_seconds: float) -> None:
        self.confirm_seconds = confirm_seconds
        self.hold_seconds = hold_seconds
        self.operator_id: int | None = None
        self._last_time = 0.0
        self._last_foot = (0.0, 0.0)
        self._entered: dict[int, float] = {}  # 追蹤編號 -> 進入區域的時間

    def update(self, time: float, persons: list[Person]) -> str:
        """更新一張畫面，回傳狀態；作業員編號在 operator_id。"""
        inside = {p.track_id: p for p in persons if p.in_zone and p.track_id is not None}
        self._entered = {track_id: self._entered.get(track_id, time) for track_id in inside}

        if self.operator_id is not None:
            if self.operator_id not in inside:
                heir = self._find_heir(inside, persons)
                if heir is None:
                    if time - self._last_time <= self.hold_seconds:
                        return HOLDING
                    self.operator_id = None
                else:
                    self.operator_id = heir
            if self.operator_id is not None:
                return self._lock(time, inside[self.operator_id])

        ready = [track_id for track_id, since in self._entered.items() if time - since >= self.confirm_seconds]
        if len(ready) > 1:
            return AMBIGUOUS
        # 區域內還有別人時先不鎖定：路人很快會離開；不離開就會變成 AMBIGUOUS。
        if ready and len(inside) == 1:
            self.operator_id = ready[0]
            return self._lock(time, inside[ready[0]])
        return CONFIRMING if inside else EMPTY

    def _lock(self, time: float, person: Person) -> str:
        self._last_time, self._last_foot = time, person.foot
        return LOCKED

    def _find_heir(self, inside: dict[int, Person], persons: list[Person]) -> int | None:
        """同一個人換了編號時接續鎖定：舊編號消失後，才在原位置附近出現的唯一新編號。"""
        if any(p.track_id == self.operator_id for p in persons):
            return None  # 作業員還在畫面上，只是走出區域
        near = []
        for track_id, person in inside.items():
            dx, dy = person.foot[0] - self._last_foot[0], person.foot[1] - self._last_foot[1]
            is_new = self._entered[track_id] > self._last_time
            if is_new and (dx * dx + dy * dy) ** 0.5 <= self.HANDOVER_DISTANCE * person.height:
                near.append(track_id)
        return near[0] if len(near) == 1 else None

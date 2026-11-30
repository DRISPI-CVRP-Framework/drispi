"""Baselines subtracted from the reward (C1)."""

from __future__ import annotations

from collections import deque


class Baseline:
    """``value`` is read before a credit, ``update`` is called with the reward after."""

    name = "none"

    def value(self, wheel: str, channel: str) -> float | None:
        """Baseline for the next credit on ``wheel``; ``None`` if no history yet."""
        return 0.0

    def update(self, wheel: str, channel: str, r: float) -> None:
        pass


class NoBaseline(Baseline):
    name = "none"


class _Keyed(Baseline):
    def __init__(self, scope: str = "wheel", per_channel: bool = False, init: float | None = None):
        if scope not in ("wheel", "global"):
            raise ValueError("scope must be 'wheel' or 'global'")
        self.scope, self.per_channel, self.init = scope, per_channel, init

    def key(self, wheel: str, channel: str) -> tuple[str, str]:
        w = "*" if self.scope == "global" else wheel
        c = channel if self.per_channel else "*"
        return (w, c)


class WindowMean(_Keyed):
    """Mean of the last ``window`` rewards credited on the wheel (thesis wording)."""

    name = "window"

    def __init__(self, window: int = 20, **kw) -> None:
        super().__init__(**kw)
        self.window = window
        self._h: dict[tuple[str, str], deque[float]] = {}

    def value(self, wheel: str, channel: str) -> float | None:
        h = self._h.get(self.key(wheel, channel))
        if h:
            return sum(h) / len(h)
        return self.init

    def update(self, wheel: str, channel: str, r: float) -> None:
        self._h.setdefault(self.key(wheel, channel), deque(maxlen=self.window)).append(r)


class EMA(_Keyed):
    """Exponential moving average with rate ``beta``, updated after use."""

    name = "ema"

    def __init__(self, beta: float = 0.1, **kw) -> None:
        super().__init__(**kw)
        self.beta = beta
        self._m: dict[tuple[str, str], float] = {}

    def value(self, wheel: str, channel: str) -> float | None:
        return self._m.get(self.key(wheel, channel), self.init)

    def update(self, wheel: str, channel: str, r: float) -> None:
        k = self.key(wheel, channel)
        old = self._m.get(k)
        self._m[k] = r if old is None else (1.0 - self.beta) * old + self.beta * r

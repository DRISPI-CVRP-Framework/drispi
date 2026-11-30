"""Weight representations under signed credit (C7)."""

from __future__ import annotations

import math

from .types import WheelSpec


def floored(weights: list[float], p_min: float) -> list[float]:
    """Normalize, floor at ``p_min``, renormalize (T3 ``eq:haos-probability``)."""
    total = sum(weights)
    n = len(weights)
    raw = [1.0 / n] * n if total <= 0.0 else [w / total for w in weights]
    fl = [p if p > p_min else p_min for p in raw]
    s = sum(fl)
    return [p / s for p in fl]


class WeightRep:
    """State per wheel plus the map to selection probabilities."""

    name = "base"
    gamma = 1.0

    def __init__(self, wheels: dict[str, WheelSpec]) -> None:
        self.wheels = wheels

    def weights(self, wheel: str) -> list[float]:
        raise NotImplementedError

    def probabilities(self, wheel: str) -> list[float]:
        return floored(self.weights(wheel), self.wheels[wheel].min_weight)

    def credit(self, wheel: str, arm: int, delta: float) -> tuple[float, float, bool]:
        """Apply ``delta``; return (state before, state after, truncated by a floor)."""
        raise NotImplementedError

    def decay(self) -> None:
        pass

    def state(self) -> dict[str, list[float]]:
        return {w: list(self.weights(w)) for w in self.wheels}


class AdditiveFloor(WeightRep):
    """v1 update ``w <- max(w + delta, floor)`` and decay ``w <- max(gamma w, floor)``.

    ``floor == w0`` is v1. A lower floor leaves room for negative credit (C7 d).
    """

    name = "additive"

    def __init__(
        self,
        wheels: dict[str, WheelSpec],
        w0: float = 10.0,
        floor: float | None = None,
        gamma: float = 0.95,
    ) -> None:
        super().__init__(wheels)
        self.w0 = w0
        self.floor = w0 if floor is None else floor
        self.gamma = gamma
        self._w = {n: [w0] * s.n_arms for n, s in wheels.items()}

    def weights(self, wheel: str) -> list[float]:
        return self._w[wheel]

    def credit(self, wheel: str, arm: int, delta: float) -> tuple[float, float, bool]:
        w = self._w[wheel]
        before = w[arm]
        raw = before + delta
        w[arm] = raw if raw > self.floor else self.floor
        return before, w[arm], raw < self.floor

    def decay(self) -> None:
        g, fl = self.gamma, self.floor
        for n, w in self._w.items():
            self._w[n] = [x * g if x * g > fl else fl for x in w]


class Exponential(WeightRep):
    """Decayed credit sum ``S`` with weights ``exp(eta S)`` (importance-weighted form)."""

    name = "exponential"

    def __init__(self, wheels: dict[str, WheelSpec], eta: float = 0.2, gamma: float = 0.95):
        super().__init__(wheels)
        self.eta, self.gamma = eta, gamma
        self._s = {n: [0.0] * s.n_arms for n, s in wheels.items()}

    def weights(self, wheel: str) -> list[float]:
        s = self._s[wheel]
        m = max(s)
        return [math.exp(self.eta * (x - m)) for x in s]  # max-shifted: no overflow

    def credit(self, wheel: str, arm: int, delta: float) -> tuple[float, float, bool]:
        s = self._s[wheel]
        before = s[arm]
        s[arm] = before + delta
        return before, s[arm], False

    def decay(self) -> None:
        g = self.gamma
        for n, s in self._s.items():
            self._s[n] = [x * g for x in s]

    def state(self) -> dict[str, list[float]]:
        return {w: list(s) for w, s in self._s.items()}


class ValueEstimate(WeightRep):
    """Per-arm value ``Q`` updated on draws, mapped to probabilities (C7 c).

    ``softmax``: ``exp(Q / tau)``. ``proportional``: ``max(Q - min Q, 0) + eps``.
    There is no global decay: ``alpha`` is the forgetting rate. Only the drawn
    arm moves, so a rarely drawn arm keeps a stale value.
    """

    name = "value"

    def __init__(
        self,
        wheels: dict[str, WheelSpec],
        alpha: float = 0.2,
        tau: float = 1.0,
        mapping: str = "softmax",
        eps: float = 1e-3,
    ) -> None:
        super().__init__(wheels)
        if mapping not in ("softmax", "proportional"):
            raise ValueError("mapping must be 'softmax' or 'proportional'")
        self.alpha, self.tau, self.mapping, self.eps = alpha, tau, mapping, eps
        self._q = {n: [0.0] * s.n_arms for n, s in wheels.items()}

    def weights(self, wheel: str) -> list[float]:
        q = self._q[wheel]
        if self.mapping == "softmax":
            m = max(q)
            return [math.exp((x - m) / self.tau) for x in q]
        lo = min(q)
        return [x - lo + self.eps for x in q]

    def credit(self, wheel: str, arm: int, delta: float) -> tuple[float, float, bool]:
        q = self._q[wheel]
        before = q[arm]
        q[arm] = before + self.alpha * (delta - before)
        return before, q[arm], False

    def state(self) -> dict[str, list[float]]:
        return {w: list(q) for w, q in self._q.items()}

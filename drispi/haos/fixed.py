"""Fixed-arm configuration theta_fix (HAOS v2 experiment interface, spec 6.2).

The subcluster count is stated by a rule and a parameter so that it carries
over between instances of different size (OQ-01). The other levels are plain
values. The result is resolved once per instance and logged in the ``init``
event.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

K_RULES = ("domain_quantile", "customers_per_subcluster", "routes_per_subcluster")


@dataclass(frozen=True)
class FixedSpec:
    """Instance-independent description of theta_fix."""

    k_rule: str = "domain_quantile"
    k_param: float = 0.5
    k_snap: bool = False
    lambda_demand: float = 0.4
    paradigm: str = "route"
    method: str = "kmeans"
    solver: str = "filo2"
    fallback_vertex_method: str = "kmeans"


@dataclass(frozen=True)
class FixedResolution:
    """theta_fix resolved for one instance, with the audit fields."""

    k: int
    k_unsnapped: int
    snapped: bool
    in_domain: bool
    k_rule: str
    k_param: float
    n: int
    K: int
    lambda_demand: float
    paradigm: str
    method: str
    solver: str
    fallback_vertex_method: str

    def to_dict(self) -> dict:
        return asdict(self)


def _nearest(domain: list[int], k: int) -> int:
    return min(domain, key=lambda d: (abs(d - k), d))


def resolve_fixed_k(
    spec: FixedSpec, domain: list[int], *, n_customers: int, K: int
) -> tuple[int, int, bool]:
    """Return ``(k, k_unsnapped, snapped)`` for the rule of ``spec``."""
    if spec.k_rule not in K_RULES:
        raise ValueError(f"Invalid fixed_k_rule: {spec.k_rule!r}; expected one of {K_RULES}")
    hi = max(2, K)
    if spec.k_rule == "domain_quantile":
        u = float(spec.k_param)
        if not 0.0 <= u <= 1.0:
            raise ValueError("fixed_k_param must lie in [0, 1] for domain_quantile")
        raw = domain[int(round(u * (len(domain) - 1)))]
    elif spec.k_rule == "customers_per_subcluster":
        if spec.k_param <= 0:
            raise ValueError("fixed_k_param must be positive for customers_per_subcluster")
        raw = max(2, min(hi, int(round(n_customers / float(spec.k_param)))))
    else:
        if spec.k_param <= 0:
            raise ValueError("fixed_k_param must be positive for routes_per_subcluster")
        raw = max(2, min(hi, int(round(K / float(spec.k_param)))))
    if spec.k_snap and raw not in domain:
        return _nearest(domain, raw), raw, True
    return raw, raw, False


def resolve_fixed(
    spec: FixedSpec,
    domain: list[int],
    *,
    n_customers: int,
    K: int,
) -> FixedResolution:
    k, raw, snapped = resolve_fixed_k(spec, domain, n_customers=n_customers, K=K)
    if not math.isfinite(k):  # pragma: no cover - defensive
        raise ValueError("resolved k is not finite")
    return FixedResolution(
        k=k,
        k_unsnapped=raw,
        snapped=snapped,
        in_domain=k in domain,
        k_rule=spec.k_rule,
        k_param=float(spec.k_param),
        n=n_customers,
        K=K,
        lambda_demand=spec.lambda_demand,
        paradigm=spec.paradigm,
        method=spec.method,
        solver=spec.solver,
        fallback_vertex_method=spec.fallback_vertex_method,
    )

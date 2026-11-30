"""Deferred (SC/SP) credit shares per tag (C3)."""

from __future__ import annotations

from .types import DeferredEvent, TagShare

SHARE_RULES = ("broadcast", "route_share", "literal", "customer_share", "holdout", "exposure")


def tag_credits(rule: str, event: DeferredEvent, kappa: float = 1.0) -> list[tuple[TagShare, float]]:
    """Reward of each distinct tag of an event.

    ``broadcast``: v1, every tag gets the full reward. ``route_share``:
    ``kappa R n_tau / N``, so the credits of an event sum to ``kappa R``.
    ``literal``: ``kappa R / n_tau`` (pays a one-route tag more than a
    twenty-route tag). ``customer_share``: by customers served. ``holdout``:
    nothing. ``exposure``: ``kappa R (n_tau/N - pi_tau)`` with ``pi_tau`` the
    tag's share of the tagged pool routes.
    """
    if rule not in SHARE_RULES:
        raise ValueError(f"unknown deferred share rule: {rule!r}")
    tags = event.tags
    if not tags or rule == "holdout":
        return []
    big_n = sum(t.n_routes for t in tags)
    n_cust = sum(t.n_customers for t in tags)
    out: list[tuple[TagShare, float]] = []
    for t in tags:
        if rule == "broadcast":
            c = event.value
        elif rule == "route_share":
            c = kappa * event.value * t.n_routes / big_n
        elif rule == "literal":
            c = kappa * event.value / t.n_routes
        elif rule == "customer_share":
            c = kappa * event.value * (t.n_customers / n_cust if n_cust else 0.0)
        else:  # exposure
            pi = t.pool_share if t.pool_share is not None else 0.0
            c = kappa * event.value * (t.n_routes / big_n - pi)
        out.append((t, c))
    return out

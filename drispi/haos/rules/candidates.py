"""Named candidate rules for the harness (families of the spec, scales untuned).

The scales (``eta``, ``scale``, ``alpha``, ``tau``) are placeholders to be set
against the reward dispersion. The synthetic test grids over them. None of
these is a decision: they are the options OQ-15 to OQ-20 choose between.
"""

from __future__ import annotations

from collections.abc import Callable

from .baselines import EMA, WindowMean
from .rewards import ClippedLinear, Linear, OutcomeScorer, Standardized, WindowRank
from .rule import CreditRule, v1_rule
from .types import WheelSpec
from .weights import AdditiveFloor, Exponential, ValueEstimate

Factory = Callable[..., CreditRule]


def _make(wheels, name, form, rep, baseline=None, **kw) -> CreditRule:
    scorer_kw = {"scored": "bg"}
    scorer_kw.update({k: kw.pop(k) for k in ("ref", "scored", "per_channel_window") if k in kw})
    return CreditRule(name, wheels, OutcomeScorer(form=form, **scorer_kw), rep, baseline, **kw)


def _v1(wheels: dict[str, WheelSpec], **kw) -> CreditRule:
    return v1_rule(wheels, **kw)


def _v1_ct(wheels, **kw):
    """v1 weights and rewards, but the three-level bucket against C_t (C6 i)."""
    r = v1_rule(wheels, **kw)
    r.name = "v1_ct"
    r.scorer.v1_ref = "ct"
    return r


def _lin_base_add(wheels, eta=3.0, window=20, floor=5.0, **kw):
    return _make(
        wheels, "lin_base_add", Linear(eta), AdditiveFloor(wheels, w0=10.0, floor=floor),
        WindowMean(window), **kw,
    )


def _rank_base_add(wheels, scale=4.0, window=20, floor=5.0, **kw):
    return _make(
        wheels, "rank_base_add", _Scaled(WindowRank(window), scale),
        AdditiveFloor(wheels, w0=10.0, floor=floor), WindowMean(window), **kw,
    )


def _std_exp(wheels, eta=0.3, window=20, **kw):
    return _make(wheels, "std_exp", Standardized(window), Exponential(wheels, eta=eta), **kw)


def _lin_base_c4_exp(wheels, eta=3.0, window=20, expo=0.05, rho_max=20.0, **kw):
    return _make(
        wheels, "lin_base_c4_exp", Linear(eta), Exponential(wheels, eta=expo),
        WindowMean(window), importance="clip", rho_max=rho_max, **kw,
    )


def _clip_base_c4_exp(wheels, eta=3.0, q_max=0.4, window=20, expo=0.05, rho_max=20.0, **kw):
    return _make(
        wheels, "clip_base_c4_exp", ClippedLinear(eta, q_max), Exponential(wheels, eta=expo),
        WindowMean(window), importance="clip", rho_max=rho_max, **kw,
    )


def _rank_base_c4_add(wheels, scale=4.0, window=20, floor=5.0, rho_max=20.0, **kw):
    return _make(
        wheels, "rank_base_c4_add", _Scaled(WindowRank(window), scale),
        AdditiveFloor(wheels, w0=10.0, floor=floor), WindowMean(window),
        importance="clip", rho_max=rho_max, **kw,
    )


def _lin_base_value(wheels, eta=3.0, window=20, alpha=0.15, tau=1.0, **kw):
    return _make(
        wheels, "lin_base_value", Linear(eta), ValueEstimate(wheels, alpha=alpha, tau=tau),
        WindowMean(window), **kw,
    )


def _adv_exp(wheels, eta=10.0, expo=0.03, window=60, **kw):
    return _make(
        wheels, "adv_exp", Linear(eta), Exponential(wheels, eta=expo),
        assignment="advantage", adv_window=window, **kw,
    )


def _adv_add(wheels, eta=30.0, window=60, floor=5.0, **kw):
    return _make(
        wheels, "adv_add", Linear(eta), AdditiveFloor(wheels, w0=10.0, floor=floor),
        assignment="advantage", adv_window=window, **kw,
    )


class _Scaled:
    """Wrap a reward form with a constant factor."""

    def __init__(self, inner, scale: float) -> None:
        self.inner, self.scale = inner, scale
        self.name = inner.name

    def value(self, q: float, key: str = "all") -> float:
        return self.scale * self.inner.value(q, key)


CANDIDATES: dict[str, Factory] = {
    "v1": _v1,
    "v1_ct": _v1_ct,
    "lin_base_add": _lin_base_add,
    "rank_base_add": _rank_base_add,
    "std_exp": _std_exp,
    "lin_base_c4_exp": _lin_base_c4_exp,
    "clip_base_c4_exp": _clip_base_c4_exp,
    "rank_base_c4_add": _rank_base_c4_add,
    "lin_base_value": _lin_base_value,
    "adv_exp": _adv_exp,
    "adv_add": _adv_add,
}


def build_candidate(name: str, wheels: dict[str, WheelSpec], **params) -> CreditRule:
    try:
        factory = CANDIDATES[name]
    except KeyError:
        raise ValueError(f"unknown candidate {name!r}; known: {sorted(CANDIDATES)}") from None
    return factory(wheels, **params)


# (label, candidate, params). The scales are the tuning axis of the harness and the replay.
VARIANTS: list[tuple[str, str, dict]] = [
    ("v1", "v1", {}),
    ("v1_ct", "v1_ct", {}),
    *[(f"lin_base_add:eta={e}", "lin_base_add", {"eta": e}) for e in (10, 30, 100)],
    *[(f"rank_base_add:scale={s}", "rank_base_add", {"scale": s}) for s in (10, 30, 100)],
    *[(f"std_exp:eta={e}", "std_exp", {"eta": e}) for e in (0.1, 0.3, 1.0)],
    *[(f"lin_base_c4_exp:expo={x}", "lin_base_c4_exp", {"eta": 10.0, "expo": x})
      for x in (0.003, 0.01, 0.03)],
    *[(f"clip_base_c4_exp:expo={x}", "clip_base_c4_exp", {"eta": 10.0, "expo": x})
      for x in (0.003, 0.01, 0.03)],
    *[(f"rank_base_c4_add:scale={s}", "rank_base_c4_add", {"scale": s}) for s in (3, 10, 30)],
    *[(f"lin_base_value:eta={e},tau={t}", "lin_base_value", {"eta": e, "tau": t})
      for e in (10, 30) for t in (1.0, 3.0)],
]
VARIANT = {v[0]: v for v in VARIANTS}


def build_variant(label: str, wheels: dict[str, WheelSpec]) -> CreditRule:
    """A named variant (candidate plus scale parameters); the rule is named ``label``."""
    if label in AB_SPECS:
        return build_ab(label, wheels)
    _, cand, params = VARIANT[label]
    rule = build_candidate(cand, wheels, **params)
    rule.name = label
    return rule


# -- one-change-at-a-time ablations around a reference rule -----------------------------------
#
# R0: standardized outcome (window 20) of the BG candidate against the incumbent at the draw,
# exponential weights on a decayed credit sum, full-configuration credit, no importance weight,
# deferred broadcast. Each label changes one element, so the harness shows the effect of a single
# choice (OQ-15 to OQ-20). Scales are matched so the exponent increment per outcome is about the
# same (see the memo); the harness also reports the S0 concentration to compare on the frontier.

_R0 = {"form": ("std", 20), "base": None, "rep": ("exp", 0.3), "scorer": {}, "rule": {}}


def _ab(**changes) -> dict:
    spec = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _R0.items()}
    for k, v in changes.items():
        if k in ("scorer", "rule"):
            spec[k].update(v)
        else:
            spec[k] = v
    return spec


_LIN = {"form": ("lin", 1.0), "base": ("win", 20, "wheel"), "rep": ("exp", 1.5)}
AB_SPECS: dict[str, dict] = {
    "ab:R0": _ab(),
    # C1 baseline (linear reward, exponent 1.5 per pp)
    "ab:base=none": _ab(**{**_LIN, "base": None}),
    "ab:base=window": _ab(**_LIN),
    "ab:base=ema": _ab(**{**_LIN, "base": ("ema", 0.1, "wheel")}),
    "ab:base=global": _ab(**{**_LIN, "base": ("win", 20, "global")}),
    # C2 reward form
    "ab:form=linear": _ab(**_LIN),
    "ab:form=clipped": _ab(**{**_LIN, "form": ("clip", 1.0, 0.4)}),
    "ab:form=rank": _ab(**{**_LIN, "form": ("rank", 20, 1.0), "rep": ("exp", 1.0)}),
    "ab:form=threelevel": _ab(form=None, base=("win", 20, "wheel"), rep=("exp", 0.3)),
    # C6 reference cost and scored candidate
    "ab:ref=dr_candidate": _ab(scorer={"ref": "dr_candidate"}),
    "ab:ref=last_cost": _ab(scorer={"ref": "last_cost"}),
    "ab:ref=prev_final": _ab(scorer={"ref": "prev_final"}),
    "ab:scored=dr": _ab(scorer={"scored": "dr"}),
    "ab:scored=both": _ab(scorer={"scored": "both"}),
    "ab:scored=best_of": _ab(scorer={"scored": "best_of"}),
    # C4 importance weight (exponent scaled by the mean 1/p, about 5)
    "ab:c4=none@0.06": _ab(rep=("exp", 0.06)),
    "ab:c4=draw@0.06": _ab(rep=("exp", 0.06), rule={"importance": "draw"}),
    "ab:c4=clip20@0.06": _ab(rep=("exp", 0.06), rule={"importance": "clip", "rho_max": 20.0}),
    "ab:c4=clip5@0.06": _ab(rep=("exp", 0.06), rule={"importance": "clip", "rho_max": 5.0}),
    "ab:c4=marginal@0.06": _ab(
        rep=("exp", 0.06), rule={"importance": "clip", "rho_max": 20.0, "method_p": "marginal"}
    ),
    "ab:c4=clip20@0.12": _ab(rep=("exp", 0.12), rule={"importance": "clip", "rho_max": 20.0}),
    # C3 deferred share
    "ab:def=route_share": _ab(rule={"deferred": "route_share"}),
    "ab:def=literal": _ab(rule={"deferred": "literal"}),
    "ab:def=customer_share": _ab(rule={"deferred": "customer_share"}),
    "ab:def=exposure": _ab(rule={"deferred": "exposure"}),
    "ab:def=holdout": _ab(rule={"deferred": "holdout"}),
    # C5 assignment
    "ab:assign=advantage": _ab(rule={"assignment": "advantage"}),
    "ab:assign=advantage_w120": _ab(rule={"assignment": "advantage", "adv_window": 120}),
    # C7 weight representation (standardized reward)
    "ab:rep=add_floor10@3": _ab(rep=("add", 10.0, 3.0)),
    "ab:rep=add_floor5@3": _ab(rep=("add", 5.0, 3.0)),
    "ab:rep=add_floor0@3": _ab(rep=("add", 0.0, 3.0)),
    "ab:rep=add_floor5@8": _ab(rep=("add", 5.0, 8.0)),
    "ab:rep=value_softmax": _ab(rep=("value", 0.15, 0.5, "softmax")),
    "ab:rep=value_prop": _ab(rep=("value", 0.15, 0.5, "proportional")),
}
AB_LABELS = list(AB_SPECS)


def _ab_form(spec):
    if spec is None:
        return None
    kind = spec[0]
    if kind == "std":
        return Standardized(spec[1])
    if kind == "lin":
        return Linear(spec[1])
    if kind == "clip":
        return ClippedLinear(spec[1], spec[2])
    if kind == "rank":
        return _Scaled(WindowRank(spec[1]), spec[2])
    raise ValueError(kind)


def build_ab(label: str, wheels: dict[str, WheelSpec]) -> CreditRule:
    spec = AB_SPECS[label]
    base = spec["base"]
    baseline = None
    if base is not None:
        baseline = WindowMean(base[1], scope=base[2]) if base[0] == "win" else EMA(base[1], scope=base[2])
    rep = spec["rep"]
    if rep[0] == "exp":
        rep_obj = Exponential(wheels, eta=rep[1])
    elif rep[0] == "add":
        rep_obj = AdditiveFloor(wheels, w0=10.0, floor=rep[1])
    else:
        rep_obj = ValueEstimate(wheels, alpha=rep[1], tau=rep[2], mapping=rep[3])
    if rep[0] == "add":  # the additive weights need the reward scaled to weight units
        form = spec["form"]
        inner = _ab_form(form)
        form_obj = _Scaled(inner, rep[2]) if inner is not None else None
    else:
        form_obj = _ab_form(spec["form"])
    scorer = {"scored": "bg", **spec["scorer"]}
    rule = CreditRule(
        label, wheels, OutcomeScorer(form=form_obj, **scorer), rep_obj, baseline, **spec["rule"]
    )
    return rule

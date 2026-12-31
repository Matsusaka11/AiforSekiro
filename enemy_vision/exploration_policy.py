"""Small, frozen-for-one-round action distributions. No game state or outcome input."""

from math import isclose, isfinite


BASE = {
    "near": {"attack": .84, "circle": .08, "wait": .08},
    "approach": {"approach": .90, "wait": .10},
    "peril_close": {"jump": .5, "step": .5},
    "peril_far": {"jump": .5, "step": .5},
}
COUNTERS = {
    "after_deflect": {"attack": .98, "wait": .02},
    "after_mikiri": {"thrust": .76, "attack": .17, "wait": .07},
}
OPENING = {**BASE, **COUNTERS, "pressure":{"attack":.97,"wait":.03}}
KEYMAP = "space-step-shift-jump-escape-space-lock-u"
FLOOR = .05
RIPOSTE_FLOOR = .01
HIGH_INTENT = ("after_deflect","pressure")
AGGRESSIVE_MS = 100
ADVANCE_MS = 80
CALM_MS = 60
CALM_ATTACK_FACTOR = 2.25
ORDINARY_WINDOW_MS = 600
APPROACH_WINDOW_MS = 300


def calm_window(score, threat, closing, height, *, height_limit=.55):
    """A stricter subset of the usual visible, stable, close-range opportunities."""
    return (score is not None and score < .06 and threat is not None and threat < .30
            and closing is not None and abs(closing) <= 2.4
            and height is not None and abs(height) <= height_limit)


def calm_weights(near):
    """Reweight this one draw while preserving the teacher's round policy and alternatives."""
    odds = dict(near)
    odds["attack"] *= CALM_ATTACK_FACTOR
    total = sum(odds.values())
    return {name: weight/total for name, weight in odds.items()}


def choice_at(distribution, roll):
    """Same ordered draw as Random.choices, with a replayable uniform sample."""
    if not 0 <= roll < 1:
        raise ValueError("探索抽签值超出范围。")
    target = roll * sum(distribution.values())
    upto = 0.
    for name, weight in distribution.items():
        upto += weight
        if target < upto:
            return name
    return next(reversed(distribution))


def changed_fraction(first, second):
    """Probability that the same uniform roll gives different actions."""
    if tuple(first) != tuple(second):
        raise ValueError("对照策略的抽签顺序不同。")
    a, b = sum(first.values()), sum(second.values())
    left = right = same = 0.
    for name in first:
        x, y = left+first[name], right+second[name]
        same += max(0., min(x/a, y/b) - max(left/a, right/b))
        left, right = x, y
    return 0. if same > 1.-1e-12 else 1.-same


def checked_weights(weights):
    if weights.keys() != OPENING.keys():
        raise ValueError("探索场景不完整。")
    for key, options in weights.items():
        floor = RIPOSTE_FLOOR if key in HIGH_INTENT else FLOOR
        if (options.keys() != OPENING[key].keys() or not isclose(sum(options.values()), 1.)
                or not all(isfinite(v) and floor <= v < 1. for v in options.values())):
            raise ValueError(f"探索概率无效。请检查 {key}。")
    return {key:dict(p) for key,p in weights.items()}

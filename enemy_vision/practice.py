"""Recorder-only track transitions. Never part of a student's feature vector."""

from math import dist

REFILL = "practice_refill"
MAX_REFILL_NS = 8_330_000
MAX_STEP = 0.15


def transition(a, b, *, interrupted=False):
    """Conservatively identify a stationary 1-HP reset in the practice mod.

    All refills still split the trajectory. Only a verified, uninterrupted
    one may preserve an existing toggle when the user requested loop mode.
    """
    if a is None or a.get("run_id") != b.get("run_id"):
        return "new_run"
    if a["target_id"] != b["target_id"]:
        return "target_changed"
    ticks = b["state_tick"] - a["state_tick"]
    if ticks < 0:
        return "tick_reset"
    delta = b["sample_ns"] - a["sample_ns"]
    if interrupted or not 0 < delta <= MAX_REFILL_NS or ticks > 1:
        return "interruption"
    if not a["sample_ns"] < b["sample_start_ns"] <= b["sample_ns"]:
        return "timing_unknown"
    for side in ("wolf", "enemy"):
        maximum = side + "_max_hp"
        hp = side + "_hp"
        if not (a.get(maximum) and a[maximum] == b.get(maximum)
                and 0 < a[hp] <= a[maximum] and 0 < b[hp] <= b[maximum]):
            return "state_changed"
    if b["wolf_hp"] != b["wolf_max_hp"] or a["wolf_hp"] >= b["wolf_hp"]:
        return "other_transition"
    if a["wolf_hp"] != 1 or b["enemy_hp"] != b["enemy_max_hp"]:
        return "unconfirmed_refill"
    for key in ("wolf_xyz", "enemy_xyz"):
        if not (a.get(key) and b.get(key) and len(a[key]) == len(b[key]) == 3
                and dist(a[key], b[key]) <= MAX_STEP):
            return "position_changed"
    return REFILL


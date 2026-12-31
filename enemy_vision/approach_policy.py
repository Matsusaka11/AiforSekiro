"""Optional, causal far-range approach policy shared by live play and review."""
from math import hypot

from . import encounters
from .exploration_policy import FLOOR, calm_window
from .guard_control import FRAME_LIMIT, MS
from .reflection_guard import policy_score


VERSION = "active-approach-1"
REACH = 2.05
HOLD_MS = 150
HIGH_Y = 110
NORMAL_Y = 150
STABLE_MS = 100
SLOPE_MS = 250
HALF_MS = 250
TALL = frozenset(("monk", "true_monk"))


def supported(boss):
    return boss in encounters.BY_KEY and encounters.BY_KEY[boss].kind not in ("puzzle", "dragon")


def known_slope(terrain, view):
    """Require prior traversals near both feet and one short step along the heading."""
    if not terrain or not view or view.distance < 4 or view.y is None or view.enemy_y is None:
        return False
    dy = view.enemy_y - view.y
    if abs(dy) > min(1.25, view.distance*.25):
        return False
    # The two search circles around Wolf and the step overlap. A single old
    # footprint under Wolf cannot also prove that the ground ahead was used.
    for step in (0., .75, view.distance):
        matches = terrain.ground_points(view.x + step*view.fx, view.y + step*dy/view.distance,
                                        view.z + step*view.fz)
        if not any(((x-view.x)*view.fx + (z-view.z)*view.fz > .375) == (step > 0)
                   for x,z in matches):
            return False
    return True


def distribution(weights, calm_ms):
    """Reduce only this draw's excess wait probability. Keep the published weights intact."""
    if not calm_ms or weights["wait"] <= FLOOR:
        return weights
    wait = FLOOR + (weights["wait"] - FLOOR) * 2.**(-calm_ms / HALF_MS)
    return {"approach": 1. - wait, "wait": wait}


def interruption(plan, start_ns):
    """Would this decision stop W while the common 150 ms exposure is open?"""
    decision = plan["decision_ns"]
    if not start_ns <= decision < start_ns + HOLD_MS * MS:
        return None
    if plan.get("cancel"):
        return plan["state"]
    # During an explicit wait there is no motor, hence no real brake receipt.
    # Uncalibrated arenas can display a wall hint without braking a held W.
    # Only the calibrated rooftop's boundary test actually engages that brake.
    if (plan.get("risk") and plan.get("clearance") is not None
            or plan.get("distance", float("inf")) <= REACH):
        return "brake"
    return None


class Window:
    """Consecutive, low-risk observations. Time comes from the image clock only."""

    def __init__(self, target, terrain=None):
        boss = encounters.key(target)
        if not supported(boss):
            raise ValueError("当前对手不支持主动接近实验。")
        self.high = boss in TALL
        self.terrain = terrain if boss == encounters.MIBU else None
        self.authorization = None
        self.reset()

    def reset(self):
        self.last = self.since = self.lock = self.segment = None
        self.slope_height = None

    def observe(self, now, segment, row, *, defending=False, duplicate=False, view=None):
        lock = row.get("lock")
        if (defending or duplicate or not lock or not row.get("axis") or row.get("sweep")
                or row.get("blade_busy") is not False or row.get("rise") or row.get("wall")
                or row.get("risk") or row.get("sample_ns") is None or row["sample_ns"] > now
                or not row.get("distance", 0) > REACH or not 0 <= row["warn"] < .45
                or abs(lock[0] - 480) > 60 or not (HIGH_Y if self.high else NORMAL_Y) <= lock[1] <= 330
                or not calm_window(row.get("score"), row.get("threat"), row.get("closing"), row.get("height"),
                                   height_limit=1.25 if self.terrain else .55)
                or row["score"] < 0 or row["threat"] < 0):
            self.reset()
            return {}
        slope = abs(row["height"]) > .55
        if slope and (abs(row["closing"]) > 1.2 or not known_slope(self.terrain, view)):
            self.reset()
            return {}
        if (self.segment != segment or self.last is None or not 0 < now - self.last < FRAME_LIMIT
                or slope != (self.slope_height is not None)
                or slope and abs(row["height"] - self.slope_height) > .10
                or hypot(lock[0] - self.lock[0], lock[1] - self.lock[1]) > 24):
            self.since = now
            self.slope_height = row["height"] if slope else None
        self.last, self.lock, self.segment = now, lock, segment
        elapsed = (now - self.since) / MS
        ready = elapsed >= (SLOPE_MS if slope else STABLE_MS)
        info = dict(advance_ms=elapsed, high_ready=lock[1] < NORMAL_Y and ready)
        if slope:
            info["slope_ready"] = ready
        return info

    def verify(self, frame, guard, plan, view=None):
        """Replay the observation clock, including lost authorization and blocked inputs."""
        if self.authorization != guard.get("authorization"):
            self.reset()
            self.authorization = guard.get("authorization")
        defending = (guard.get("held_before") or guard.get("held_after") or guard.get("student_suggest")
                     or guard["result"] == "blocked")
        evidence = self.observe(frame["source_ns"], frame["segment"], plan, defending=defending, view=view,
                                duplicate=frame.get("duplicate_image", False))
        if ({k: plan[k] for k in ("advance_ms", "high_ready", "slope_ready") if k in plan} != evidence
                or evidence and plan.get("score") != policy_score(guard)):
            raise ValueError("无法复现主动接近的连续低威胁时间。")
        for kind in ("high", "slope"):
            if plan.get(kind+"_approach") and (not evidence.get(kind+"_ready") or plan.get("counter")
                    or plan.get("pressure") or plan["state"] not in ("approach", "cooldown", "no_path")
                    or plan.get("action") not in (None, "approach")):
                raise ValueError("放宽锁定点或地面高度缺少连续证据，或被用于前进以外的操作。")
        if plan.get("context") == "approach":
            lock = plan.get("lock")
            if (not lock or not plan.get("distance", 0) > REACH
                    or abs(plan["height"]) > .85 and not plan.get("slope_approach")
                    or not NORMAL_Y <= lock[1] <= 330 and not plan.get("high_approach")):
                raise ValueError("接近选择与锁定点高度或距离不匹配。")
        if plan["result"] == "blocked" and plan.get("reason") != "busy":
            self.reset()

"""Causal teacher state shared by the live recorder and older recordings."""

from collections import Counter, deque
from math import dist, isfinite

from .game_window import FPS, NS


HALF_TICK_NS = NS // (2 * FPS)
MAX_SAMPLE_GAP_NS = 2 * NS // FPS
SIDES = ("wolf", "enemy")
STATE_FIELDS = tuple(f"{side}_{field}" for side in SIDES
                     for field in ("posture", "max_posture", "rotation"))
MOTION_FIELDS = ("wolf_velocity", "enemy_velocity", "relative_velocity",
                 "closing_speed", "velocity_window_ns", "velocity_read_start_ns")
NO_MOTION = dict.fromkeys(MOTION_FIELDS)


def checked_posture(value, maximum):
    if type(value) is int and type(maximum) is int and 0 <= value <= maximum and maximum > 0:
        return value, maximum
    return None, None


def checked_rotation(value):
    # Same raw scalar range as game.rs sane_angle, with no direction conversion.
    return value if type(value) in (int, float) and -7 <= value <= 7 else None


def _valid_xyz(point):
    return (isinstance(point, (list, tuple)) and len(point) == 3
            and all(type(x) in (int, float) and isfinite(x) for x in point))


def valid_position(record):
    """Check raw coordinates independently of freshness and clock validation."""
    tick = record.get("state_tick")
    return (type(tick) is int and tick >= 0
            and _valid_xyz(record.get("wolf_xyz")) and _valid_xyz(record.get("enemy_xyz")))


def _same_track(a, b):
    return all(a.get(k) == b.get(k) for k in
               ("run_id", "segment", "episode", "target_id", "track_start_ns"))


def _same_xyz(a, b):
    return a["wolf_xyz"] == b["wolf_xyz"] and a["enemy_xyz"] == b["enemy_xyz"]


def _motion(first, last):
    elapsed = last["sample_ns"] - first["sample_ns"]
    scale = NS / elapsed

    def velocity(key):
        return [(b - a) * scale for a, b in zip(first[key], last[key])]

    wolf, enemy = velocity("wolf_xyz"), velocity("enemy_xyz")
    before = dist(first["wolf_xyz"], first["enemy_xyz"])
    after = dist(last["wolf_xyz"], last["enemy_xyz"])
    return dict(wolf_velocity=wolf, enemy_velocity=enemy,
                relative_velocity=[b - a for a, b in zip(wolf, enemy)],
                closing_speed=(before - after) * scale, velocity_window_ns=elapsed,
                velocity_read_start_ns=first.get("sample_start_ns", first["sample_ns"]))


class MotionTracker:
    """One anchor per observed world update. Never amend a previous observation."""

    def __init__(self, max_read_ns=HALF_TICK_NS):
        self.max_read_ns = max_read_ns
        self.previous = None
        self.anchors = deque(maxlen=3)
        self.motion = NO_MOTION

    def update(self, record):
        last = self.previous
        if not valid_position(record):
            self.previous = None
            self.anchors.clear()
            return dict(record, coordinate_status="invalid", **NO_MOTION)
        now, tick = record["sample_ns"], record["state_tick"]
        continuous = (last is not None and _same_track(last, record)
                      and 0 < now - last["sample_ns"] <= MAX_SAMPLE_GAP_NS
                      and tick - last["state_tick"] in (0, 1))
        self.previous = record
        if not continuous:
            self.anchors.clear()
        elif (tick != last["state_tick"] and _same_xyz(last, record)
              and now - last["sample_ns"] <= HALF_TICK_NS):
            # At 240 Hz the counter can advance one poll before the coordinates.
            # A second poll of this tick can confirm even a stationary pair.
            return dict(record, coordinate_status="pending", **NO_MOTION)

        if now - record.get("sample_start_ns", now) > self.max_read_ns:
            self.anchors.clear()
            return dict(record, coordinate_status="slow", **NO_MOTION)
        if self.anchors:
            anchor = self.anchors[-1]
            if tick == anchor["state_tick"] and _same_xyz(anchor, record):
                return dict(record, coordinate_status="valid", **self.motion)
            # A correction in the same tick, a missed tick, or a partial tick
            # at the start of a segment cannot supply a velocity interval.
            if (tick != anchor["state_tick"] + 1
                    or not HALF_TICK_NS <= now - anchor["sample_ns"] <= MAX_SAMPLE_GAP_NS):
                self.anchors.clear()
        self.anchors.append(record)
        self.motion = _motion(self.anchors[0], record) if len(self.anchors) > 1 else NO_MOTION
        return dict(record, coordinate_status="valid", **self.motion)


def motion_samples(positions, *, max_read_ns=HALF_TICK_NS):
    tracker = MotionTracker(max_read_ns)
    for record in positions:
        # Recheck the optional fields on import. Earlier logs have none.
        clean = dict(record)
        for side in SIDES:
            value, maximum, rotation = (f"{side}_{k}" for k in ("posture", "max_posture", "rotation"))
            if value in clean or maximum in clean:
                clean[value], clean[maximum] = checked_posture(clean.get(value), clean.get(maximum))
            if rotation in clean:
                clean[rotation] = checked_rotation(clean[rotation])
        yield tracker.update(clean)


class StateQuality:
    """Count observed confirmations after the fact, never use them to label the past."""

    def __init__(self):
        self.previous = None
        self.previous_valid = None
        self.counts = Counter(dict.fromkeys((
            "valid", "slow", "invalid", "pending", "pending_changed", "pending_unchanged",
            "later_changes", "with_velocity", "wolf_posture", "enemy_posture",
            "wolf_rotation", "enemy_rotation", "wolf_posture_changes", "enemy_posture_changes",
            "wolf_rotation_changes", "enemy_rotation_changes",
        ), 0))

    def observe(self, row):
        counts, last = self.counts, self.previous
        self.previous = row
        status = row["coordinate_status"]
        counts[status] += 1
        if status != "valid":
            if status != "pending":
                self.previous_valid = None
            return
        if last and _same_track(last, row) and last["state_tick"] == row["state_tick"]:
            if last["coordinate_status"] == "pending":
                counts["pending_unchanged" if _same_xyz(last, row) else "pending_changed"] += 1
            elif last["coordinate_status"] == "valid" and not _same_xyz(last, row):
                counts["later_changes"] += 1
        counts["with_velocity"] += int(row["velocity_window_ns"] is not None)
        prior = self.previous_valid
        comparable = (prior is not None and _same_track(prior, row)
                      and 0 <= row["state_tick"] - prior["state_tick"] <= 1
                      and 0 < row["sample_ns"] - prior["sample_ns"] <= MAX_SAMPLE_GAP_NS)
        for side in SIDES:
            for field in ("posture", "rotation"):
                key = f"{side}_{field}"
                if row.get(key) is not None:
                    counts[key] += 1
                    if comparable and prior.get(key) is not None and prior[key] != row[key]:
                        counts[key + "_changes"] += 1
        self.previous_valid = row

"""Teacher-only attribution of ordinary choices around a confirmed loss of Wolf HP."""
from .guard_control import MS
from .recording import identity


VERSION = "ordinary-hit-window-1"
CONTEXTS = ("near", "approach", "pressure", "after_deflect", "after_mikiri")
RECOVERY_NS = 400 * MS
TOO_SOON_NS = 50 * MS
MAX_GAP_NS = 25 * MS


def evidence(start, stamp, loss):
    """A timestamp is the first confirmed lower reading, not a game animation label."""
    delta = stamp - start
    if not -RECOVERY_NS <= delta <= TOO_SOON_NS or loss <= 0:
        return None
    return dict(reason="recent_injury" if delta <= 0 else "immediate_injury",
                sample_ns=stamp, delta_ns=delta, hp_loss=loss)


class HitHistory:
    """Remember one hit beyond the recorder's short deque. Never inspect a future sample."""

    def __init__(self):
        self.track = self.before = self.hit = None
        self.cutoff = -1

    def observe(self, frame, recent, guard):
        track = identity(frame), guard.get("authorization")
        cutoff = min(frame["source_ns"], frame["capture_start_ns"])
        after, self.cutoff = self.cutoff, cutoff
        if (not guard.get("armed") or guard["result"] == "blocked"
                or guard.get("timeline") != "live"):
            self.track = self.before = self.hit = None
            return
        if self.track != track:
            self.track, self.before, self.hit = track, None, None
        fresh = []
        for s in reversed(recent):
            if s["sample_ns"] <= after:
                break
            if s["sample_ns"] <= cutoff and s["coordinate_status"] == "valid":
                fresh.append(s)
        for s in reversed(fresh):
            stamp = s["sample_ns"]
            if (identity(s) != track[0]
                    or s["sample_end_ns"] != stamp or s["sample_start_ns"] < frame["track_start_ns"]):
                self.before = self.hit = None
                continue
            prev, self.before = self.before, s
            if (not prev or not 0 < stamp - prev["sample_ns"] <= MAX_GAP_NS
                    or s["wolf_max_hp"] != prev["wolf_max_hp"] or s["wolf_hp"] > prev["wolf_hp"]):
                self.hit = None
            elif s["wolf_hp"] < prev["wolf_hp"]:
                self.hit = stamp, prev["wolf_hp"] - s["wolf_hp"]

    def prior(self, start):
        if self.hit:
            return evidence(start, *self.hit)

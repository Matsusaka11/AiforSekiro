"""Causal geometry shared by game capture and replay. Never issues commands."""
from math import hypot, isfinite

from .position_pairs import source_time_ns
from .position_pairs import past_sample
from .recording import connected
from .game_window import NS
from .weapon_track import GAP_NS, WeaponTracker, clip


def _world(stamp, sample):
    """Relative game units only. Y is up; no HP, posture, events or action data."""
    x, y, z = (b-a for a, b in zip(sample["wolf_xyz"], sample["enemy_xyz"]))
    cutoff = min(stamp["capture_start_ns"], stamp["source_ns"])
    age = cutoff - sample["sample_ns"]
    velocity = sample.get("relative_velocity")
    known = (sample.get("velocity_window_ns") is not None and velocity is not None
             and len(velocity) == 3 and all(map(isfinite, velocity))
             and stamp["track_start_ns"] <= sample["velocity_read_start_ns"] < sample["sample_ns"])
    u, v, w = velocity if known else (0., 0., 0.)
    x, y, z = x+u*age/NS, y+v*age/NS, z+w*age/NS
    distance = hypot(x, y, z)
    closing = -(x*u+y*v+z*w)/max(.001, distance)
    # Time of closest approach for the next 150 ms under constant velocity.
    t = clip(closing*distance/max(.001, u*u+v*v+w*w), 0., .150)
    approach = hypot(x+u*t, y+v*t, z+w*t)
    return dict(sample_ns=sample["sample_ns"], tick=sample["state_tick"], age_ns=age,
                relative_xyz=(x, y, z), horizontal=hypot(x, z), height=y, distance=distance,
                velocity=(u, v, w) if known else None, closing=closing if known else None,
                near_distance=approach if known else None)


def _blade_motion(visual):
    """Unweighted speed of the blade. A low confidence fit can still veto a dash."""
    m = visual["motion"]
    # Motion of a rotating endpoint, even when the closest pixel is stationary.
    spin = abs(m["spin"])*visual["blade"]["length"]*.5
    return max(clip(spin/740, 0., 1.), clip(m["inward"]/11, 0., 1.))


def unsafe_dash(visual):
    """Use the same tracker as defense. Missing or imminent swings veto optional movement."""
    return (not visual or not visual.get("motion") or not visual.get("blade")
            or visual.get("ttc_ms") is not None or _blade_motion(visual)>=1.)


def _threat(visual, world):
    """Heuristic for preparing defense. A range change alone cannot predict a hit."""
    if not visual["motion"]:
        return None, None
    moving = _blade_motion(visual)
    if visual["ttc_ms"] is not None:
        moving = max(.8, moving)
    strength = moving*visual["reliability"]
    if world is None:
        return strength, None
    nearest = world["near_distance"]
    if nearest is None:
        nearest = world["distance"]
    # Soft evidence only. No fixed-radius veto and no fictitious 3D blade location.
    proximity = 1./(1.+(nearest/2.6)**3)
    advance = clip((world["closing"] or 0.)/6., 0., 1.)
    return strength, strength*(.25+.75*proximity)*(1+.35*advance)


class Geometry:
    """One stream. Re-use the recorder's 240 Hz motion estimates, never poll twice."""

    def __init__(self, *, follow_lock=True):
        self.tracker = WeaponTracker(follow_lock=follow_lock)
        self.previous = self.used_tick = self.target_ns = self.track = None

    def observe(self, stamp, bgr, recent):
        now = source_time_ns(stamp)
        index = stamp["frame"]
        prev = self.previous
        if prev and (now <= prev["source_ns"] or index <= prev["frame"]):
            raise ValueError("画面时间和帧号必须递增")
        continuous = connected(prev, stamp) and now-prev["source_ns"] <= GAP_NS
        self.previous = stamp
        if not continuous:
            self.tracker.reset()
            self.target_ns = self.track = None
        status, sample = past_sample(stamp, recent, self.used_tick)
        world = None
        if sample is not None:
            self.used_tick = (sample["run_id"], sample["episode"], sample["state_tick"])
            world = _world(stamp, sample)
        # Never let a duplicate or a stalled capture count as fresh motion.
        if status in ("duplicate_image", "stale_frame", "slow_capture", "before_track"):
            self.tracker.reset()
            self.track = self.target_ns = None
            visual = None
            strength = combined = None
            stable = False
        else:
            visual = self.tracker.observe(now, bgr)
            ttc = visual["ttc_ms"]
            target = now + round(ttc*1e6) if ttc is not None else None
            stable = (target is not None and self.target_ns is not None and self.target_ns >= now
                      and visual["track"] == self.track and abs(target-self.target_ns) <= GAP_NS)
            self.track, self.target_ns = visual["track"], target
            strength, combined = _threat(visual, world)
        return dict(frame=index, source_ns=now, continuous=continuous, pairing=status, world=world,
                    visual=visual, target_ns=self.target_ns, stable=stable,
                    visual_threat=strength, combined_threat=combined)

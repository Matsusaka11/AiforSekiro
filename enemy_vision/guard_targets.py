"""Post-fight labels only. Do not present future states to the predictor."""
import numpy as np

from .credit_timing import MAX_GAP_NS
from .guard_forecast import BINS, BIN_NS, HORIZON
from .recording import identity
from .weapon_guard import RELEASE_NS

MAXIMA = ("wolf_max_hp", "enemy_max_hp", "wolf_max_posture", "enemy_max_posture")


def _link(a, b, observed):
    if (identity(a) != identity(b) or not 0 < b["sample_ns"] - a["sample_ns"] <= MAX_GAP_NS
            or any(a.get(k) != b.get(k) for k in MAXIMA)
            or any((a.get(k) or 0) <= 1 or not 0 < (b.get(k) or 0) <= a[k]
                   for k in ("wolf_hp", "enemy_hp"))
            or a.get("wolf_posture") is None or b.get("wolf_posture") is None):
        return False
    # A drop that could not be identified reliably must never count as clear time.
    if b["sample_ns"] not in observed and (b["wolf_hp"] < a["wolf_hp"]
                                         or b["wolf_posture"] < a["wolf_posture"]):
        return False
    return True


def targets(data, states):
    """-1 = unobserved, 0 = observed clear, 1 = first HP loss, 2 = first posture-only change.

    Count complete bins before the first interval. A boundary-straddling change,
    a refill, a discontinuity or the end of recording censors the remaining bins.
    """
    t = data["times"]
    events = data["events"]
    seen = {e["end_ns"] for e in events}
    stamps = np.asarray([s["sample_ns"] for s in states], np.int64)
    if (not len(stamps) or np.any(np.diff(stamps) <= 0) or not len(t) or np.any(np.diff(t)<=0)
            or any(s["sample_start_ns"]>s["sample_ns"] or s["sample_end_ns"]!=s["sample_ns"]
                   for s in states)):
        raise ValueError("缺少可核对的连续状态时间线。")
    if (any(e["kind"] not in ("hp_drop","posture_only") or e["start_ns"]>e["end_ns"] for e in events)
            or any(a["end_ns"]>=b["end_ns"] for a,b in zip(events,events[1:]))):
        raise ValueError("交锋的类型或时间顺序不正确。")
    cuts = np.asarray([True]+[not _link(a,b,seen) for a,b in zip(states,states[1:])])
    last = np.r_[np.flatnonzero(cuts)[1:]-1,len(states)-1][cuts.cumsum()-1]
    before = stamps.searchsorted(t,side="right")-1
    source = before.clip(min=0)
    aligned = np.array([identity(f)==identity(states[i]) for f,i in zip(data["rows"],source,strict=True)])
    valid = (before>=0) & aligned & data["valid"] & (t-stamps[source]<=MAX_GAP_NS)
    until = np.where(valid, stamps[last[source]], t-1)
    far = int(max(stamps[-1], t[-1])) + HORIZON + 1
    starts = np.asarray([e["start_ns"] for e in events]+[far], np.int64)
    ends = np.asarray([e["end_ns"] for e in events]+[far], np.int64)
    kinds = np.asarray([1 if e["kind"]=="hp_drop" else 2 for e in events]+[-1], np.int8)
    i = ends.searchsorted(t)
    a, b = starts[i], ends[i]
    confirmed = (a>=t) & (b<=until)
    labels = np.full((len(t),BINS),-1,np.int8)
    edges = np.arange(1,BINS+1,dtype=np.int64)*BIN_NS
    labels[t[:,None]+edges <= np.minimum(until,a)[:,None]] = 0
    col = (a-t)//BIN_NS
    hit = confirmed & (col<BINS) & (col==(b-t)//BIN_NS)
    labels[hit,col[hit]] = kinds[i[hit]]
    # The auxiliary scalar task uses the recorded decision clock, not a bin midpoint.
    dispatch = data["dispatch"]
    end = dispatch+RELEASE_NS
    clear = (dispatch>=t) & (end<=np.minimum(until,a))
    covered = confirmed & (dispatch>=t) & (dispatch<a) & (end>b)
    return labels, clear | covered

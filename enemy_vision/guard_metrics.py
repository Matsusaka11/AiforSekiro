"""Match single-model guard suggestions to measured exchange intervals."""
from collections import Counter

import numpy as np

from .guard_control import MS
from .recording import identity
from .weapon_guard import RELEASE_NS


def scoring_windows(data, dispatch):
    """A pulse counts at most once, before both endpoints of a reference.

    Use actual decision stamps and the 180 ms hold. A missing decision
    is represented by -1. This timing proxy
    makes no prediction about game acceptance or the success of a guard.
    """
    times = data["times"]
    previous = {}
    windows = []
    for e in data["events"]:
        key = tuple(e["track"])
        start, end = e["start_ns"], e["end_ns"]
        lower = max(previous.get(key, -1) + 1, end - RELEASE_NS + 1)
        previous[key] = end
        lo, hi = np.searchsorted(times, [lower-50*MS, start])
        choices = []
        for i in range(lo, hi):
            r = data["rows"][i]
            if (identity(r) == key and data["valid"][i] and lower <= dispatch[i] < start
                    and r["capture_end_ns"] <= dispatch[i] and 0 <= dispatch[i]-times[i] <= 50*MS):
                choices.append(i)
        windows.append(np.asarray(choices, dtype=int))
    return windows


def evaluate(data, bits, *, windows=None, details=False):
    selected = data["eligible"] if windows is None else windows
    taken, hits, refs = set(), Counter(), Counter()
    pairs = []
    for j, (e, candidates) in enumerate(zip(data["events"], selected, strict=True), 1):
        refs[e["kind"]] += 1
        ix = next((i for i in candidates if bits[i] and i not in taken), None)
        if ix is not None:
            taken.add(ix)
            hits[e["kind"]] += 1
        if details:
            pairs.append(dict(event=j, kind=e["kind"], segment=e["track"][1],
                              frame=data["rows"][ix]["frame"] if ix is not None else None))
    count = int(bits.sum())
    return dict(run=data["name"], suggestions=count, references=sum(refs.values()), matched=len(taken),
                hp=hits["hp_drop"], hp_total=refs["hp_drop"], posture=hits["posture_only"],
                posture_total=refs["posture_only"], unmatched=count-len(taken),
                observed_seconds=round(data["observed_seconds"], 3),
                unmatched_per_min=round((count-len(taken))*60/data["observed_seconds"], 3),
                **({"events":pairs} if details else {}))

"""Post-fight opportunity audit, separate from the existing 300 ms press follow-up."""

from collections import Counter, defaultdict

from .guard_control import MS
from .practice import transition
from .recording import identity


WINDOW_NS = 200 * MS


def boundaries(states):
    """The original files cannot attest to continued focus between two polls."""
    result = []
    for a, b in zip(states, states[1:]):
        if identity(a) == identity(b):
            continue
        result.append(dict(before=a["segment"], after=b["segment"], sample_ns=b["sample_ns"],
                           kind=transition(a, b), gap_ms=round((b["sample_ns"]-a["sample_ns"])/MS, 3),
                           ticks=b["state_tick"]-a["state_tick"],
                           wolf_hp=[a["wolf_hp"], b["wolf_hp"]], enemy_hp=[a["enemy_hp"], b["enemy_hp"]]))
    return result


def opportunities(frames, actions, events, *, replay, toggle):
    """Score decision/sent times, never earlier source times for a live action.

    Require the *whole* reference interval to lie within 200 ms. End the
    lookback at the previous change so a single pulse earns no double credit.
    Authorization refers only to sampled decisions, not an input guarantee.
    """
    lookup = {f["frame"]:identity(f) for f in frames}
    per_track = defaultdict(list)
    for a in actions:
        if a["kind"] != "decision":
            continue
        when = a["source_ns"] if replay else a["decision_ns"]
        per_track[lookup[a["frame"]]].append((when, a))
    previous = {}
    result = []
    for e in events:
        key = tuple(e["track"])
        start, end = e["start_ns"], e["end_ns"]
        last = previous.get(key, -1)
        if start > end or end <= last:
            raise ValueError("同一段内的状态变化必须按时间排列。")
        previous[key] = end
        low = max(end-WINDOW_NS, last+1)
        seen = [(t, a) for t, a in per_track[key] if low <= t < start]
        status = "unobserved"
        if seen:
            armed = {a.get("armed") for _, a in seen}
            if not toggle or replay or None in armed:
                status = "unmeasured"
            elif armed == {True}:
                status = "armed"
            elif armed == {False}:
                status = "paused"
            else:
                status = "mixed"
        suggestions = [(t, a) for t, a in seen if a.get("student_suggest")]
        # Sending can finish on the other side of the reference interval or
        # within the horizon even when the original decision was earlier.
        presses = []
        for t, a in per_track[key]:
            if a["request"] != "press" or a["result"] not in ("sent", "simulated"):
                continue
            at = t if replay else a["send_end_ns"]
            if low <= at < start:
                presses.append(a["seq"])
        result.append(dict(event=e["event"], kind=e["kind"], segment=key[1],
                           start_ns=start, end_ns=end, observation=status, decisions=len(seen),
                           start_frame=seen[0][1]["frame"] if seen else None,
                           last_frame=seen[-1][1]["frame"] if seen else None,
                           max_score=max((a["student_score"] for _,a in seen
                                          if a.get("student_score") is not None), default=None),
                           suggestions=[dict(frame=a["frame"], seq=a["seq"], result=a["result"],
                                             reason=a.get("reason"), authorization_reason=a.get("authorization_reason"),
                                             lead_ms=[round((start-t)/MS,3), round((end-t)/MS,3)])
                                        for t,a in suggestions], presses=presses))
    counts = []
    groups = sorted({(e["kind"], e["observation"]) for e in result})
    for kind, status in groups:
        rows = [e for e in result if e["kind"] == kind and e["observation"] == status]
        counts.append(dict(kind=kind, observation=status, references=len(rows),
                           with_suggestion=sum(bool(e["suggestions"]) for e in rows),
                           with_press=sum(bool(e["presses"]) for e in rows),
                           with_blocked_suggestion=sum(any(a["result"] == "blocked" for a in e["suggestions"])
                                                       for e in rows)))
    stats = dict(horizon_ms=WINDOW_NS//MS, clock="source" if replay else "decision_and_send_end",
                 references=len(result), by_observation=counts,
                 with_suggestion=sum(bool(e["suggestions"]) for e in result),
                 with_press=sum(bool(e["presses"]) for e in result),
                 blocked_by_transition=dict(Counter(a.get("authorization_reason") or a.get("reason") or "unknown"
                                                    for a in actions if a.get("student_suggest")
                                                    and a["result"] == "blocked")))
    return result, stats

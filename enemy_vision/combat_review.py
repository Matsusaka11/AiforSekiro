"""Join already recorded suggestions to button pairs and later observations."""

from collections import Counter, defaultdict

from .guard_control import MS
from .guard_latency import distribution
from .recording import identity, references

OBSERVE_NS = 300 * MS


def _validate(frames, states, actions, *, replay, toggle):
    samples = {s["sample_ns"]:identity(s) for s in states}
    for a in actions:
        if a["result"] == "failed" or replay and a["result"] == "sent":
            raise ValueError("操作发送失败或回放混入真实指令。")
        if a["kind"] != "decision":
            continue
        f = frames[a["frame"]]
        sample = a["position_sample_ns"]
        if sample is not None and (sample > min(f["capture_start_ns"], f["source_ns"]) or
                                   samples.get(sample) != identity(f)):
            raise ValueError("学生使用了后续、缺失或其他战斗片段的坐标。")
        if a["student_suggest"] and (a["student_score"] is None or a["student_score"] < a["student_cutoff"]):
            raise ValueError("学生建议与模型分数不一致。")
        if a["request"] == "press":
            if not a["student_suggest"]:
                raise ValueError("找不到按下防御对应的学生建议。")
            if toggle and a["result"] == "sent" and a.get("armed") is not True:
                raise ValueError("持续防御在未授权时发出了按键。")


def feedback(frames, states, actions, *, replay, toggle=False, refill_hold=()):
    """Requires guard_report.audit first. Never assign one change to two presses."""
    lookup = {f["frame"]:f for f in frames}
    _validate(lookup, states, actions, replay=replay, toggle=toggle)
    events = [dict(e, event=i, trial_seq=None) for i,e in enumerate(references(states), 1)]
    edges = [a for a in actions if a["result"] in ("simulated", "sent")]
    if len(edges) % 2 or any(a["request"] != ("release" if i % 2 else "press")
                              for i,a in enumerate(edges)):
        raise ValueError("持续防御存在未配对的按下或松开。")
    ends = {}
    for s in states:
        ends[identity(s)] = s["sample_ns"]
    def anchor(a):
        return a["source_ns"] if replay else a["send_end_ns"]
    pairs = edges[::2]
    trials = {}
    for i, (press, release) in enumerate(zip(pairs, edges[1::2], strict=True)):
        key = identity(lookup[press["frame"]])
        at = anchor(press)
        stop = at + OBSERVE_NS
        if i+1 < len(pairs) and identity(lookup[pairs[i+1]["frame"]]) == key:
            stop = min(stop, anchor(pairs[i+1]))
        found = []
        for e in events:
            if (press.get("rise_hit_ns") is None and press["frame"] not in refill_hold and e["track"] == key
                    and at <= e["start_ns"] and e["end_ns"] < stop):
                if e["trial_seq"] is not None:
                    raise ValueError("一次状态变化被多次归因。")
                e["trial_seq"] = press["seq"]
                found.append(dict(event=e["event"], kind=e["kind"],
                                  start_ms=round((e["start_ns"]-at)/MS, 3),
                                  end_ms=round((e["end_ns"]-at)/MS, 3)))
        trials[press["seq"]] = dict(
            status=press["result"], release_seq=release["seq"], release_frame=release["frame"],
            release_kind=release["kind"], release_reason=release["reason"],
            press_sent_ns=at if press["result"] == "sent" else None,
            release_sent_ns=release["send_end_ns"] if release["result"] == "sent" else None,
            hold_ms=None if replay else round((release["send_end_ns"]-at)/MS, 3),
            anchor_ns=at, window_end_ns=stop, reaches_window_end=ends.get(key, -1) >= stop,
            cut_by_next_press=stop < at + OBSERVE_NS, observations=found)
    rows = []
    for a in actions:
        if not a.get("student_suggest"):
            continue
        pair = trials.get(a["seq"])
        if pair is None:
            pair = dict(status="blocked" if a["result"] == "blocked" else "busy",
                        observations=[], press_sent_ns=None, release_sent_ns=None)
        rows.append(dict(seq=a["seq"], frame=a["frame"], source_ns=a["source_ns"],
                         segment=a["segment"], score=a["student_score"], reason=a["reason"],
                         position_sample_ns=a["position_sample_ns"], replay=replay,
                         defense_result="unknown", game_acceptance_ns=None, training_target=None,
                         **pair))
        if a.get("rise_hit_ns") is not None:
            rows[-1]["learning_exclusion"] = "knockdown"
        elif a["frame"] in refill_hold:
            rows[-1]["learning_exclusion"] = "heavy_refill"
    decisions = [a for a in actions if a["kind"] == "decision"]
    sent = [a for a in pairs if a["result"] == "sent"]
    covered = [e for e in events if e["trial_seq"] is not None]
    statuses = Counter(t["status"] for t in rows)
    return rows, events, dict(
        suggestions=len(rows), sent_presses=len(sent), simulated_presses=statuses["simulated"],
        blocked_suggestions=statuses["blocked"], busy_suggestions=statuses["busy"],
        safety_releases=dict(Counter(a["reason"] for a in actions if a["kind"] == "safety")),
        blocked_reasons=dict(Counter(a["reason"] for a in decisions if a["result"] == "blocked")),
        decisions=len(decisions), armed_decisions=sum(a.get("armed") is True for a in decisions),
        source_to_decision_ms=None if replay else distribution([a["decision_ns"]-a["source_ns"] for a in decisions]),
        source_to_press_ms=distribution([a["send_end_ns"]-a["source_ns"] for a in sent]),
        reference_kinds=dict(Counter(e["kind"] for e in events)),
        in_observation_windows=dict(Counter(e["kind"] for e in covered)),
        unmatched_events=len(events)-len(covered), observation_ms=OBSERVE_NS//MS,
        known_defense_results=0, training_targets=0)


def associate(motions, trials, events):
    """Record links only after all candidate boundaries have been fixed."""
    out = defaultdict(dict)
    for motion in motions:
        m = motion.info
        out[m["start"]] = dict(
            suggestions=[t for t in trials if t["segment"] == m["segment"]
                         and m["start"] <= t["frame"] < m["end"]],
            changes=[dict(event=e["event"], kind=e["kind"], start_ns=e["start_ns"],
                          end_ns=e["end_ns"], trial_seq=e["trial_seq"])
                     for e in events if tuple(e["track"][:4]) ==
                     (m["run_id"],m["segment"],m["episode"],m["target_id"])
                     and m["start_ns"] <= e["start_ns"] and e["end_ns"] < m["end_ns"]])
        if "swing" in m:
            result = out[m["start"]]
            observations = result["changes"]
            # Closely spaced samples may represent the same exchange. Keep
            # every raw event but count only well-separated bursts here.
            bursts = []
            for change in observations:
                if not bursts or change["end_ns"]-bursts[-1]["end_ns"] >= 80*MS:
                    bursts.append(change)
            status = ("no_observed_change" if not bursts else
                      bursts[0]["kind"] if len(bursts)==1 else "multiple")
            result["passage_check"] = dict(
                observation=status, count=len(bursts),
                delta_ms=(round((bursts[0]["end_ns"]-m["swing"]["passage_ns"])/MS, 3)
                          if len(bursts)==1 else None))
    return out

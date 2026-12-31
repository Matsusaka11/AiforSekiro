"""Describe the decisions actually changed by learning, holding each random draw fixed."""
from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy

from .exploration_learning import probabilities
from .exploration_policy import CALM_MS, COUNTERS, calm_weights, choice_at
from .guard_control import FRAME_LIMIT, MS
from .peril_memory import publish, record, decide
from . import approach_policy, motion_policy, battle_coach


def approach_summary(journal, actions, rows, *, rounds=()):
    """Measure silence from confirmed key intervals, including keys held across idle frames."""
    guards = {a["frame"]: a for a in actions if a["kind"] != "safety"}
    edges = [(a["send_end_ns"], "guard", a["request"] == "press") for a in actions if a["result"] == "sent"]
    edges.extend((q["end_ns"], q["key"], q["down"]) for q in journal
                 if q["kind"] == "key" and q["result"] == "sent")
    held, starts, ends = set(), [], []
    for t, key, down in sorted(edges):
        if down:
            if not held:
                starts.append(t)
            held.add(key)
        else:
            held.discard(key)
            if not held:
                ends.append(t)

    plans = [q for q in journal if q["kind"] == "plan"]
    far = [q for q in plans if q.get("context") == "approach" and q["result"] in ("sent", "idle")]
    long_gaps, gap, angle = [], 0, 0
    reasons = Counter()
    for i, p in enumerate(plans):
        g = guards[p["frame"]]
        nxt = plans[i+1] if i+1 < len(plans) else p
        start, end = p["source_ns"], nxt["source_ns"]
        j = bisect_right(ends, start)
        if (g["kind"] == "decision" and g.get("armed") and g["result"] == "wait"
                and not g["held_before"] and not g["held_after"] and p["result"] == "idle"
                and g.get("authorization") == p["authorization"] == nxt["authorization"]
                and p["segment"] == nxt["segment"] and 0 < end-start < FRAME_LIMIT
                and (j >= len(starts) or starts[j] >= end)):
            if not gap:
                first = i
            gap += end-start
            reasons["wait" if p.get("choice") == "wait" else p["state"]] += end-start
            if p["state"] == "view_angle":
                angle += end-start
        else:
            if gap >= 2000*MS:
                long_gaps.append(dict(start_frame=plans[first]["frame"],end_frame=p["frame"],
                                      middle_frame=plans[(first+i)//2]["frame"],seconds=round(gap/1.e9,3),
                                      state_seconds={k:round(v/1.e9,3) for k,v in reasons.most_common()}))
            reasons.clear()
            gap = 0
    result = dict(version=approach_policy.VERSION, angle_idle_s=round(angle/1.e9,3),
                  high_walks=sum(bool(p.get("high_approach")) and p["result"] == "sent" for p in far),
                  slope_walks=sum(bool(p.get("slope_approach")) and p["result"] == "sent" for p in far),
                  long_gaps=long_gaps, long_idle_s=round(sum(g["seconds"] for g in long_gaps),3))
    # The on-screen ramp is a controller rule. Count its effect with the
    # teacher's actual published prior, holding the random number fixed.
    if rounds:
        priors = {r["episode"]:r["probabilities"]["approach"] for r in rounds}
        episodes = {r["frame"]:r["episode"] for r in rows if r["context"] == "approach"}
        checked = [p for p in far if p["frame"] in episodes]
        result["ramp_checked"] = len(checked)
        result["ramp_changes"] = sum(choice_at(priors[episodes[p["frame"]]],p["roll"]) != p["choice"]
                                     for p in checked)
    for action in ("approach", "wait"):
        candidates = [q for q in rows if q["context"] == "approach" and q["action"] == action]
        result[action] = dict(attempts=sum(p.get("choice") == action for p in far),
                              scored=sum(q["exclusion"] is None for q in candidates),
                              exclusions=dict(Counter(q["exclusion"] for q in candidates if q["exclusion"])))
    return result


def draw_changes(journal, config, *, baseline=None, move_baseline=None, ordinary_baseline=None):
    opening = config.get("opening")
    if not opening or config.get("seed") is None:
        return None
    opening_perils = publish((config.get("teacher") or {}).get("initial_perils",{}))
    teacher = config.get("teacher") or {}
    opening_rules = None
    if "initial_motions" in teacher:
        opening_rules = motion_policy.publish(opening,teacher["initial"],teacher["initial_motions"],
                                              teacher.get("initial_phase_scores"))
    counts, changes, groups = Counter(), [], Counter()
    for p in journal:
        if p["kind"]!="plan" or not p.get("choice"):
            continue
        choice, group = p["choice"],p["context"]
        # WallGuide issues a deterministic move without sampling the policy.
        if (group == choice == "escape" and p.get("action") == "escape"
                and p.get("wall") and "roll" not in p and "probabilities" not in p):
            continue
        if "probabilities" not in p or "roll" not in p:
            raise ValueError("探索选择缺少概率或抽签值。")
        roll = p["roll"]
        if battle_coach.choose(p["probabilities"],roll,p.get("practice")) != choice:
            raise ValueError("探索抽签值与实际选择不一致。")
        if group not in opening:
            continue  # Protective steering is not sampled by the learned policy.
        weights = opening[group] if baseline is None else baseline[p["frame"]][group]
        if group == "approach" and config.get("approach_version") == approach_policy.VERSION:
            weights = approach_policy.distribution(weights, p.get("advance_ms"))
        if group == "near" and p.get("calm_ms", 0) >= CALM_MS:
            weights = calm_weights(weights)
        if p.get("peril"):
            rules = opening_perils if move_baseline is None else move_baseline[p["frame"]]
            _,weights = decide(p["peril"]["clip"],rules,weights)
        if p.get("strategy"):
            rules = opening_rules if ordinary_baseline is None else ordinary_baseline[p["frame"]]
            calm = group == "near" and p.get("calm_ms",0) >= CALM_MS
            weights, _ = motion_policy.decide(rules, group, calm, p["strategy"]["cue"], config["motion_model"])
        fixed = choice_at(weights,roll)
        counts[group] += 1
        if fixed == choice:
            continue
        before, after = weights[choice],p["probabilities"][choice]
        changes.append(dict(frame=p["frame"],context=group,fixed=fixed,actual=choice,
                            roll=roll,result=p["result"],actual_probability=after,
                            baseline_probability=before))
        groups[group] += 1
    return dict(total=sum(counts.values()),by_context=dict(counts),changed=len(changes),
                changed_by_context=dict(groups),changes=changes)


def reward_changes(journal, config, frames, rows):
    """Keep the pre-session evidence and the number of trials. Zero only new rewards.

    The policy weakens its opening preference as counts grow. Comparing only
    against fixed opening weights would conflate that schedule with feedback.
    This is an offline comparison of the logged decisions, never a new rollout.
    """
    teacher = config.get("teacher")
    if not teacher or not config.get("opening"):
        return None
    zero = deepcopy(teacher["initial"])
    zero_moves = deepcopy(teacher.get("initial_perils",{}))
    zero_ordinary = deepcopy(teacher.get("initial_motions"))
    zero_stages = deepcopy(teacher.get("initial_phase_scores"))
    ordinary_policies = {}
    move_policies = {}
    by_episode = defaultdict(list)
    for row in rows:
        if not row["exclusion"]:
            by_episode[row["episode"]].append(row)
    policies = {}
    n = 0
    for rnd in teacher["rounds"]:
        ep = rnd["episode"]
        if n != rnd["prior_trials"] or ep in policies:
            raise ValueError("无法核对此轮开始时已计分的尝试次数。")
        policies[ep] = probabilities(zero)
        move_policies[ep] = publish(zero_moves)
        if zero_ordinary is not None:
            ordinary_policies[ep] = motion_policy.publish(policies[ep], zero, zero_ordinary,zero_stages)
        for q in by_episode.pop(ep,()):
            if q.get("move_id"):
                record(zero_moves,q,zero=True)
            elif q.get("strategy",{}).get("cue"):
                motion_policy.record(zero_ordinary, q, zero=True)
                if zero_stages is not None:
                    motion_policy.record_stage(zero_stages,dict(q,reward=0.))
            else:
                zero[q["context"]][q["action"]][0] += 1
            n += 1
    if by_episode:
        raise ValueError("计分记录对应的轮次不存在。")
    baseline = {f["frame"]:policies[f["episode"]] for f in frames}
    move_baseline = {f["frame"]:move_policies[f["episode"]] for f in frames}
    ordinary_baseline = {f["frame"]:ordinary_policies[f["episode"]] for f in frames} if ordinary_policies else None
    return draw_changes(journal,config,baseline=baseline,move_baseline=move_baseline,
                        ordinary_baseline=ordinary_baseline)


def counter_counts(journal):
    seen,selected = set(),set()
    result = {g:dict(confirmed=0,choices=0,attacks=0,waits=0,thrusts=0,completed=0,
                     thrusts_completed=0) for g in COUNTERS}
    completed = {k["frame"] for k in journal if k["kind"]=="key" and k["result"]=="sent"
                 and k["key"]=="left" and not k["down"] and k["reason"]=="duration"}
    for p in journal:
        if p["kind"]!="plan":
            continue
        signal = p.get("counter")
        if signal and signal["phase"] in ("confirmed","ready"):
            key = (signal["context"],signal["anchor"])
            if key not in seen:
                seen.add(key)
                result[key[0]]["confirmed"] += 1
        g = p.get("context")
        if g not in COUNTERS:
            continue
        if (not signal or signal["context"]!=g or signal["phase"]!="ready"
                or signal["frame"]!=p["frame"] or (g,signal["anchor"]) in selected):
            raise ValueError("反击尝试缺少对应证据或重复使用了同一次交锋。")
        selected.add((g,signal["anchor"]))
        result[g]["choices"] += 1
        if p["result"]=="sent":
            result[g]["attacks"] += 1
            result[g]["thrusts"] += int(p["action"]=="thrust")
            if p["frame"] in completed:
                result[g]["completed"] += 1
                result[g]["thrusts_completed"] += int(p["action"]=="thrust")
        elif p["result"]=="idle" and p["choice"]=="wait":
            result[g]["waits"] += 1
    return result


def posture_before_flash(states,times,t,segment):
    """Post-battle cross-check only. Keep the sudden change separate from net reward."""
    peak = later = None
    end = t
    for j in range(bisect_right(times,t)-1,-1,-1):
        sample = states[j]
        if sample["segment"]!=segment or end-times[j]>25_000_000:
            break
        # A pending tick can be interleaved with valid ones on older runs.
        # As in RoundTeacher, compare only confirmed samples within 25 ms.
        if sample.get("coordinate_status")!="valid":
            continue
        if sample.get("enemy_posture") is None:
            break
        if later is not None:
            if times[j]>=end or any(sample.get(k)!=later.get(k)
                                    for k in ("episode","target_id","enemy_max_posture")):
                break
            drop = sample["enemy_posture"]-later["enemy_posture"]
            if drop>0 and (peak is None or peak["drop"]<drop):
                peak = dict(drop=drop,before_ms=round((t-end)/1.e6,2))
        if t-times[j]>=120_000_000:
            return peak or dict(drop=0,before_ms=None)
        later,end = sample,times[j]
    return peak


def pressure_counts(journal,states=None):
    """Separate the attacker's orange flare from Wolf's defensive window."""
    deflected,choices = [],[]
    times = [s["sample_ns"] for s in states] if states else []
    used = set()
    for p in journal:
        if p["kind"]!="plan":
            continue
        sig = p.get("pressure")
        if sig and sig["phase"]=="enemy_deflect":
            deflected.append(dict(attack=sig["anchor"],flash=sig["frame"],
                                  age_ms=round((sig["confirmed_ns"]-sig["receipt_ns"])/1.e6,2)))
            if times:
                deflected[-1]["posture_event"] = posture_before_flash(
                    states,times,sig["confirmed_ns"],p["segment"])
        if p.get("context")!="pressure":
            continue
        if (not sig or sig["phase"]!="ready" or sig["anchor"] in used
                or sig["frame"]!=p["frame"] or sig["ready_ns"]>p["source_ns"]):
            raise ValueError("同一刀重复触发追击或追击时间过早。")
        used.add(sig["anchor"])
        choices.append(dict(frame=p["frame"],anchor=sig["anchor"],choice=p["choice"],result=p["result"]))
    return dict(deflections=deflected,choices=choices,
                attacks=sum(p["result"]=="sent" and p["choice"]=="attack" for p in choices),
                waits=sum(p["result"]=="idle" and p["choice"]=="wait" for p in choices))

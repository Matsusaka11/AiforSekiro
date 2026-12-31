"""Post-fight evidence for sustained control and action-specific feedback.

Called only after receipt replay. The recorded draw and history are fixed.
Changing that decision in a real fight could change all later observations.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import pairwise

from . import motion_policy
from .exploration_policy import CALM_MS, calm_weights, changed_fraction, choice_at
from .guard_control import FRAME_LIMIT
from .peril_memory import publish, record
from .practice import MAX_REFILL_NS, REFILL, transition


def uninterrupted(frames, states, actions, journal):
    """Never glue authorizations, unexplained gaps or non-loop transitions together."""
    resets = set()
    for i,(a,b) in enumerate(pairwise(states)):
        if a["segment"] == b["segment"]:
            continue
        valid = a.get("coordinate_status") == "valid"
        if not valid and i and a.get("coordinate_status") == "pending":
            # A new tick can precede a coordinate write. In an offline duration
            # report accept it only if the last confirmed sample agrees.
            prev = states[i-1]
            valid = (prev.get("coordinate_status") == "valid"
                     and 0 < a["sample_ns"]-prev["sample_ns"] <= MAX_REFILL_NS
                     and all(prev[k] == a[k] for k in ("segment","target_id","wolf_hp","enemy_hp",
                                                       "wolf_xyz","enemy_xyz")))
        if valid and b.get("coordinate_status") == "valid" and transition(a,b) == REFILL:
            resets.add((a["segment"],b["segment"]))
    guards = {g["frame"]:g for g in actions if g["kind"] != "safety"}
    plans = [p for p in journal if p["kind"] == "plan"]
    spans = []
    previous = current = None
    for i,(f,p) in enumerate(zip(frames,plans,strict=True)):
        g = guards[f["frame"]]
        t = f["source_ns"]
        linked = bool(previous and previous["authorization"] == p["authorization"]
                      and 0 < t-previous["source_ns"] < FRAME_LIMIT)
        crossing = linked and previous["segment"] != p["segment"]
        verified = crossing and (previous["segment"],p["segment"]) in resets
        skipped = g["result"] == "blocked" or p["result"] == "blocked"
        # The reset can occur between capture and dispatch. The last frame of
        # the old track is then blocked and the following frame starts the new one.
        nxt = plans[i+1] if i+1 < len(plans) else None
        before_reset = (nxt and linked and p["authorization"] == nxt["authorization"]
                        and 0 < nxt["source_ns"]-t < FRAME_LIMIT
                        and (p["segment"],nxt["segment"]) in resets)
        if (not g.get("armed") or g.get("authorization") != p["authorization"]
                or g.get("timeline") != "live" or g.get("binding") != "right-mouse"
                or (skipped and not ((verified or before_reset) and g.get("reason") == REFILL
                                     and p.get("reason") == REFILL))):
            previous = current = None
            continue
        if not linked or (crossing and not verified):
            current = dict(authorization=p["authorization"], first_frame=f["frame"], start_ns=t,
                           refills=0, attacks=0, guards=0, max_gap_ms=0.)
            spans.append(current)
        else:
            current["refills"] += int(verified)
            current["max_gap_ms"] = max(current["max_gap_ms"],round((t-previous["source_ns"])/1.e6,4))
        current["attacks"] += int(p["result"] == "sent" and p.get("action") in ("attack","thrust"))
        current["guards"] += int(g["result"] == "sent" and g["request"] == "press")
        current.update(last_frame=f["frame"], end_ns=t, seconds=round((t-current["start_ns"])/1.e9,4))
        previous = p
    engaged = [s for s in spans if s["attacks"] and s["guards"] and s["refills"]]
    return dict(longest=max(engaged,key=lambda s:s["seconds"],default=None), spans=spans)


def _slot(row):
    cue = (row.get("strategy") or {}).get("cue")
    if cue:
        return row["context"],cue["label"]
    if row.get("move_id"):
        return row["context"],row["move_id"]


def _example(row):
    return dict(episode=row["episode"], frame=row["frame"], action=row["action"],
                start_ns=row["start_ns"], settled_ns=row.get("follow_until_ns",row["observed_until_ns"]),
                reward=row["reward"], wolf_loss=row["wolf_hp_loss"]+row.get("late_wolf_hp_loss",0),
                enemy_loss=row["enemy_hp_loss"]+row.get("late_enemy_hp_loss",0))


def _group_effects(effects, p, move, base, initial, stats, credit, keys, verified):
    """Attribute a policy change only, never the outcome of an unplayed choice."""
    ctx, pick, idx = p["context"], p["choice"], p["frame"]
    confirmed = bool(verified and credit and _slot(credit) == (ctx,move) and credit["action"] == pick
                     and ((p["result"] == "sent" and keys) or (p["result"] == "idle" and pick == "wait")))
    controls = motion_policy.score_controls(base, ctx, initial, stats)
    for name, odds in controls.items():
        row = effects.setdefault(name, dict(compared=0, affected=0, expected_changes=0.,
                                            changed=0, confirmed=0, examples=[]))
        delta = changed_fraction(odds, p["probabilities"])
        row["compared"] += 1
        row["affected"] += int(delta > 0)
        row["expected_changes"] += delta
        alternative = choice_at(odds, p["roll"])
        if alternative != pick:
            row["changed"] += 1
            row["confirmed"] += int(confirmed)
            row["examples"].append(dict(frame=idx, context=ctx, move=move, roll=p["roll"],
                                        alternative=alternative, choice=pick, confirmed=confirmed,
                                        before=odds[pick], after=p["probabilities"][pick],
                                        reward=credit["reward"] if confirmed else None))


def feedback(frames, journal, rows, teacher, *, verified):
    """Withdraw only this session's returns for the same move, preserving counts.

    With a fixed history all other labeled returns are irrelevant to this move.
    Keep the actual pooled distribution. No random exploration, first guess or
    excluded receipt can by itself produce an example of credited learning.
    """
    frame_table = {f["frame"]:f for f in frames}
    by_episode = defaultdict(list)
    credits = {}
    pairs = defaultdict(Counter)
    contexts = defaultdict(Counter)
    for q in rows:
        if q["exclusion"]:
            continue
        credits[q["frame"]] = q
        by_episode[q["episode"]].append(q)
        if q["context"] in motion_policy.CONTEXTS:
            contexts[q["context"]][q["action"]] += 1
        slot = _slot(q)
        if slot:
            pairs[slot][q["action"]] += 1
    plans = defaultdict(list)
    presses = defaultdict(list)
    for p in journal:
        if p["kind"] == "key":
            if p["down"] and p["result"] == "sent":
                presses[p["frame"]].append(p["key"])
        elif p.get("choice") and (p.get("peril") or p.get("strategy")):
            plans[frame_table[p["frame"]]["episode"]].append(p)
    history = defaultdict(list)
    zero_perils = deepcopy(teacher.get("initial_perils",{}))
    zero_moves = deepcopy(teacher.get("initial_motions",{}))
    current_moves = deepcopy(zero_moves)
    pooled = deepcopy(teacher["initial"])
    cases, observed, effects = [], Counter(), {}
    opening_support = motion_policy.group_support(zero_moves)
    for rnd in teacher["rounds"]:
        ep = rnd["episode"]
        zero_rules = publish(zero_perils)
        for p in plans.get(ep,()):
            idx, group = p["frame"],p["context"]
            cue = p.get("strategy",{}).get("cue")
            if "strategy" in p:
                observed["ordinary_decisions"] += 1
                observed["ordinary_recognized"] += int(bool(cue))
                stats = current_moves.get(group,{}).get(cue["label"]) if cue else None
                grouped = bool(cue and motion_policy.group_id(cue["label"]))
                base = rnd["probabilities"][group]
                if group == "near" and p.get("calm_ms",0) >= CALM_MS:
                    base = calm_weights(base)
                if grouped and stats:
                    label = cue["label"]
                    initial = teacher["initial_motions"].get(group,{}).get(label)
                    observed["group_prior"] += 1
                    observed["group_prior_graded"] += int(idx in credits)
                    observed["group_history"] += int(bool(initial))
                    observed["group_compared"] += int(sum(n > 0 for n, _ in stats.values()) >= 2)
                    # A separate within-fight intervention cannot be attributed
                    # to the group's frozen opening scores.
                    if not p.get("practice") and not p["strategy"].get("phase_weight"):
                        _group_effects(effects,p,label,base,initial,stats,credits.get(idx),
                                       presses[idx],verified and not teacher.get("frozen"))
                if p.get("practice") or p["strategy"].get("phase_weight"):
                    observed["additional_guidance"] += 1
                    continue
                if p["strategy"]["mode"] == "compare":
                    observed["comparison_draws"] += 1
                    plain,_ = motion_policy.distribution(base,group,stats or pooled[group],
                                                          named=bool(stats),compare=False,grouped=grouped)
                    if choice_at(plain,p["roll"]) != p["choice"]:
                        observed["comparison_changes"] += 1
                        observed["comparison_graded"] += int(idx in credits)
            move = cue["label"] if cue else p.get("peril",{}).get("match")
            if not move:
                continue
            past = history[group,move]
            if not past or teacher.get("frozen") or not verified:
                continue
            if cue:
                alt,_ = motion_policy.distribution(base, group, zero_moves[group][move],
                                                    named=True, grouped=grouped)
                evidence_frame = cue["frame"]
            else:
                alt = zero_rules[move]["probabilities"]
                samples = p["peril"]["clip"]["samples"]
                evidence_frame = max(s["frame"] for s in samples if s)
            if (evidence_frame > idx or any(q["settled_ns"] > p["source_ns"] for q in past)):
                raise ValueError("改选引用了决定之后才可用的证据。")
            alternative = choice_at(alt,p["roll"])
            if alternative == p["choice"]:
                continue
            observed["draw_changes"] += 1
            q = credits.get(idx)
            if (not q or _slot(q) != (group,move) or q["action"] != p["choice"]
                    or not ((p["result"] == "sent" and presses[idx])
                            or (p["result"] == "idle" and q["action"] == "wait"))):
                observed["unconfirmed"] += 1
                continue
            cases.append(dict(context=group, move=move, kind="ordinary" if cue else "peril",
                              last_seen_frame=evidence_frame, decision_frame=idx,
                              decision_ns=p["decision_ns"], keys=presses[idx], roll=p["roll"],
                              without_scores=alternative, baseline_probability=alt[p["choice"]],
                              actual_probability=p["probabilities"][p["choice"]],
                              prior_trials=len(past), prior=past[-3:], current=_example(q)))
        for q in by_episode.get(ep,()):
            slot = _slot(q)
            if slot:
                history[slot].append(_example(q))
                if q.get("move_id"):
                    record(zero_perils,q,zero=True)
                else:
                    motion_policy.record(zero_moves,q,zero=True)
                    if not teacher.get("frozen"):
                        motion_policy.record(current_moves,q)
            elif q["context"] in motion_policy.CONTEXTS and not teacher.get("frozen"):
                pooled[q["context"]][q["action"]][0] += 1
    closing_support = motion_policy.group_support(current_moves)
    return dict(verified=bool(verified), frozen=bool(teacher.get("frozen")), group_effects=effects,
                group_support=dict(opening=opening_support, closing=closing_support),
                counts=dict(observed), confirmed=len(cases), examples=cases,
                comparable=sum(len(c)>1 for c in pairs.values()),
                groups=[dict(context=g,move=m,actions=dict(c)) for (g,m),c in pairs.items()],
                offensive_actions={k:dict(v) for k,v in contexts.items()})

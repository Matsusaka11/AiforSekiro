"""Round policies plus bounded practice learned from closed in-fight trials."""
from collections import Counter
from copy import deepcopy
from math import exp, hypot, isfinite

from .arena import TARGET, margins
from .battle_coach import Coach
from .encounters import same_boss
from .exploration_policy import (CALM_MS, COUNTERS, FLOOR, HIGH_INTENT, OPENING, APPROACH_WINDOW_MS,
                                 ORDINARY_WINDOW_MS, RIPOSTE_FLOOR, checked_weights)
from .guard_control import FRAME_LIMIT, MS
from . import approach_policy, credit_timing, knockdown, motion_policy
from .peril_memory import Catalog, publish, record
from .pressure import CONTACT_MIN_MS, CONTACT_MAX_MS
from .position_pairs import TOLERANCE_NS
from .recording import identity


LEGACY_VERSION = "genichiro-exploration-1"
PREVIOUS_VERSION = "genichiro-exploration-2"
RIPOSTE_VERSION = "genichiro-exploration-3"
VERSION = "genichiro-exploration-4"
SCORING_VERSION = "combat-outcomes-1"
WINDOW_MS = {"near": ORDINARY_WINDOW_MS, "approach": APPROACH_WINDOW_MS, "peril_close": 500, "peril_far": 500,
             "after_deflect": 600, "after_mikiri": 800, "pressure":ORDINARY_WINDOW_MS}
FOLLOW_MS = 1500
LATE_WEIGHT = .30
PRIOR_COUNT = 6
STRENGTH = 5.


def empty_totals():
    return {key:{a:[0, 0.] for a in choices} for key, choices in OPENING.items()}


def prior_power(counts):
    """Give the opening half as much influence per six further trials of each action."""
    return .5 ** (max(0, min(counts)-PRIOR_COUNT)/PRIOR_COUNT)


def probabilities(totals):
    """Shrink sparse mean returns toward zero. Keep mass on every legal choice."""
    options = OPENING
    if totals.keys() != options.keys():
        raise ValueError("探索经验的场景不完整。")
    out = {}
    for group, prior in options.items():
        if totals[group].keys() != prior.keys():
            raise ValueError("探索经验的动作不完整。")
        scores = {}
        for name in prior:
            n, total = totals[group][name]
            if type(n) is not int or n < 0 or not isfinite(total) or abs(total) > n+1.e-8:
                raise ValueError("探索经验的计数或收益无效。")
            # Confirmed counter opportunities are scarce. Adapt those two
            # decisions faster without changing the ordinary exploration arms.
            scores[name] = total/((2 if group in COUNTERS else PRIOR_COUNT)+n)
        # Without this decay, a useful alternative could never overcome a large
        # initial preference, even after thousands of informative trials.
        power = prior_power(pair[0] for pair in totals[group].values())
        floor = RIPOSTE_FLOOR if group in HIGH_INTENT else FLOOR
        odds = {name:(opening-floor)**power * exp(STRENGTH*scores[name])
                for name, opening in prior.items()}
        scale = (1.-len(odds)*floor)/sum(odds.values())
        out[group] = {name:floor+scale*value for name,value in odds.items()}
    return checked_weights(out)


def _limit(x):
    return max(-1., min(1., x))


def _distance(s):
    x, _, z = s["wolf_xyz"]
    ex, _, ez = s["enemy_xyz"]
    return hypot(ex-x, ez-z)


def reward(group, first, last, lost_fraction):
    """Weak rewards in [-1,1]. No assumed hit, deflect, dodge, or skill recognition."""
    hp = max(0, first["enemy_hp"] - last["enemy_hp"])
    own = max(0, first["wolf_hp"] - last["wolf_hp"])
    post = 0
    if (first.get("enemy_posture") is not None and last.get("enemy_posture") is not None
            and first.get("enemy_max_posture") and first["enemy_max_posture"] == last.get("enemy_max_posture")):
        post = max(0, first["enemy_posture"] - last["enemy_posture"])
    before, after = _distance(first), _distance(last)
    progress = max(0., before-1.8)-max(0., after-1.8)
    x, _, z = last["wolf_xyz"]
    terms = dict(damage=.8*_limit(hp/(.02*first["enemy_max_hp"])),
                 posture=.3*_limit(post/(.03*(first.get("enemy_max_posture") or 1))),
                 injury=-_limit(own/(.25*first["wolf_max_hp"])),
                 reach=0.,
                 view=-.1*lost_fraction,
                 wall=-.15 if group=="approach" and last.get("target_id",TARGET)==TARGET
                 and min(margins(x,z)) < 1.25 else 0.)
    # The loop resets at 1 HP. The last small HP loss is not a cheap failure.
    terminal = bool(own and last["wolf_hp"] <= 1)
    score = -1. if terminal else _limit(sum(terms.values()))
    result = dict(reward=round(score,6), terms={k:round(v,6) for k,v in terms.items()},
                  wolf_hp_loss=own, enemy_hp_loss=hp, enemy_posture_drop=post,
                  distance_gain=round(progress,4), terminal=terminal)
    # Measured separation includes the opponent's movement. It is neither
    # an issued command nor evidence that the chosen response was useful.
    result.update(scoring=SCORING_VERSION, distance_before=round(before,4),
                  distance_after=round(after,4))
    return result


def combat_return(row):
    """Read an old receipt under today's scoring without changing the stored evidence."""
    terms = row.get("terms", {})
    if row["context"] != "approach" or not terms.get("reach"):
        return row["reward"]
    if row.get("terminal"):
        return -1.
    # Rebuild before clipping. Removing reach from a saturated total would
    # undo some of the injury. Keep only the recorded delayed correction.
    short = round(_limit(sum(v for name,v in terms.items() if name != "reach")),6)
    return round(_limit(short + row.get("late_adjustment",0.)),6)


def previous_strike(entry, before, sample):
    """The older receipt can explain an impact too early for this follow-up."""
    previous = entry.get("previous_receipt_ns")
    t = sample["sample_ns"]
    if (previous is None or not 0 < t-entry["start_ns"] < CONTACT_MIN_MS*MS
            or not CONTACT_MIN_MS*MS <= t-previous <= CONTACT_MAX_MS*MS):
        return None
    old, new = before.get("enemy_posture"), sample.get("enemy_posture")
    drop = max(0,old-new) if old is not None and new is not None else 0
    loss = before["enemy_hp"]-sample["enemy_hp"]
    if drop or loss > 0:
        return dict(overlap_ns=t, overlap_posture=drop, overlap_hp=loss)
    return None


def observe_late_posture(trial, before, sample):
    """Track one delayed, sustained enemy-posture loss on an otherwise unscored riposte.

    It is a weak pressure signal only. A later HP event takes priority when
    the teacher closes this attempt. No action ID or game-specific label is used.
    """
    row = trial["entry"]
    now = sample["sample_ns"]
    if (row["context"] != "after_deflect" or "strategy" not in row
            or row["short_reward"] or any(row["terms"].values())
            or now > row["start_ns"]+CONTACT_MAX_MS*MS
            or "pressure_proof" in trial or trial.get("pressure_invalid")):
        return
    limit = sample.get("enemy_max_posture")
    old, new = before.get("enemy_posture"), sample.get("enemy_posture")
    tick, previous_tick = sample.get("state_tick"), before.get("state_tick")
    if (not limit or limit != before.get("enemy_max_posture")
            or None in (old,new,tick,previous_tick,before.get("wolf_posture"),sample.get("wolf_posture"))
            or not (0 <= old <= limit and 0 <= new <= limit)
            or sample["wolf_posture"] < before["wolf_posture"] or tick < previous_tick
            or not 0 < now-before["sample_ns"] <= 25*MS):
        trial["pressure_invalid"] = True
        return
    pending = trial.get("pressure_pending")
    if pending:
        # Discard a transient loss or a second impact. Normal recovery is fine.
        if (now-pending["sample_ns"] > FRAME_LIMIT or old-new >= .01*limit
                or pending["before"]-new < .5*pending["drop"]):
            trial["pressure_invalid"] = True
        elif tick > pending["tick"]:
            trial["pressure_proof"] = dict(pending, confirmed_ns=now, confirmed_tick=tick,
                                           confirmed_value=new)
    elif old-new >= .01*limit:
        trial["pressure_pending"] = dict(sample_ns=now, tick=tick, before=old,
                                         drop=old-new, maximum=limit)


def delayed_pressure(trial, reason):
    """Same 30% follow-up discount as delayed damage, with no double payment."""
    proof = trial.get("pressure_proof")
    if not proof or reason not in ("another_input","horizon"):
        return None
    pressure = .3 * min(1., proof["drop"]/(.03*proof["maximum"]))
    return dict(proof, adjustment=round(LATE_WEIGHT*pressure,6))


class RoundTeacher:
    """Score only finalized, authorized attempts. No files, model inference or locks here.

    The writer calls begin before a decision, then observe after releasing the input
    lock. A sample later than both clocks' cutoff never enters the rolling evaluator.
    """
    def __init__(self, totals=None, *, keep_rows=False, perils=None, motions=None, grouped=False,
                 target=TARGET, attribute_hits=True, coaching=False, stages=None):
        self.target = target
        self.totals = deepcopy(totals) if totals is not None else empty_totals()
        self.scoring = SCORING_VERSION
        self.hits = credit_timing.HitHistory() if attribute_hits else None
        self.protect_refills = False
        self.active_approach = False
        self.refill_segment = self.refill_hit = None
        self.initial = deepcopy(self.totals)
        self.weights = probabilities(self.totals)
        self.episode = self.pending = None
        self.rows = [] if keep_rows else None
        self.counts = Counter()
        self.rounds = []
        self.initial_perils = Catalog(deepcopy(dict(perils or {})))
        self.perils = deepcopy(self.initial_perils)
        self.peril_rules = {}
        self.initial_motions = deepcopy(motions)
        self.motions = deepcopy(motions)
        self.initial_stages = deepcopy(stages)
        self.stages = deepcopy(stages)
        self.motion_rules = None
        self.grouped = grouped
        self.coach = Coach() if coaching else None
        self.practice = {}

    def begin(self, episode):
        if episode != self.episode:
            if self.episode is not None and episode <= self.episode:
                raise ValueError("探索轮次倒退。")
            self._finish("episode_end")
            self.episode = episode
            self.weights = probabilities(self.totals)
            self.peril_rules = publish(self.perils)
            if self.motions is not None:
                self.motion_rules = motion_policy.publish(self.weights, self.totals, self.motions, self.stages)
            self.rounds.append(dict(episode=episode, prior_trials=self.counts["scored"],
                                    probabilities=self.weights))
        return self.weights

    def prepare(self, frame, recent, guard):
        """Settle a last same-track reading before publishing the next round.

        A one-HP state can start and finish between two consecutive pictures.
        Never use the restored HP or any other sample of the new track.
        """
        if self.coach:
            self.practice = self.coach.prepare(frame,guard)
        trial = self.pending
        if (trial and frame["episode"] != self.episode
                and 0 < frame["source_ns"]-trial["previous"] < FRAME_LIMIT
                and guard.get("authorization") == trial["authorization"]
                and guard.get("armed") is True and guard["result"] != "blocked"):
            cutoff = min(frame["source_ns"],frame["capture_start_ns"])
            self._read(recent, cutoff, None, boundary=True)
        return self.begin(frame["episode"])

    def _finish(self, reason=None):
        trial, self.pending = self.pending, None
        if not trial:
            return
        entry = trial["entry"]
        if "short" in trial:
            # One decision has one entry. Stop at the next choice, interruption,
            # first subsequent HP change or time limit. Never count it twice.
            first, last = trial["short"], trial["last"]
            entry.update(follow_until_ns=last["sample_ns"], follow_end=reason)
            proof = delayed_pressure(trial, reason) if self.grouped else None
            if reason == "hp_change":
                change = reward(entry["context"],first,last,0.)
                delta = -1. if change["terminal"] else (
                    change["terms"]["damage"] + change["terms"]["injury"])
                score = round(_limit(entry["short_reward"]+LATE_WEIGHT*delta),6)
                added = round(score-entry["short_reward"],6)
                entry.update(late_adjustment=added, reward=score,
                             late_wolf_hp_loss=change["wolf_hp_loss"],
                             late_enemy_hp_loss=change["enemy_hp_loss"],
                             late_terminal=change["terminal"])
            elif proof:
                added = proof["adjustment"]
                entry.update(late_posture=proof, late_adjustment=added, reward=added)
                self.counts["late_posture"] += 1
            else:
                if self.coach:
                    self.coach.settle(trial,reason)
                return
            if entry.get("move_id"):
                s = self.perils[entry["move_id"]]["scores"][entry["action"]]
                s["sum"] = round(s["sum"]+added,6)
            elif entry.get("strategy", {}).get("cue"):
                motion_policy.record(self.motions, entry, adjustment=added)
                if self.stages is not None:
                    motion_policy.record_stage(self.stages,entry,adjustment=added)
            else:
                self.totals[entry["context"]][entry["action"]][1] += added
            self.counts["late_adjusted"] += 1
            if self.coach:
                self.coach.settle(trial,reason)
            return
        if reason is None:
            if ("approach_interruption" in entry and not entry.get("contact_before_stop")
                    and trial["last"]["wolf_hp"] > 1):
                reason = "unstable_approach"
            elif (trial["release"] != "duration" and not entry.get("contact_before_stop")
                  and (trial["last"]["wolf_hp"] > 1 or "peril" in entry)):
                reason = "cut_short"
            elif entry.get("peril",{}).get("status") in ("insufficient","ambiguous"):
                reason = "unreliable_move"
            else:
                outcome = reward(entry["context"], trial["first"], trial["last"],
                                 trial["lost"]/max(1,trial["seen"]))
                entry["observed_until_ns"] = trial["last"]["sample_ns"]
                if entry.get("injury_timing"):
                    # Keep the measurement for audit. No zero, denominator, or follow-up
                    # goes into the ordinary policy for an ambiguous choice.
                    entry["raw_outcome"] = outcome
                    reason = entry["injury_timing"]["reason"]
                else:
                    entry.update(outcome, short_reward=outcome["reward"], late_adjustment=0.)
                    if "peril" in entry:
                        # A recognized peril updates only its own template.
                        move = record(self.perils,entry)
                        if move:
                            entry["move_id"] = move
                        else:
                            reason = "unreliable_move"
                    elif entry.get("strategy", {}).get("cue"):
                        motion_policy.record(self.motions, entry)
                        if self.stages is not None:
                            motion_policy.record_stage(self.stages,entry)
                    else:
                        pair = self.totals[entry["context"]][entry["action"]]
                        pair[0] += 1
                        pair[1] += entry["reward"]
                if (reason is None and not entry.get("contact_before_stop")
                        and min(trial["last"]["wolf_hp"], trial["last"]["enemy_hp"]) > 1):
                    trial["short"] = trial["last"]
                    self.pending = trial
        if self.coach and reason is None and "short" not in trial:
            self.coach.settle(trial,reason)
        self.counts[reason or "scored"] += 1
        if self.rows is not None:
            entry["exclusion"] = reason
            self.rows.append(entry)

    def _advance(self, frame, recent, guard, p, keys):
        trial = self.pending
        if not trial:
            return
        entry = trial["entry"]
        cutoff = min(frame["source_ns"], frame["capture_start_ns"])
        if (identity(frame) != trial["track"] or p["authorization"] != trial["authorization"]
                or not 0 < frame["source_ns"]-trial["previous"] < FRAME_LIMIT
                or p["result"] == "blocked" or guard["result"] == "blocked"):
            return self._finish("interrupted")
        trial["previous"] = frame["source_ns"]
        for k in keys:
            if k["frame"] == entry["frame"] and not k["down"]:
                trial["release"] = k["reason"]
        conflict = None
        if guard["result"] == "sent" and guard["request"] == "press":
            conflict = guard["send_start_ns"]
        other = [k["start_ns"] for k in keys if k["down"] and k["frame"] != entry["frame"]]
        if other:
            conflict = min(other) if conflict is None else min(conflict, *other)
        self._read(recent, cutoff, conflict, guard_only=conflict is not None and not other)
        if self.pending and "short" not in self.pending:
            if "approach_version" in entry and "approach_interruption" not in entry:
                cause = approach_policy.interruption(p, entry["start_ns"])
                if cause:
                    entry["approach_interruption"] = dict(frame=frame["frame"], reason=cause)
                    # An actual hit may itself break the camera or trigger a rise.
                    # Keep only HP changes already confirmed before this stop.
                    if any(trial["last"][k] < trial["first"][k] for k in ("wolf_hp","enemy_hp")):
                        entry["contact_before_stop"] = True
                        return self._finish()
            trial["seen"] += 1
            trial["lost"] += int(not p.get("lock"))

    def _before_input(self, trial, conflict, guard_only):
        """Finish a completed swing at the last confirmed sample *before* a guard.

        Do not manufacture a neutral or positive outcome from a shortened window.
        Keep the usual exclusions unless HP already changed and persisted through
        another game update. Never extend this observation past the guard.
        """
        entry, last = trial["entry"], trial["last"]
        if (self.grouped and guard_only and "short" not in trial and trial["release"] == "duration"
                and entry["action"] == "attack" and "strategy" in entry
                and entry["end_ns"]-100*MS <= last["sample_ns"] < conflict
                and trial.get("damage_tick") is not None and last.get("state_tick") is not None
                and last["state_tick"] > trial["damage_tick"]
                and trial["first_damage"] >= entry["start_ns"]+CONTACT_MIN_MS*MS):
            entry.update(guard_cut_ns=conflict, first_damage_ns=trial["first_damage"])
            self._finish()
            self.counts["before_guard"] += 1
        self._finish("another_input")

    def _read(self, recent, cutoff, conflict, *, boundary=False, guard_only=False):
        trial = self.pending
        entry = trial["entry"]
        # Score through the first confirmed reading at the end of the window.
        fresh = []
        for s in reversed(recent):
            if s["sample_ns"] <= trial["last"]["sample_ns"]:
                break
            if s["sample_ns"] <= cutoff and s["coordinate_status"] == "valid":
                fresh.append(s)
        for s in reversed(fresh):
            before = trial["last"]
            t = s["sample_ns"]
            if boundary and identity(s) != trial["track"]:
                return
            if identity(s) != trial["track"] or t-before["sample_ns"] > 25*MS:
                return self._finish("state_gap")
            if conflict is not None and t >= conflict:
                return self._before_input(trial, conflict, guard_only)
            if any(s[k+"_max_hp"] != before[k+"_max_hp"] or s[k+"_hp"] > before[k+"_hp"]
                   for k in ("wolf","enemy")):
                return self._finish("refill")
            if "short" in trial and t > entry["start_ns"]+FOLLOW_MS*MS:
                return self._finish("horizon")
            trial["last"] = s
            if "short" in trial:
                if s["wolf_hp"] < before["wolf_hp"] or s["enemy_hp"] < before["enemy_hp"]:
                    return self._finish("hp_change")
                if self.grouped and entry["context"] == "after_deflect":
                    observe_late_posture(trial,before,s)
                continue
            if ("attribution" in entry and s["wolf_hp"] < before["wolf_hp"]
                    and entry.get("injury_timing", {}).get("reason") != "immediate_injury"):
                proof = credit_timing.evidence(entry["start_ns"], t, before["wolf_hp"]-s["wolf_hp"])
                if proof:
                    entry["injury_timing"] = proof
            if t <= entry["start_ns"]:
                trial["first"] = s
                continue
            if min(trial["first"]["wolf_hp"], trial["first"]["enemy_hp"]) <= 1:
                return self._finish("already_terminal")
            if self.grouped and (s["wolf_hp"] < before["wolf_hp"] or s["enemy_hp"] < before["enemy_hp"]):
                trial.setdefault("first_damage", t)
                trial["damage_tick"] = s.get("state_tick")
            if "previous_receipt_ns" in entry and (overlap := previous_strike(entry,before,s)):
                entry.update(overlap)
                return self._finish("overlapping_strikes")
            if t >= entry["end_ns"] or min(s["wolf_hp"],s["enemy_hp"]) <= 1:
                self._finish()
                if self.pending is None:
                    return
        if cutoff-trial["last"]["sample_ns"] > 25*MS:
            return self._finish("state_gap")
        if conflict is not None:
            return self._before_input(trial, conflict, guard_only)

    def observe(self, frame, recent, guard, p, keys):
        if self.coach:
            self.coach.used(p,keys)
        if p.get("approach_version") == approach_policy.VERSION:
            self.active_approach = True
        if p.get("rise_version") == knockdown.VERSION:
            self.protect_refills = True
        if self.protect_refills and self.refill_segment != frame["segment"]:
            self.refill_segment = frame["segment"]
            self.refill_hit = knockdown.refill_hit(frame, recent)
        rise = p.get("rise")
        if (rise and self.pending and self.pending["track"] == identity(frame)
                and self.pending["entry"]["start_ns"] >= rise["hit_ns"]):
            # A hit may have landed between capture and the last receipt.
            # Preserve earlier decisions whose consequence was the hit itself.
            self._finish("knockdown")
        self._advance(frame, recent, guard, p, keys)
        if self.hits:
            self.hits.observe(frame, recent, guard)
        if rise or p.get("action") == "rise":
            return
        group = p.get("context")
        wait = p.get("choice") == "wait" and p["result"] == "idle"
        if group not in self.weights or (p["result"] != "sent" and not wait):
            return
        action = "wait" if wait else p["action"]
        if (action not in OPENING[group] or not same_boss(self.target,frame["target_id"])
                or frame["episode"] != self.episode or guard.get("armed") is not True
                or guard.get("authorization") != p.get("authorization")
                or guard.get("timeline") != "live" or guard.get("binding") != "right-mouse"
                or guard["result"] != "wait" or guard.get("held_after") or guard.get("student_suggest")
                or p.get("sample_ns") != guard.get("position_sample_ns")
                or p["frame"] != frame["frame"] or p["guard_seq"] != guard["seq"]):
            self.counts["ineligible"] += 1
            return
        anchor = next((s for s in reversed(recent) if s["sample_ns"] == p.get("sample_ns")), None)
        cutoff = min(frame["source_ns"], frame["capture_start_ns"])
        if (not anchor or identity(anchor) != identity(frame) or anchor["coordinate_status"] != "valid"
                or not 0 <= cutoff-anchor["sample_ns"] <= TOLERANCE_NS
                or anchor["sample_start_ns"] < frame["track_start_ns"]
                or anchor["sample_end_ns"] != anchor["sample_ns"]):
            self.counts["no_confirmed_pair"] += 1
            return
        down = [k["end_ns"] for k in keys if k["frame"]==p["frame"] and k["down"] and k["result"]=="sent"]
        if not wait and not down:
            self.counts["missing_receipt"] += 1
            return
        start = p["decision_ns"] if wait else max(down)
        if not cutoff <= start <= cutoff+FRAME_LIMIT:
            self.counts["stale"] += 1
            return
        self._finish("another_input")
        entry = dict(run_id=frame["run_id"], episode=frame["episode"], segment=frame["segment"],
                     frame=p["frame"], action=action, context=group,
                     probability=p["probabilities"][action], start_ns=start,
                     end_ns=start+WINDOW_MS[group]*MS)
        if p.get("practice"):
            entry["practice"] = p["practice"]
        if frame["target_id"]!=TARGET:
            entry["target_id"] = frame["target_id"]
        if group == "approach" and self.active_approach:
            entry.update(approach_version=approach_policy.VERSION,
                         advance_ms=p.get("advance_ms", 0.), high_approach=bool(p.get("high_approach")),
                         slope_approach=bool(p.get("slope_approach")))
        if self.hits and group in credit_timing.CONTEXTS:
            entry["attribution"] = credit_timing.VERSION
            prior = self.hits.prior(start)
            if prior:
                entry["injury_timing"] = prior
        if p.get("peril"):
            entry["peril"] = p["peril"]
        if group in motion_policy.CONTEXTS:
            if self.motions is not None:
                entry["strategy"] = p["strategy"]
            elif self.coach:
                # A new opponent has no student yet. Keep a verified silent
                # receipt for a later, independent opening-catalog match.
                entry["ordinary_policy"] = motion_policy.GROUP_VERSION
        if group == "near" and p.get("calm_ms", 0) >= CALM_MS:
            entry["calm_ms"] = p["calm_ms"]
        if group=="pressure":
            entry["pressure_anchor"] = p["pressure"]["anchor"]
            if self.motions is not None or self.coach:
                entry["previous_receipt_ns"] = p["pressure"]["receipt_ns"]
        self.pending = dict(entry=entry, first=anchor, last=anchor, track=identity(frame),
                            previous=frame["source_ns"], authorization=p["authorization"],
                            seen=0, lost=0, release="duration" if wait else None)
        if self.refill_hit is not None and frame["source_ns"] <= self.refill_hit + knockdown.MIN_PROTECT_MS*MS:
            entry["pre_refill_hit_ns"] = self.refill_hit
            self._finish("heavy_refill")

    def finish(self):
        self._finish("incomplete")
        result = dict(version=VERSION, initial=self.initial, scoring=self.scoring,
                      counts=dict(self.counts), rounds=self.rounds,
                      next_weights=probabilities(self.totals),
                      initial_perils=self.initial_perils, perils=self.perils)
        if self.coach:
            result["coaching"] = self.coach.finish()
        if self.active_approach:
            result["approach_version"] = approach_policy.VERSION
        if self.hits:
            result["attribution"] = credit_timing.VERSION
        if self.motions is not None:
            result.update(initial_motions=self.initial_motions, motions=self.motions)
            if self.stages is not None:
                result.update(initial_phase_scores=self.initial_stages,phase_scores=self.stages)
        return result

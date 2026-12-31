"""Slow, causal practice for already permitted ordinary decisions.

The teacher owns outcomes. The actor receives only a bounded transfer between
two existing actions, with the original action set, roll and interlocks intact.
"""
from collections import Counter, deque
from dataclasses import dataclass
from math import isfinite

from .exploration_policy import OPENING, choice_at
from .guard_control import FRAME_LIMIT, MS
from .motion_policy import CONTEXTS
from .recording import identity

VERSION = "ordinary-practice-1"
HISTORY = 60_000 * MS
LIFETIME = 12_000 * MS
ATTEMPTS = 2


def situation(context, strategy):
    cue = (strategy or {}).get("cue") or {}
    return context, cue.get("label"), cue.get("phase")


@dataclass(frozen=True)
class Advice:
    number: int
    reduce: str
    try_action: str
    limit: float


def advise(odds, roll, context, strategy, published):
    """Pure adjustment, also used for independent draw verification."""
    if context not in CONTEXTS or not published:
        return odds, None
    lesson = published.get(situation(context, strategy))
    if not lesson:
        return odds, None
    original = choice_at(odds, roll)
    adjusted = dict(odds)
    amount = min(lesson.limit, round(.5*odds[lesson.reduce],12))
    adjusted[lesson.reduce] -= amount
    adjusted[lesson.try_action] += amount
    # Transfer a slice of the source action's interval directly. Resampling
    # an ordered CDF here would also change the intervening action's draws
    # (e.g. attack -> wait could accidentally turn a circle into a wait).
    edge = 0.
    for action, probability in odds.items():
        edge += probability
        if action == lesson.reduce:
            break
    changed = original == lesson.reduce and roll*sum(odds.values()) >= edge-amount
    return adjusted, dict(number=lesson.number, reduce=lesson.reduce, try_action=lesson.try_action,
                          transfer=amount, original=original, changed=changed)


def choose(odds, roll, instruction):
    """Use the same draw as the unassisted student outside the transferred slice."""
    if instruction is None:
        return choice_at(odds,roll)
    return instruction["try_action"] if instruction["changed"] else instruction["original"]


class Coach:
    """Schedule at most two comparable opportunities after repeated poor returns.

    No scores are consumed until the short and delayed credit windows close.
    Decisions happen before the current frame's receipts and adjudication.
    """
    def __init__(self):
        self.track = self.now = self.frame = None
        self.battle = self.last_source = None
        self.history = {}
        self.active = {}
        self.events = []
        self.issued = 0

    def _log(self, event, number, **details):
        self.events.append(dict(event=event, number=number, frame=self.frame, cutoff_ns=self.now, **details))

    def _stop(self, key, reason):
        advice, _, _ = self.active.pop(key)
        self._log("stop", advice.number, reason=reason)
        self.history.pop(key, None)

    def prepare(self, frame, guard):
        now = min(frame["source_ns"], frame["capture_start_ns"])
        track = identity(frame), guard.get("authorization")
        enabled = (guard.get("armed") is True and guard.get("timeline")=="live"
                   and guard.get("binding")=="right-mouse" and guard.get("result")!="blocked"
                   and track[1] is not None and not frame.get("duplicate_image"))
        reset = (not enabled or track!=self.track or self.last_source is None
                 or not 0 < frame["source_ns"]-self.last_source < FRAME_LIMIT or now<self.now)
        # An authorization or round boundary cancels every active instruction.
        # Only completed observations can survive it, within this run and boss.
        battle = (frame["run_id"],frame["target_id"])
        forget = (self.battle != battle or self.now is None or not 0 <= now-self.now < HISTORY
                  or frame["source_ns"] <= self.last_source)
        self.battle = battle
        self.now, self.frame = now, frame["frame"]
        self.last_source = frame["source_ns"]
        if reset:
            for key in list(self.active):
                self._stop(key, "discontinuity")
        if forget:
            self.history.clear()
        self.track = track if enabled else None
        for key, (_, expiry, _) in list(self.active.items()):
            if now>=expiry:
                self._stop(key, "expired")
        # No reference to the teacher's mutable ledger escapes.
        return {key:state[0] for key,state in self.active.items()}

    def used(self, plan, keys):
        instruction = plan.get("practice")
        if not instruction:
            return
        key = situation(plan["context"],plan.get("strategy"))
        if key not in self.active or self.active[key][0].number!=instruction["number"]:
            raise ValueError("实践方案与选招时刻不一致。")
        advice,expiry,remaining = self.active[key]
        chosen = plan["choice"]
        allowed = ((plan["result"]=="sent" and any(
            k["frame"]==plan["frame"] and k["down"] and k["result"]=="sent" for k in keys))
                   or (chosen=="wait" and plan["result"]=="idle"))
        self._log("draw",advice.number,choice=chosen,original=instruction["original"],
                  changed=instruction["changed"],executed=allowed,transfer=instruction["transfer"],
                  tried=allowed and chosen==advice.try_action)
        if not allowed:
            return
        if chosen==advice.try_action or remaining==1:
            self._stop(key,"trial" if chosen==advice.try_action else "budget")
        else:
            self.active[key] = advice, expiry, remaining-1

    def settle(self, trial, reason):
        """Receive one finalized credit at most once, never provisional duplicates."""
        q = trial["entry"]
        if (self.track is None or self.track!=(trial["track"],trial["authorization"])
                or q["context"] not in CONTEXTS or reason not in (None,"another_input","horizon","hp_change")
                or "reward" not in q or q.get("exclusion") or q.get("injury_timing")
                or q.get("peril") or q.get("terminal") or q.get("late_terminal")):
            return
        end = q.get("follow_until_ns",q["observed_until_ns"])
        if (not q["start_ns"] <= q["observed_until_ns"] <= end <= self.now
                or not isfinite(q["reward"]) or abs(q["reward"])>1):
            raise ValueError("教师只能使用已经完成的实践结果。")
        key = situation(q["context"],q.get("strategy"))
        context, label, phase = key
        if q.get("practice"):
            self._log("feedback",q["practice"]["number"],choice_frame=q["frame"],
                      action=q["action"],reward=q["reward"],observed_ns=end)
        if key in self.active:
            if q["action"]==self.active[key][0].reduce and q["reward"]>0:
                self._stop(key,"recovered")
            return
        recent = self.history.setdefault(key,deque(maxlen=8))
        while recent and self.now-recent[0][1]>HISTORY:
            recent.popleft()
        recent.append((q["frame"],end,q["action"],q["reward"]))
        action = q["action"]
        repeated = [z for z in recent if z[2]==action][-3:]
        # Two adverse observations, or three unproductive attempts. Never
        # suppress a move on a single loss, or on a reward that is still open.
        if len(repeated)<2 or any(z[3]>0 for z in repeated[-2:]):
            return
        negative = sum(z[3] for z in repeated[-2:])<0
        if not negative and (len(repeated)<3 or repeated[0][3]>0):
            return
        def score(a):
            values = [z[3] for z in recent if z[2]==a]
            return sum(values)/(len(values)+2), -len(values)
        alternative = max((a for a in OPENING[context] if a!=action),key=score)
        if score(alternative)<=score(action):
            return
        self.issued += 1
        lesson = Advice(self.issued,action,alternative,.25 if negative else .12)
        self.active[key] = lesson,self.now+LIFETIME,ATTEMPTS
        self._log("issue",lesson.number,context=context,group=label,phase=phase,
                  reason="loss" if negative else "no_return",reduce=action,try_action=alternative,
                  evidence=[dict(frame=f,until_ns=t,action=a,reward=v) for f,t,a,v in recent],
                  max_transfer=lesson.limit,expires_ns=self.now+LIFETIME,opportunities=ATTEMPTS)

    def finish(self):
        for key in list(self.active):
            self._stop(key,"session_end")
        counts = Counter(x["event"] for x in self.events)
        counts["changed"] = sum(x.get("changed",False) and x.get("executed",False) for x in self.events)
        counts["tried"] = sum(x.get("tried",False) for x in self.events)
        return dict(version=VERSION,counts=dict(counts),events=list(self.events))

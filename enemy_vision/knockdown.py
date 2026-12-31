"""Causal heavy-hit interlock for exploration, independent of learned actions.

The frozen student never receives HP. A large HP drop is evidence for a
possible knockdown, not a pose label. Only a confirmed Space receipt can
start an observation window. No device API or future samples are used here.
"""
from bisect import bisect_right
from collections import Counter
from math import hypot

import cv2

from .credit_timing import MAX_GAP_NS
from .guard_control import FRAME_LIMIT, MS
from .recording import identity


VERSION = "hit-rise-1"
HIT_PERCENT = 30
# Give knockback time to settle before probing. Never queue a late input.
FIRST_MS, FIRST_LIMIT_MS = 360, 620
CHECK_MS, RETRY_LIMIT_MS = 320, 990
MIN_PROTECT_MS, MAX_PROTECT_MS = 850, 1400
MIN_TRAVEL = .25


def refill_hit(frame, recent):
    """Teacher only, after the buttons. A 1 HP reset can hide the entire hit
    between two pictures. No press, camera evidence or student input crosses
    the boundary. Quarantine only a verified stationary practice transition.
    """
    from .practice import REFILL, transition
    cutoff = min(frame["source_ns"], frame["capture_start_ns"])
    if cutoff - frame["track_start_ns"] > MIN_PROTECT_MS * MS:
        return None
    rows = [s for s in recent if s["sample_ns"] <= cutoff]
    j = next((i for i,s in enumerate(rows) if s.get("sample_start_ns") == frame["track_start_ns"]
              and identity(s) == identity(frame)), None)
    if not j or j < 2:
        return None
    last, new = rows[j-1], rows[j]
    if (last.get("wolf_hp") != 1 or last["segment"] + 1 != new["segment"]
            or last["episode"] + 1 != new["episode"] or new.get("coordinate_status") != "valid"
            or new["sample_ns"] != new["sample_end_ns"] or transition(last,new) != REFILL):
        return None
    later = None
    for s in reversed(rows[:j]):
        if identity(s) != identity(last) or new["sample_ns"] - s["sample_ns"] > 2 * FRAME_LIMIT:
            return None
        if s["coordinate_status"] != "valid":
            continue
        if (s["sample_end_ns"] != s["sample_ns"] or s["sample_start_ns"] < s["track_start_ns"]
                or s["wolf_max_hp"] != new["wolf_max_hp"]):
            return None
        if s["wolf_hp"] != 1:
            if (later and 0 < later["sample_ns"] - s["sample_ns"] <= MAX_GAP_NS
                    and (s["wolf_hp"]-1)*100 >= HIT_PERCENT*new["wolf_max_hp"]):
                return later["sample_ns"]
            return None
        later = s
    return None


def refill_mask(frames, states):
    """Post-fight only. Match the recorder's 96-sample buffer at each boundary."""
    times = [s["sample_ns"] for s in states]
    held, previous, hit = set(), None, None
    for frame in frames:
        if frame["segment"] != previous:
            previous = frame["segment"]
            k = bisect_right(times, min(frame["source_ns"],frame["capture_start_ns"]))
            hit = refill_hit(frame,states[max(0,k-96):k])
        if hit is not None and frame["source_ns"] <= hit + MIN_PROTECT_MS * MS:
            held.add(frame["frame"])
    return held


def background(image):
    """Keep the sides of the scene, away from the boss and the top/bottom HUD."""
    if image is None or image.shape[:2] != (540, 960):
        return None
    small = cv2.resize(image, (240, 135), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def camera_shift(before, after):
    """Compare textured patches with tolerance for shake and lighting changes.

    Require evidence on both sides. A featureless floor or a moving sleeve
    on one side alone cannot establish a stable or a displaced background.
    """
    if before is None or after is None:
        return None
    votes = []
    for x in (12, 192):
        changed = count = 0
        for y in (28, 48, 68, 88):
            patch = before[y:y+16, x:x+36]
            area = after[y-4:y+20, x-4:x+40]
            if cv2.meanStdDev(patch)[1][0, 0] < 2 or cv2.meanStdDev(area)[1][0, 0] < 2:
                continue
            peak = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))[1]
            changed += int(peak < .60)
            count += 1
        if count < 2:
            return None
        votes.append(changed * 2 > count)
    return votes[0] if votes[0] == votes[1] else None


class Rise:
    def __init__(self):
        self.reset()

    def reset(self):
        self.track = self.before = self.cutoff = self.last = None
        self._clear()

    def _clear(self):
        self.hit = self.reference = self.receipt = self.origin = self.outcome = None
        self.attempts = self.moved = self.still = self.travel = 0
        self.probe = self.until = None

    def observe(self, frame, recent, authorization):
        """Inspect only newly visible reads. Re-arming primes a new baseline."""
        now = frame["source_ns"]
        cutoff = min(now, frame["capture_start_ns"])
        track = identity(frame), authorization
        if (track != self.track or not 0 < now - self.last < FRAME_LIMIT
                or cutoff <= self.cutoff):
            self.reset()
        if self.hit and now > self.until:
            self._clear()
        fresh = []
        for sample in reversed(recent or ()):
            t = sample["sample_ns"]
            if t > cutoff:
                continue
            if self.cutoff is not None and t <= self.cutoff:
                break
            # A first read of a new tick can still be awaiting confirmation.
            # Never use its HP, and do not discard a nearby verified baseline.
            if sample.get("coordinate_status") == "pending":
                continue
            fresh.append(sample)
            if self.cutoff is None:
                break
        self.track, self.last, self.cutoff = track, now, cutoff
        for s in reversed(fresh):
            t, hp, maximum = s["sample_ns"], s.get("wolf_hp"), s.get("wolf_max_hp")
            if (s.get("coordinate_status") != "valid" or s.get("sample_end_ns") != t
                    or identity(s) != track[0] or not frame["track_start_ns"] <= s["sample_start_ns"] <= t
                    or type(hp) is not int or type(maximum) is not int or not 0 < hp <= maximum):
                self.before = None
                continue
            prev, self.before = self.before, s
            if self.hit and (maximum != self.hit["max_hp"] or (prev and hp > prev["wolf_hp"])):
                self._clear()
            if (not prev or not 0 < t - prev["sample_ns"] <= MAX_GAP_NS
                    or maximum != prev["wolf_max_hp"]):
                continue
            loss = prev["wolf_hp"] - hp
            if loss * 100 >= HIT_PERCENT * maximum:
                self._clear()
                self.hit = dict(hit_ns=t, loss=loss, max_hp=maximum)
                self.until = t + MAX_PROTECT_MS * MS
        return self.hit

    def _measure(self, image, view, now):
        vote = camera_shift(self.reference, background(image))
        if vote is not None:
            self.moved += int(vote)
            self.still += int(not vote)
        x, z = self.origin
        self.travel = max(self.travel, hypot(view.x-x, view.z-z))
        self.probe = now + 50 * MS
        if now < self.receipt + CHECK_MS * MS:
            return
        if self.still >= 2 and self.still > self.moved:
            self.outcome = "still"
        elif self.moved >= 2 and self.moved > self.still:
            # A locked opponent can pan the camera while Wolf stays on the floor.
            self.outcome = "pan_only" if self.travel < MIN_TRAVEL else "shifted"
        if self.outcome == "shifted":
            self.until = min(self.until, max(self.hit["hit_ns"] + MIN_PROTECT_MS * MS,
                                             self.receipt + 400 * MS))

    def plan(self, frame, image, view, sample_ns):
        if not self.hit:
            return None
        now, t = frame["source_ns"], self.hit["hit_ns"]
        fresh = (view is not None and self.before is not None and not frame.get("duplicate_image")
                 and sample_ns == self.before["sample_ns"] and t <= sample_ns <= self.cutoff
                 and self.cutoff - sample_ns <= MAX_GAP_NS)
        age = now - t
        phase = "protect"
        if self.receipt is None:
            if fresh and FIRST_MS * MS <= age <= FIRST_LIMIT_MS * MS:
                phase = "ready"
        else:
            if (fresh and not self.outcome and self.cutoff >= self.probe
                    and sample_ns >= self.receipt and now <= self.receipt + 450 * MS):
                self._measure(image, view, self.cutoff)
            if self.outcome is None and now > self.receipt + 450 * MS:
                self.outcome = "unknown"
            if not self.outcome:
                phase = "observe"
            elif (self.attempts == 1 and self.outcome in ("still", "pan_only")
                  and fresh and age <= RETRY_LIMIT_MS * MS):
                phase = "retry"
            else:
                phase = "settle"
        return dict(self.hit, phase=phase, attempts=self.attempts, receipt_ns=self.receipt,
                    shifted=self.moved, still=self.still, travel=round(self.travel, 4),
                    outcome=self.outcome)

    def accept(self, plan, keys, image, view, *, replay=False):
        if plan["result"] == "blocked":
            self.reset()
            return
        if plan.get("action") != "rise" or plan["result"] not in ("sent", "simulated"):
            return
        down = [k for k in keys if k["frame"] == plan["frame"] and k["down"]
                and k["result"] == plan["result"] and k["key"] == "space" and k["action"] == "rise"]
        if (len(down) != 1 or view is None or not self.hit or self.attempts >= 2
                or plan["rise"]["phase"] != ("ready" if not self.attempts else "retry")):
            raise ValueError("受击起身缺少对应的重伤、视角检查或空格回执。")
        self.attempts += 1
        self.receipt = plan["source_ns"] if replay else down[0]["end_ns"]
        self.reference, self.origin = background(image), (view.x, view.z)
        self.moved = self.still = self.travel = 0
        self.outcome = None
        self.probe = self.receipt + 190 * MS

    def verify(self, frame, recent, guard, plan, keys, pixels):
        """Rebuild the incident and retry evidence before publishing experience."""
        if guard["result"] == "blocked":
            self.reset()
            return
        self.observe(frame, recent, guard.get("authorization"))
        if not self.hit and not plan.get("rise"):
            return
        view = None
        sample = plan.get("sample_ns")
        if sample is not None:
            from .arena import locate
            from .position_pairs import past_sample
            _, pair = past_sample(frame, recent, None)
            if not pair or pair["sample_ns"] != sample:
                raise ValueError("无法核对受击起身时的坐标。")
            view = locate(frame["target_id"], pair["wolf_xyz"], pair["enemy_xyz"])
        image = pixels() if (plan.get("action") == "rise" or
                             self.probe and not self.outcome and self.cutoff >= self.probe) else None
        if self.plan(frame, image, view, sample) != plan.get("rise"):
            raise ValueError("无法从已确认的血量、画面和位移复现受击起身。")
        self.accept(plan, keys, image, view)


def summary(plans, actions, *, include_cases=False):
    """Describe receipts and observations without calling any of them a successful get-up."""
    hits, attempts, results = set(), Counter(), {}
    cases = {}
    protected = 0
    for p in plans:
        info = p.get("rise")
        if not info:
            continue
        protected += 1
        hit, n = info["hit_ns"], info["attempts"]
        hits.add(hit)
        if include_cases and hit not in cases:
            cases[hit] = dict(frame=p["frame"], loss=info["loss"], max_hp=info["max_hp"], taps=[])
        if info["outcome"]:
            if include_cases and (hit,n) not in results:
                cases[hit]["taps"][-1].update(checked_frame=p["frame"],outcome=info["outcome"],
                                              travel=info["travel"])
            results[hit,n] = info["outcome"]
        if p["action"] == "rise" and p["result"] in ("sent","simulated"):
            attempts[hit] += 1
            if include_cases:
                cases[hit]["taps"].append(dict(frame=p["frame"],outcome="interrupted",
                                              image_ms=round((p["source_ns"]-hit)/MS)))
    def evidence(n):
        return dict(Counter(results.get((hit,n),"interrupted")
                            for hit,count in attempts.items() if count >= n))
    result = dict(version=VERSION, threshold_percent=HIT_PERCENT, hits=len(hits),
                  protected_frames=protected, first=len(attempts), retry=sum(n==2 for n in attempts.values()),
                  no_press=len(hits)-len(attempts), after_first=evidence(1), after_retry=evidence(2),
                  ungraded_guards=sum(a.get("rise_hit_ns") is not None and a["request"] == "press"
                                      and a["result"] in ("sent","simulated") for a in actions))
    if include_cases:
        result["cases"] = list(cases.values())
    return result

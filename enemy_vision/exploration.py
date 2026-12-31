"""Causal exploration on top of the frozen defender. No game input or feedback here."""
from math import hypot
from pathlib import Path
from random import Random

import cv2
import numpy as np

from .arena import ESCAPE_STEP, locate
from .arena_escape import WallGuide
from .exploration_policy import (ADVANCE_MS, AGGRESSIVE_MS, CALM_MS, COUNTERS, OPENING, calm_weights,
                                 APPROACH_WINDOW_MS, ORDINARY_WINDOW_MS, calm_window, checked_weights, choice_at)
from .guard_control import FRAME_LIMIT, MS
from .lock_recovery import LockRecovery
from . import approach_policy, battle_coach, motion_policy
from .peril_memory import DELAYS, decide
from .position_pairs import past_sample
from .warning_features import _red, _strokes, candidate


VERSION = "exploration-9"
ESCAPE_COOLDOWN_MS = 650
HOLD_MS = {"attack": 48, "thrust": 380, "approach": approach_policy.HOLD_MS, "circle": 130, "escape": 65,
           "jump": 65, "step": 65, "relock": 48, "rise": 65}
NEVER = -10**18
UNCERTAIN_RED = -2.


class Warning:
    """Use the shipped detector by default. Private JPGs are explicit evaluation inputs only."""
    def __init__(self, folder=None, *, closeup=False, numeric=False, expected=None):
        self.closeup = closeup
        self.source = None
        self.patterns = []
        self.signal = None
        self.model_digest = None
        from . import release_memory as release
        from .warning_features import MODEL_SHA, NumericSignal
        if expected is not None:
            if folder is not None or numeric or expected not in (MODEL_SHA, release.GLYPH_SHA):
                raise ValueError("本场危字识别模型与当前可核验的版本不符。")
            numeric = expected == MODEL_SHA
        if folder is None:
            if not numeric:
                from portable.prepare import active_cache
                root = release.BASE if release.edition() == "Local" else active_cache()
                path = root / "warning.bin" if root else None
                if path is not None and (path.exists() or path.is_symlink()):
                    raw = release.checked(path, release.GLYPH_SHA)
                    self.model_digest = release.GLYPH_SHA
                    for patch in np.frombuffer(raw, np.uint8).reshape(2, 28, 28):
                        self.patterns.append((patch, _strokes(patch)))
                    return
                if expected is not None:
                    raise ValueError("本场使用旧版危字参考，复盘需要对应的已校验 Local 参考。")
            self.signal = NumericSignal()
            self.model_digest = MODEL_SHA
            return
        if numeric:
            raise ValueError("数值模型与对照截图不能同时指定。")
        folder = Path(folder)
        for frame, x, y in ((1205, 453, 265), (2034, 478, 305)):
            path = folder/f"{frame:08d}.jpg"
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (540, 960, 3):
                raise ValueError(f"危字参考画面损坏或尺寸变化。请检查 {path}")
            red, r = _red(cv2.resize(image[y-28:y+28, x-28:x+28], (28, 28)))
            patch = cv2.addWeighted(red, .35, r, .65, 0)
            self.patterns.append((patch, _strokes(patch)))

    @staticmethod
    def _large_glyph(image):
        # At very short range the top of the glyph can be off screen. Look
        # for broad red bloom *and* bright strokes inside it. The original
        # 56 px template cannot match a cropped 300 px glyph. A bright sword
        # or orange sparks should not pass by area.
        b,g,r = cv2.split(cv2.resize(image[:420,144:816],(168,105)))
        red = cv2.subtract(r,cv2.max(g,b))
        if cv2.countNonZero(cv2.threshold(red,65,255,cv2.THRESH_BINARY)[1])<950:
            return False
        tint = cv2.absdiff(g,b)
        halo = ((red>65)&(r>=202)&(tint<35)).view(np.uint8)
        if (cv2.countNonZero(halo)<950 or cv2.countNonZero(halo[:50])<500
                or cv2.countNonZero(halo[:60,54:114])<300
                or halo.sum(axis=1).max()<36):
            return False
        nearby = cv2.dilate(halo,cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)))
        strokes = ((r>240)&(cv2.min(g,b)>150)&(tint<34)&(nearby!=0)).view(np.uint8)
        return cv2.countNonZero(strokes[:62])>=225

    @staticmethod
    def _obscured(image, u, v):
        # A cropped warning or hit effect covers both the lock and its surround.
        if not (22 <= u < 938 and 22 <= v < 518):
            return False
        red,_ = _red(image[v-20:v+20,u-20:u+20])
        if cv2.countNonZero(cv2.threshold(red,72,255,cv2.THRESH_BINARY)[1]) < 1200:
            return False
        # The surrounding ring can be clipped by the edge of the frame.
        x,y = max(0,u-40),max(0,v-40)
        red,_ = _red(image[y:v+40,x:u+40])
        mask = cv2.threshold(red,72,255,cv2.THRESH_BINARY)[1]
        mask[max(0,v-y-25):v-y+25,max(0,u-x-25):u-x+25] = 0
        return cv2.countNonZero(mask) >= 980

    def _overlap(self,image,u,v):
        # White strokes can become the perceived lock point. Search a small
        # patch there and require color and strokes at the SAME location.
        if not (57<=u<=903 and 57<=v<=483):
            return False
        roi = image[v-57:v+57,u-57:u+57]
        for side in (52,46):
            red,r = _red(cv2.resize(roi,(side,side),interpolation=cv2.INTER_AREA))
            pixels = cv2.addWeighted(red,.35,r,.65,0)
            if self.signal is not None:
                if self.signal.score(pixels, red, overlap=True):
                    return True
                continue
            strokes = _strokes(pixels)
            for patch,outline in self.patterns:
                color = cv2.matchTemplate(pixels,patch,cv2.TM_CCOEFF_NORMED)
                ink = cv2.matchTemplate(strokes,outline,cv2.TM_CCOEFF_NORMED)
                if np.any((color>=.80)&(ink>=.23)):
                    return True
        return False

    def _score(self, image):
        pair = candidate(image)
        if pair is None:
            return 0.
        if self.signal is not None:
            return self.signal.score(*pair)
        glyph = pair[0]

        def match(pixels, index):
            return max(cv2.minMaxLoc(cv2.matchTemplate(
                pixels, ref[index], cv2.TM_CCOEFF_NORMED))[1] for ref in self.patterns)

        score = match(glyph, 0)
        if score >= .68 and match(_strokes(glyph), 1) < .23:
            return 0.
        return score

    def __call__(self, image, lock):
        self.source = None
        if image.shape != (540, 960, 3):
            image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
        if self.closeup and self._large_glyph(image):
            self.source = "large_peril"
            return 1.
        score = self._score(image)
        if self.closeup and score < .72 and lock:
            u, v = map(round, lock)
            if self._obscured(image,u,v):
                if self._overlap(image,u,v):
                    self.source = "overlap_peril"
                    return 1.
                self.source = "obscured"
                return UNCERTAIN_RED
        # Template anticorrelation carries no warning, in either view.
        return max(0.,score)


def observe_scene(stamp, image, recent, row, score, warning):
    """Use exactly the pair the defender actually used. Never fill a repeated tick."""
    visual, world = row["visual"] or {}, row["world"]
    lock = visual.get("lock")
    view = None
    if world is not None:
        _, p = past_sample(stamp, recent, None)
        if p is not None and p["sample_ns"] == world["sample_ns"]:
            view = locate(stamp["target_id"], p["wolf_xyz"], p["enemy_xyz"],
                          p["wolf_velocity"] if world["velocity"] is not None else None)
    return dict(now=stamp["source_ns"], segment=stamp["segment"], view=view, pairing=row.get("pairing"),
                sample_ns=world["sample_ns"] if world else None, score=score,
                lock=lock, axis=bool(visual.get("blade")), warn=warning(image, lock),
                closing=world["closing"] if world else None,
                height=world["height"] if world else None,
                threat=row["combined_threat"], sweep=row["stable"])


class Explorer:
    """Draw once per decision window. A guard press always owns the actuator."""
    def __init__(self, seed, *, weights=None, auto_escape=True, wall_plan=None, approach_target=None):
        self.rng = Random(seed)
        self.seed = seed
        self.auto_escape = auto_escape
        self.weights = checked_weights(OPENING if weights is None else weights)
        self.guide = WallGuide(wall_plan) if wall_plan else None
        self.approach = (approach_policy.Window(approach_target, self.guide.local if self.guide else None)
                         if approach_target is not None else None)
        self.local = bool(self.guide and wall_plan.get("local"))
        self.peril_rules = {}
        self.motion_cue = self.motion_rules = self.motion_digest = None
        self.practice = {}
        self.recovery = LockRecovery()
        self.next_escape = NEVER
        self.next_try = self.last_warning = self.last_red = NEVER
        self.latched = False
        self.reset()

    def reset(self):
        self.recovery.reset()
        if self.approach:
            self.approach.reset()
        if self.guide:
            self.guide.reset()
        self.calm_since = None
        self.last = self.segment = self.since = self.prev_lock = self.pending = None
        self.mode = self.preferred = None
        self.avoid, self.avoid_until = None, NEVER
        self.red = 0
        self.wall_risk = self.leaving = False
        self.last_axis = NEVER
        self.last_pair = NEVER
        self.moves = []

    def _choice(self, context, options, *, calm=False, advance_ms=None):
        names, weights = zip(*options)
        if context in self.weights:
            weights = tuple(self.weights[context][name] for name in names)
        roll = self.rng.random()
        distribution = {k:weight/sum(weights) for k,weight in zip(names,weights)}
        if calm:
            distribution = calm_weights(distribution)
        if context == "approach" and advance_ms is not None:
            distribution = approach_policy.distribution(distribution, advance_ms)
        extra = {}
        if self.motion_rules and context in motion_policy.CONTEXTS:
            distribution, extra["strategy"] = motion_policy.decide(
                self.motion_rules, context, calm, self.motion_cue.recognize(), self.motion_digest)
        distribution, instruction = battle_coach.advise(distribution,roll,context,extra.get("strategy"),self.practice)
        if instruction:
            extra["practice"] = instruction
        return dict(context=context, choice=battle_coach.choose(distribution,roll,instruction),
                    probabilities=distribution, roll=roll, **extra)

    def step(self, *, now, segment, view, score, lock, axis, warn, closing, height, threat,
             sweep, sample_ns, guard=False, busy=False, ongoing=None, counter=None, pairing=None,
             peril_clip=None, pressure=None, relock_image=None, duplicate=False, blade_busy=False,
             rise=None):
        if (self.segment != segment or self.last is None
                or not 0 < now-self.last < FRAME_LIMIT):
            self.reset()
        self.segment, self.last = segment, now
        self.recovery.observe(now, lock, duplicate)
        previous, self.prev_lock = self.prev_lock, lock
        previous_pair, self.last_pair = self.last_pair, NEVER
        if axis:
            self.last_axis = now
        result = dict(sample_ns=sample_ns, lock=lock, axis=axis, warn=warn, score=score,
                      closing=closing, height=height,
                      threat=threat, sweep=sweep, intent=0., action=None, move=None,
                      choice=None, cancel=False)
        if view:
            if sample_ns is not None:
                self.last_pair = sample_ns
            # Measure the same risk in both trials. Only the active controller
            # may interrupt a counter or issue a dedicated escape movement.
            self.wall_risk = view.risk(self.wall_risk)
            self.leaving = self.auto_escape and self.wall_risk
            result.update(x=view.x, z=view.z, distance=view.distance, edge=view.edge,
                          clearance=view.clearance, back=view.back, forecast=view.forecast,
                          risk=self.wall_risk if view.clearance is not None else None)
        hint = None
        route_ready = False
        if rise:
            # A forced pause is not a failed route. Drop old peril, lock and
            # movement intentions before any guide checks or random draws.
            result["rise"] = rise
            self.pending = None
            self.red = 0
            self.moves.clear()
            self.recovery.reset()
            if self.guide and self.guide.last is not None:
                self.guide.reset()
        elif self.guide:
            if self.local and guard:
                self.guide.local.pending = None
                self.guide.local.last_key = now
            hint = self.guide.observe(now,view,lock,sample_ns,duplicate)
            result["blade_busy"] = blade_busy
            if self.local and self.guide.local.feedback:
                result["movement_check"] = self.guide.local.feedback
            if hint:
                result.update(wall=hint,risk=True)
            safe = (hint and self.auto_escape and not guard and not busy and not self.pending and not blade_busy
                    and now>=max(self.next_escape,self.next_try)
                    and now-self.last_warning>=1100*MS and 0<=warn<.72
                    and score is not None and 0<=score<.10 and previous and lock
                    and hypot(lock[0]-previous[0],lock[1]-previous[1])<=48
                    and not sweep and threat is not None and 0<=threat<.45
                    and closing is not None and abs(closing)<3.5
                    and height is not None and abs(height)<=.85 and now-self.last_axis<=120*MS)
            if hint and hint["basis"]=="local":
                safe = (safe and axis and not counter and not pressure and warn<.45
                        and now-self.guide.local.last_key>=650*MS)
            route_ready = self.guide.ready(now,hint,safe)

        if self.approach:
            result["blade_busy"] = blade_busy
            result.update(self.approach.observe(now, segment, result, defending=guard, duplicate=duplicate, view=view))

        def stop(state, *, cancel=True):
            self.since = self.mode = self.calm_since = None
            return dict(result, state=state, cancel=cancel)

        if warn == UNCERTAIN_RED:
            self.red = 0
            return stop("warning")
        if rise:
            if guard:
                return stop("defend")
            if warn >= .72:
                return stop("warning")
            if busy:
                return stop("rise_check", cancel=not ongoing or ongoing["action"]!="rise")
            if rise["phase"] in ("ready","retry") and view and sample_ns is not None and not duplicate:
                return dict(stop("rise_retry" if rise["attempts"] else "rise", cancel=False),
                            action="rise")
            return stop("rise_check" if rise["attempts"] else "rise_wait")
        self.red = self.red+1 if warn >= .72 else 0
        if now-self.last_red >= 250*MS:
            self.latched = False
        if self.red:
            self.last_red = now
        if self.red >= 2 and not self.latched and now-self.last_warning >= 1100*MS and view and lock:
            far = view.distance >= 2.
            group = "peril_far" if far else "peril_close"
            delay = DELAYS[group]
            if peril_clip is not None:
                # Schedule first. The visible continuation can disambiguate
                # two dangerous attacks with the same start before we commit.
                draw = dict(peril_start=group)
            else:
                draw = self._choice(group, (("jump", 1), ("step", 1)))
            self.pending = (now+delay*MS, draw, now)
            self.last_warning = now
            self.latched = True
            result.update(draw, delay_ms=delay)
        if self.pending and now > self.pending[0]+90*MS:
            self.pending = None
        if guard:
            return stop("defend")
        if busy and ongoing and ongoing["action"] == "relock":
            return stop("relocking", cancel=bool(lock or self.red or self.pending))
        if (not lock and not busy and not self.red and not self.pending
                and now-self.last_warning >= 1100*MS):
            request = self.recovery.request(now, relock_image, duplicate=duplicate, view=view,
                                            sample_ns=sample_ns, axis=axis, height=height,
                                            closing=closing, score=score, threat=threat, sweep=sweep)
            if request:
                return dict(stop("relock", cancel=False), action="relock", relock=request)
        # A new confirmed deflection owns its own chance, independent of the
        # previous trial's cooldown. A real guard, loss of control or warning
        # still wins. Do not gate this decision on predicted enemy aggression.
        responding = counter and counter["context"]=="after_deflect" and counter["phase"]=="ready"
        striking = busy and ongoing and ongoing.get("context") in ("after_deflect","pressure")
        chain = pressure
        if ((responding or striking or chain) and not self.red and not self.pending
                and now-self.last_warning>=1100*MS):
            clear = (view and sample_ns is not None and sample_ns<=now and lock and previous
                     and abs(lock[0]-480)<=100 and 150<=lock[1]<=330
                     and hypot(lock[0]-previous[0],lock[1]-previous[1])<=48)
            if striking:
                return stop("riposte_hold" if clear else "uncertain",cancel=not clear)
            enabled = not busy and clear and not self.leaving and height is not None and abs(height)<=.6
            if responding and enabled and view.distance<=2.20:
                return self._counter(result, "after_deflect", now)
            if chain and not self.leaving and not busy:
                if pressure["phase"] in ("possible","enemy_deflect","yield"):
                    return stop("yield_to_enemy")
                if view and view.distance<=2.05:
                    if pressure["phase"]=="ready" and enabled and score is not None:
                        draw = self._choice("pressure",tuple(self.weights["pressure"].items()))
                        self._ordinary_cooldown(now, draw["choice"])
                        return dict(stop("pressure",cancel=False),**draw,intent=draw["probabilities"]["attack"],
                                    action="attack" if draw["choice"]=="attack" else None)
                    return stop("attack_recovery" if pressure["phase"]=="recover" else "uncertain")
        if score is not None and score >= .10:
            return stop("defend")
        # Never start an action on a missing pair. During a left-button charge
        # tolerate one short gap in geometry only while the visual evidence
        # remains stable. Losing control, guard, warning and timeout still win.
        if (busy and ongoing and ongoing["action"]=="thrust" and view is None
                and pairing in ("stale","repeated_tick") and 0 < now-previous_pair <= 30*MS
                and lock and previous and axis and not sweep and not self.red and score is not None
                and (threat is None or threat<.45) and abs(lock[0]-480)<=100 and 150<=lock[1]<=330
                and hypot(lock[0]-previous[0],lock[1]-previous[1])<=24):
            return stop("charge_gap",cancel=False)
        if (not view or score is None or closing is None or not lock or not previous
                or abs(lock[0]-480) > 100 or not 65 < lock[1] < 370
                or hypot(lock[0]-previous[0], lock[1]-previous[1]) > 48):
            return stop("uncertain")
        if self.pending and now >= self.pending[0] and not busy:
            due, draw, chosen_ns = self.pending
            self.pending = None
            if (view.clearance is not None
                    and view.project("W", 1.5)[0] < min(.5, view.clearance)):
                return stop("unsafe_step")
            self.next_try = now+500*MS
            if "peril_start" in draw:
                group = draw["peril_start"]
                clip = peril_clip.finish(chosen_ns,group,now)
                info,weights = decide(clip,self.peril_rules,self.weights[group])
                roll = self.rng.random()
                pick = choice_at(weights,roll)
                answer = stop("peril",cancel=False)
                answer.update(action=pick,choice=pick,due_ns=due,context=group,peril=info,
                              probabilities=weights,chosen_ns=now,roll=roll)
                return answer
            pick = draw["choice"]
            return dict(stop("peril", cancel=False), action=pick, due_ns=due,
                        context=draw["context"], probabilities=draw["probabilities"], chosen_ns=chosen_ns)
        if self.red or now-self.last_warning < 1100*MS:
            return stop("warning", cancel=not busy or self.red == 1)
        if self.guide and ongoing and ongoing["action"]=="escape":
            # This movement uses a local course, not the old rooftop landing test.
            keep = (not blade_busy and self.guide.holding(now,view,ongoing["move"])
                    and not sweep and threat is not None and 0<=threat<.45
                    and height is not None and abs(height)<=.85 and abs(closing)<3.5
                    and now-self.last_axis<=120*MS)
            return stop("escape_hold" if keep else "reorient",cancel=not keep)
        if route_ready:
            # A high but stable reticle on a tall enemy may block normal exploration.
            # The extra step alone may proceed; all guard, warning and lock gates above win.
            self.guide.start(now,view,hint)
            self.next_escape = now+ESCAPE_COOLDOWN_MS*MS
            self.next_try = now+260*MS
            return dict(stop("escape",cancel=False),context="escape",choice="escape",
                        action="escape",move=hint["move"])
        # The high band is exclusively for walking toward a distant opponent.
        # It cannot authorize a counter, charge, lateral step or close attack.
        can_walk = (self.approach and not self.leaving and not self.pending and not counter and not pressure
                    and (not busy or ongoing and ongoing["action"] == "approach"))
        high = can_walk and result.get("high_ready")
        slope = can_walk and result.get("slope_ready") and abs(height) > .85
        if not 150 <= lock[1] <= 330 and not high:
            return stop("view_angle")
        if high:
            result["high_approach"] = True
        if slope:
            result["slope_approach"] = True
        if (sweep or (threat or 0.) >= .52 or closing >= 3.5 or (abs(height) > .85 and not slope)
                or now-self.last_axis > 120*MS):
            return stop("threat")
        if ongoing and ongoing["move"]:
            action = ongoing["action"]
            if action == "escape":
                d, b = view.project(ongoing["move"], ESCAPE_STEP)
                if not self.leaving or d <= view.clearance or b < view.back:
                    return stop("reorient")
            elif self.leaving or (action == "approach" and view.distance <= 2.05):
                return stop("brake")
        if busy or now < self.next_try:
            if self.approach and now < self.next_try:
                result["ready_ns"] = self.next_try
            return stop("cooldown", cancel=False)
        if (counter and counter["context"]=="after_mikiri" and not self.leaving
                and counter["phase"] in ("confirmed","ready")):
            group = counter["context"]
            far = group == "after_mikiri"
            if (counter["phase"]=="ready" and axis and threat is not None
                    and threat < .45 and abs(height) <= .6 and -4.2 <= closing <= 2.5
                    and view.distance <= (3.35 if far else 2.20)
                    and (not far or view.clearance is None or view.project("W", 1.4)[0] >= 1.2)):
                return self._counter(result,group,now)
            # Do not queue a normal approach inside the forced stamp animation.
            if far or counter["phase"]=="confirmed":
                return stop("counter_pending",cancel=False)
        if self.leaving:
            if now < self.next_escape:
                return stop("escape_recovery")
            mode, delay = "escape", 90
        elif view.distance > approach_policy.REACH:
            # The 100 ms observed before lifting the high-angle stop already
            # cover the ordinary 80 ms approach check. Cooldowns still win.
            mode, delay = "approach", 0 if high or slope else ADVANCE_MS
        else:
            # A visible purple fragment can lack an angular trajectory. Unknown
            # motion is not evidence of a safe opportunity to attack.
            if not axis or threat is None:
                return stop("unknown_motion")
            mode, delay = "near", AGGRESSIVE_MS
        if self.mode != mode:
            self.mode, self.since = mode, now
            self.calm_since = None
        elapsed = (now-self.since)/MS
        result.update(state=mode, quiet_ms=elapsed)
        calm = False
        if mode == "near":
            result["intent"] = min(1., max(0., 2*elapsed/delay-1))
            if calm_window(score, threat, closing, height):
                if self.calm_since is None:
                    self.calm_since = now
                calm_ms = (now-self.calm_since)/MS
                result["calm_ms"] = calm_ms
                calm = calm_ms >= CALM_MS
                result["intent"] = max(result["intent"], min(1., calm_ms/CALM_MS))
            else:
                self.calm_since = None
        if elapsed < delay and not calm:
            return result
        self.since = self.mode = self.calm_since = None
        move = None
        if mode == "escape":
            # Give each step time to land before trying another direction.
            self.moves = [(t, d) for t, d in self.moves if now-t < 1800*MS]
            if len(self.moves) >= 2 and view.clearance < self.moves[0][1]+.15:
                self.avoid, self.avoid_until = self.preferred, now+2800*MS
                self.next_try, self.preferred = now+1000*MS, None
                self.moves.clear()
                return stop("stuck")
            move = view.steer(self.preferred, self.avoid if now < self.avoid_until else None,
                              step=ESCAPE_STEP)
            if not move:
                return stop("no_path")
            self.moves.append((now, view.clearance))
            self.next_escape = now+ESCAPE_COOLDOWN_MS*MS
            self.preferred = move
            draw = self._choice(mode, (("escape", 1),))
        elif mode == "approach":
            if view.clearance is not None and view.project("W")[0] < 1.25:
                return stop("no_path")
            draw = self._choice(mode, (("approach", 4), ("wait", 1)), advance_ms=result.get("advance_ms"))
            move = "W"
        else:
            speed_limit, height_limit, threat_limit = (3.2, .7, .45)
            if abs(closing) > speed_limit or abs(height) > height_limit or threat >= threat_limit:
                return stop("unsteady")
            draw = self._choice(mode, (("attack", 7), ("circle", 1), ("wait", 2)), calm=calm)
            if draw["choice"] == "circle":
                safe = [m for m in ("A", "D") if view.clearance is None or view.project(m)[0] >= 1.25]
                if not safe:
                    return stop("no_path")
                move = self.rng.choice(safe)
        action = draw["choice"]
        if mode == "near":
            self._ordinary_cooldown(now, action)
        elif mode == "approach":
            # Leave time for the confirmed end sample even when a fresh
            # approach or wait would otherwise start at 230+80 ms.
            self.next_try = now+(APPROACH_WINDOW_MS if self.motion_rules or self.approach else 230)*MS
            if self.approach:
                self.next_try += FRAME_LIMIT
        else:
            self.next_try = now+260*MS
        if action != "wait":
            result.update(action=action, move=move)
            if move:
                step = ESCAPE_STEP if mode == "escape" else .75
                result["projected"], result["projected_back"] = view.project(move, step)
        return dict(result, **draw)

    def _ordinary_cooldown(self, now, choice):
        # An early calm choice could otherwise censor waits and circles at
        # 520+60 ms, just before their 600 ms observation window. Do not hold
        # a key. Guard, a warning and a fresh deflection still take priority.
        if self.motion_rules and choice in ("wait", "circle"):
            self.next_try = now + ORDINARY_WINDOW_MS*MS + FRAME_LIMIT
        else:
            self.next_try = now + 520*MS

    def _counter(self,result,group,now):
        draw = self._choice(group,tuple(COUNTERS[group].items()))
        action = draw["choice"]
        self.since = self.mode = None
        self.next_try = now+(850 if group=="after_mikiri" else 650)*MS
        return dict(result,state=group,intent=1.-draw["probabilities"]["wait"],
                    action=None if action=="wait" else action,**draw)

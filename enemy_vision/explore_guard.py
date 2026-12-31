"""Optional exploration interleaved with guard under one input lock and watchdog."""
from array import array
from collections import Counter, deque
from hashlib import sha256
import json
import secrets
from time import perf_counter_ns

from .arena import TARGET, profile
from .counter_intent import CounterWatch
from .exploration import Explorer, HOLD_MS, VERSION, Warning, observe_scene
from .exploration_policy import KEYMAP
from .explore_input import buttons
from .guard_control import FRAME_LIMIT, MAX_RELEASE_TRIES, MS
from .guard_input import InterlockChanged
from . import approach_policy, credit_timing, knockdown, motion_policy
from .peril_memory import PerilClip, VERSION as PERIL_VERSION, publish
from .pressure import PressureWatch, VERSION as PRESSURE_VERSION
from .reflection_guard import policy_score
from .weapon_guard import WeaponGuard


class ExploreGuard(WeaponGuard):
    def __init__(self, journal, *, reflection, learning, seed=None, warning=None,
                 peril_memory=None, auto_escape=True, motion_learning=None, target=TARGET,
                 wall_plan=None, **options):
        from .encounters import key
        from .reflection_guard import validate_profile
        self.profile = profile(target)
        validate_profile(reflection, key(target), reflection["binding"])
        if learning is None:
            raise ValueError("缺少该对手的开场经验。")
        if wall_plan:
            if wall_plan["boss"]!=key(target):
                raise ValueError("不能使用其他场地的脱困计划。")
            self.profile = f'{wall_plan["boss"]}-{wall_plan["version"]}'
        elif target!=TARGET:
            auto_escape = False
        backend = options.get("backend")
        if (backend is not None and backend.live and
                (backend.binding != "right-mouse" or not getattr(backend, "auto_foreground", False)
                 or not callable(getattr(backend, "send_extra", None)))):
            raise ValueError("实战探索需要带前台检查的鼠标右键。")
        self.mode = "peril"
        self.rise = knockdown.Rise()
        self.closeup = bool(wall_plan and (wall_plan.get("local") or wall_plan.get("collect_local")))
        self.warning = (Warning(closeup=self.closeup) if warning is None else warning)
        digest = getattr(self.warning, "model_digest", None)
        self.warning_model = digest if isinstance(digest, str) else None
        from .exploration_learning import RoundTeacher, probabilities
        self.teacher = None
        if options.get("replay"):
            raise ValueError("历史录像只能通过只读复核入口打开。")
        if motion_learning is not None:
            if (not backend or not backend.live or not motion_learning.get("snapshot")
                    or not motion_learning.get("labels") or "pooled" not in motion_learning):
                raise ValueError("招式选择需要本对手实战库的开场分组快照。")
            learning = motion_learning["pooled"]
        weights = probabilities(learning)
        if backend is not None and backend.live:
            self.teacher = RoundTeacher(learning,perils=peril_memory,target=target,
                                        motions=motion_learning["totals"] if motion_learning else None,
                                        grouped=motion_learning is not None,coaching=True,
                                        stages=motion_learning["phase_scores"] if motion_learning else None)
            self.learning_cost = array("Q")
            self.counter_cost = array("Q")
        self.explorer = Explorer(secrets.randbits(32) if seed is None else seed, weights=weights,
                                 auto_escape=auto_escape,wall_plan=wall_plan,
                                 approach_target=target if reflection["combat"] else None)
        if motion_learning:
            path = journal.with_name(motion_policy.MODEL_FILE)
            with path.open("xb") as output:
                output.write(motion_learning["data"])
            with journal.with_name(motion_policy.PHASE_FILE).open("xb") as output:
                output.write(motion_learning["phase_data"])
            if "foundation" in motion_learning["stages"]:
                for name, key in ((motion_policy.BASE_MODEL_FILE, "base_data"),
                                  (motion_policy.BASE_PHASE_FILE, "base_phases")):
                    with journal.with_name(name).open("xb") as output:
                        output.write(motion_learning[key])
            self.explorer.motion_digest = motion_learning["model"]
            payload = motion_learning["snapshot"]
            with journal.with_name(motion_policy.SNAPSHOT_FILE).open("xb") as output:
                output.write(payload)
            self.motion_meta = dict(motion_version=motion_policy.GROUP_VERSION,
                                    motion_model=self.explorer.motion_digest,
                                    motion_snapshot=sha256(payload).hexdigest())
            self.explorer.motion_cue = motion_policy.open_model(
                path,self.explorer.motion_digest,None,labels=motion_learning["labels"],target=target,
                stages=motion_learning["stages"])
            self.explorer.motion_rules = motion_policy.publish(weights, learning, motion_learning["totals"],
                                                               motion_learning["phase_scores"])
            self.motion_cost = array("Q")
            self.motion_choice_cost = array("Q")
        self.watch = CounterWatch()
        self.pressure = PressureWatch()
        self.policy_version = VERSION
        self.pressure_cost = array("Q")
        self.clip = PerilClip()
        self.clip_cost = array("Q")
        if self.clip:
            self.explorer.peril_rules = publish(peril_memory or {})
        self.opening = weights
        self.generation = self.motor = None
        self.keys = []
        self.extra, self.counters = deque(), Counter()
        super().__init__(journal, reflection=reflection, **options)
        try:
            self.extra_log = journal.with_name("exploration.jsonl").open("x", encoding="utf-8")
        except BaseException:
            self.log.close()
            raise

    def _decide(self, stamp, bgr, recent):
        request = super()._decide(stamp,bgr,recent)
        hit = self.rise.observe(stamp, recent, getattr(self.backend, "generation", None))
        if hit:
            self.prediction["rise_hit_ns"] = hit["hit_ns"]
        return request

    def _key(self, key, down, reason):
        start = self.clock()
        error = None
        try:
            if self.backend.live:
                self.backend.send_extra(key, down)
        except InterlockChanged as exc:
            if not down:
                raise
            return exc.strerror
        except OSError as exc:
            error = str(exc)
            result = "failed"
            self.stopped = True
            self.failures += 1
        else:
            result = "sent" if self.backend.live else "simulated"
            if down:
                self.keys.append(key)
            else:
                self.keys.remove(key)
        self.extra.append(dict(kind="key", frame=self.motor["frame"], action=self.motor["action"],
                               key=key, down=down, reason=reason, result=result, error=error,
                               start_ns=start, end_ns=self.clock()))
        return "send_failure" if error is not None else None

    def _up(self, reason):
        # Run under the guard lock, including on a partially issued chord.
        for key in reversed(tuple(self.keys)):
            for _ in range(MAX_RELEASE_TRIES):
                if not self._key(key, False, reason):
                    break
        if not self.keys:
            self.motor = None

    def _start(self, ref, plan):
        now = self.clock()
        self.motor = dict(frame=ref["frame"], action=plan["action"], move=plan["move"],context=plan.get("context"),
                          deadline=now+HOLD_MS[plan["action"]]*MS)
        for key in buttons(plan["action"], plan["move"]):
            reason = self._block(ref, self.clock()) or self._frame_block(ref, self.clock())
            if self.generation != getattr(self.backend, "generation", None):
                reason = reason or "authorization_changed"
            reason = reason or self._key(key, True, "start")
            if reason:
                self._up(reason)
                self.explorer.reset()
                return reason
        return None

    def _expired(self, now):
        if self.motor:
            if now-self.last_seen_ns >= FRAME_LIMIT:
                return "frame_timeout"
            if now >= self.motor["deadline"]:
                self._up("duration")
        return super()._expired(now)

    def _release(self, reason):
        self._up(reason)
        super()._release(reason)

    def _emit(self, ref, kind, request, start, decision, reason=None):
        if request == "press" or reason or kind == "skip":
            self._up(reason or "guard")
            if self.failures and kind != "safety":
                reason = "send_failure"
        super()._emit(ref, kind, request, start, decision, reason)

    def supervise(self, *, stop=False):
        super().supervise(stop=stop)
        if stop:
            with self.lock:
                self._up("shutdown")

    def _run_plan(self, stamp, plan, guard):
        if guard["result"] == "blocked":
            self._up(guard["reason"])
            self.explorer.reset()
            return "blocked", guard["reason"]
        reason = self._block(stamp, self.clock())
        if self.generation != getattr(self.backend, "generation", None):
            reason = reason or "authorization_changed"
        if reason:
            self._release(reason)
            self.explorer.reset()
            return "blocked", reason
        if plan["cancel"] or self.held:
            self._up(plan["state"])
        if not plan["action"]:
            return "idle", None
        if self.held or self.keys or guard["request"] != "wait":
            return "blocked", "busy"
        reason = self._start(stamp, plan)
        if reason:
            return ("failed" if self.failures else "blocked"), reason
        return ("sent" if self.backend.live else "simulated"), None

    def observe(self, stamp, bgr, recent=None):
        # First complete this frame's defense, before any extra image processing.
        super().observe(stamp, bgr, recent)
        guard = self.decision
        serial = guard.get("authorization")
        if serial != self.generation:
            self.explorer.reset()
            if self.watch:
                self.watch.clear()
            if self.pressure:
                self.pressure.clear()
            if self.clip:
                self.clip.clear()
            self.generation = serial
        start = self.clock()
        if self.teacher:
            then = perf_counter_ns()
            self.explorer.weights = self.teacher.prepare(stamp, recent, guard)
            self.explorer.peril_rules = self.teacher.peril_rules
            self.explorer.motion_rules = self.teacher.motion_rules
            self.explorer.practice = self.teacher.practice
            begin_cost = perf_counter_ns() - then
        if self.explorer.motion_cue:
            before_motion = perf_counter_ns()
            self.explorer.motion_cue.push(stamp, guard, getattr(self, "observation", None),
                                          image=bgr, recent=recent)
            self.motion_cost.append(perf_counter_ns()-before_motion)
        if guard["result"] == "blocked":
            plan = dict(state="disabled", action=None, choice=None, move=None, cancel=True)
        else:
            scene = observe_scene(stamp, bgr, recent, self.observation,
                                  policy_score(guard),
                                  self.warning)
            rise = self.rise.plan(stamp, bgr, scene["view"], scene["sample_ns"])
            if rise:
                if self.clip:
                    self.clip.clear()
                if self.watch:
                    self.watch.clear()
                if self.pressure:
                    self.pressure.clear()
            if self.explorer.guide or self.explorer.approach:
                from .weapon_geometry import unsafe_dash
                scene["blade_busy"] = unsafe_dash(self.observation.get("visual"))
            sampling = self.clip is not None and self.clip.anchor is not None
            if sampling:
                before_sample = perf_counter_ns()
                v = scene["view"]
                self.clip.push(stamp,serial,scene["lock"],v.distance if v else None,
                               scene["height"],scene["sample_ns"],lambda:bgr)
                sample_cost = perf_counter_ns()-before_sample
            signal = None
            chain = None
            if self.pressure and self.pressure.anchor is not None and guard["request"]!="press":
                check = perf_counter_ns()
                chain = self.pressure.observe(scene,stamp["frame"],lambda:bgr,
                                              duplicate=stamp.get("duplicate_image",False))
                self.pressure_cost.append(perf_counter_ns()-check)
            if self.watch and self.watch.context and guard["request"]!="press":
                if self.teacher:
                    before_signal = perf_counter_ns()
                signal = self.watch.observe(scene,stamp["frame"],bgr,
                                            duplicate=stamp.get("duplicate_image",False))
                if self.teacher:
                    self.counter_cost.append(perf_counter_ns() - before_signal)
            with self.lock:
                busy = bool(self.keys)
                ongoing = self.motor
            if sampling or self.explorer.motion_cue:
                before_pick = perf_counter_ns()
            plan = self.explorer.step(**scene, busy=busy, ongoing=ongoing, counter=signal,pressure=chain,
                                      relock_image=bgr, duplicate=stamp.get("duplicate_image",False), rise=rise,
                                      peril_clip=self.clip,guard=guard["held_before"]
                                      or guard["held_after"] or guard["student_suggest"])
            if self.closeup and getattr(self.warning,"source",None):
                plan["warning_source"] = self.warning.source
            if sampling:
                self.clip_cost.append(sample_cost+perf_counter_ns()-before_pick)
            if "strategy" in plan:
                self.motion_choice_cost.append(perf_counter_ns()-before_pick)
            if self.clip and plan.get("peril_start"):
                self.clip.begin(stamp,plan["peril_start"],serial)
            elif self.clip and not self.explorer.pending:
                self.clip.clear()
            if signal:
                plan["counter"] = signal
            if chain:
                plan["pressure"] = chain
        decided = self.clock()
        with self.lock:
            record = dict(plan, kind="plan", frame=stamp["frame"], source_ns=stamp["source_ns"],
                          segment=stamp["segment"], guard_seq=guard["seq"], start_ns=start,
                          decision_ns=decided, authorization=serial)
            if not self.counters:
                record["keymap"] = KEYMAP
                record["policy_version"] = self.policy_version
                if self.warning_model:
                    record["warning_model"] = self.warning_model
                record["rise_version"] = knockdown.VERSION
                if self.explorer.approach:
                    record["approach_version"] = approach_policy.VERSION
                if self.teacher and self.teacher.scoring:
                    record["scoring"] = self.teacher.scoring
                    if self.teacher.hits:
                        record["attribution"] = credit_timing.VERSION
                record["auto_escape"] = self.explorer.auto_escape
                if self.explorer.guide:
                    record["wall_plan"] = self.explorer.guide.plan
                if self.pressure:
                    record["pressure_version"] = PRESSURE_VERSION
                if self.clip:
                    record["peril_version"] = PERIL_VERSION
                if self.explorer.motion_cue:
                    record.update(self.motion_meta)
            self.extra.append(record)
            result, reason = self._run_plan(stamp, plan, guard)
            record.update(result=result, reason=reason)
            self.counters[result] += 1
        keys = self._flush_extra()
        if self.failures:
            raise OSError("探索输入发送失败，请检查 teacher/exploration.jsonl。")
        self.rise.accept(record, keys, bgr, scene["view"] if guard["result"]!="blocked" else None)
        if self.explorer.local and guard["result"]!="blocked":
            self.explorer.guide.local.accept(record,keys,scene["view"])
        if self.watch and not record.get("rise"):
            self.watch.accept(record,guard,keys)
        if self.pressure and not record.get("rise"):
            self.pressure.accept(record,guard,keys)
        if self.teacher:
            # Credit closes after this frame’s receipts. Only a later authorized
            # ordinary draw can see newly published practice instructions.
            then = perf_counter_ns()
            self.teacher.observe(stamp, recent, guard, record, keys)
            self.learning_cost.append(begin_cost + perf_counter_ns() - then)
        self.last_plan = record

    def _flush_extra(self):
        with self.lock:
            rows, self.extra = self.extra, deque()
        for row in rows:
            self.extra_log.write(json.dumps(row, ensure_ascii=False, allow_nan=False,
                                           separators=(",", ":"))+"\n")
        self.extra_log.flush()
        return [row for row in rows if row["kind"] == "key"]

    def close(self):
        try:
            stats = super().close()
            self._flush_extra()
        finally:
            self.extra_log.close()
        stats["exploration"] = dict(mode=self.mode, version=self.policy_version, arena=self.profile, keymap=KEYMAP,
                                    rise_version=knockdown.VERSION,
                                    auto_escape=self.explorer.auto_escape,
                                    seed=self.explorer.seed, counts=dict(self.counters),
                                    held_at_end=list(self.keys))
        if self.warning_model:
            stats["exploration"]["warning_model"] = self.warning_model
        if self.explorer.guide:
            stats["exploration"]["wall_plan"] = self.explorer.guide.plan
        if self.explorer.approach:
            stats["exploration"]["approach_version"] = approach_policy.VERSION
        if self.opening is not None:
            stats["exploration"]["opening"] = self.opening
        if self.pressure:
            from .guard_latency import distribution
            stats["exploration"].update(pressure_version=PRESSURE_VERSION,pressure_cost=distribution(self.pressure_cost))
        if self.clip:
            from .guard_latency import distribution
            stats["exploration"].update(peril_version=PERIL_VERSION,peril_cost=distribution(self.clip_cost))
        if self.explorer.motion_cue:
            from .guard_latency import distribution
            stats["exploration"].update(**self.motion_meta,
                                        motion_cost=distribution(self.motion_cost),
                                        motion_choice_cost=distribution(self.motion_choice_cost))
        if self.teacher:
            from .guard_latency import distribution
            stats["exploration"]["teacher"] = self.teacher.finish()
            stats["exploration"]["teacher_cost"] = distribution(self.learning_cost)
            stats["exploration"]["counter_cost"] = distribution(self.counter_cost)
        if self.keys:
            raise OSError(f"探索按键未能松开，请手动松开 {self.keys}。")
        return stats

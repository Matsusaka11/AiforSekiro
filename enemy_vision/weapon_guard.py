"""Single defense owner and release safety for the foreground controller."""
from .guard_control import GuardControl, MS
from .reflection_guard import ROLE, SharedStudent, decision, validate_profile
from .weapon_geometry import Geometry

# Independent 200 ms watchdog and 50 ms frame timeout stay in GuardControl.
RELEASE_NS = 180 * MS


class WeaponGuard(GuardControl):
    observe_paused = True

    def __init__(self, journal, *, reflection, notify=None, guard_uid=None, **options):
        binding = "right-mouse" if getattr(options.get("backend"), "live", False) else "simulate"
        validate_profile(reflection, reflection["boss"], binding)
        self.reflection = reflection
        student = SharedStudent(reflection["boss"])
        self.driver = None
        if reflection["mode"]=="specialist":
            from .specialist_control import open_driver
            if guard_uid in student.excluded:
                raise ValueError("专属防御不能在共享网络训练场次上实发。")
            self.driver = open_driver(journal.parent,reflection,guard_uid,recording=True)
        self.notify, self.last_notification = notify, 0
        self.geometry = self.prediction = None
        self.last_plan = None
        super().__init__(journal, policy=student, **options)

    def _decide(self, stamp, bgr, recent):
        if self.geometry is None:
            self.geometry = Geometry()
        row = self.geometry.observe(stamp, bgr, recent)
        self.observation = row
        self.prediction = decision(self.policy.observe(stamp, row, bgr), self.reflection, row)
        if self.driver is not None:
            with self.lock:
                serial = getattr(self.backend,"generation",None)
                enabled = not self.backend.live or self.backend.armed is True
            self.driver.predict(stamp,self.prediction,self.policy.current,self.clock,serial,enabled)
        with self.lock:
            if self.held:
                now = self.clock()
                if self.prediction["guard_abstention"] or now - self.pressed_ns >= RELEASE_NS:
                    return "release"
                return "wait"
            return "press" if self.prediction["student_suggest"] else "wait"

    def _emit(self, ref, kind, request, start, decision, reason=None):
        super()._emit(ref, kind, request, start, decision, reason)
        event = self.pending[-1]
        if self.backend.live:
            event["authorization"] = getattr(self.backend, "generation", 0)
            event["armed"] = getattr(self.backend, "armed", False)
            if getattr(self.backend, "auto_foreground", False) is True:
                event["auto_foreground"] = True
            reason = getattr(self.backend, "transition", None)
            event["authorization_reason"] = reason if isinstance(reason, str) else None
        if kind == "decision":
            event.update(self.prediction)
        if self.driver is not None:
            self.driver.finish(event)
        if event["result"] == "blocked" and kind == "skip":
            self.geometry = None

    def flush(self):
        super().flush()
        if self.notify is not None and self.backend.live:
            # Console output must never hold the input lock or delay the watchdog.
            with self.lock:
                serial = self.backend.generation
                armed, reason = self.backend.armed, self.backend.transition
            if serial != self.last_notification:
                self.last_notification = serial
                self.notify(armed, reason)

    def close(self):
        stats = super().close()
        stats.update(policy="weapon_live", model_sha256=self.policy.file_digest, cutoff=self.policy.cutoff,
                     hold_target_ms=RELEASE_NS // MS, one_shot=False,
                     student_type=ROLE, reflection=self.reflection)
        if self.driver is not None:
            stats.update(shared_sha256=self.policy.file_digest, model_sha256=self.driver.net.digest,
                         cutoff=self.driver.net.info["cutoff"])
        return stats

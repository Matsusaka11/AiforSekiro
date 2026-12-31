"""Specialist routing, ownership and input interlocks with a fake backend."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call,patch

import numpy as np

from .control_fixtures import OfflineControlCase
from . import encounters, reflection_guard as shared, specialist_guard as weights
from . import specialist_control as control, teacher_live as live
from .guard_control import MS
from . import test_auto_training as routes
from .test_combat_filter import combat
from .test_recording import shot
from .test_reflection_guard import fake_input
from .test_specialist_guard import package
from .weapon_guard import WeaponGuard


METRICS = dict(references=20,matched=12,unmatched_per_min=4.)


@unittest.skipUnless(shared.EXPORT.is_file(),"requires shared guard")
class ControlTests(OfflineControlCase):
    mock_capture = routes.RoutingTests.mock_capture

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))/"outputs"
        self.enterContext(patch.object(encounters,"ROOT",self.root))
        self.folder = self.root/"teacher-live"/"trial"/"teacher"
        self.folder.mkdir(parents=True)
        self.actor = encounters.PRIMARY["emma"]
        self.path = weights.location("emma","front",None)
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(package(metrics=METRICS))
        self.plan = shared.profile("emma",dict(target_id=self.actor),binding="right-mouse",marker="front",
                                   controller=control.select("emma","front",None))
        self.backend = fake_input()
        self.now = 0

    def controller(self,uid="live"):
        return WeaponGuard(self.folder/"actions.jsonl",reflection=self.plan,guard_uid=uid,
                           backend=self.backend,clock=lambda:self.now)

    def tick(self,ctrl,t,*,shared_high=False,lock=True):
        frame = dict(shot(t,t),image=f"{t:08d}.jpg",run_id="live",target_id=self.actor)
        self.now = (t+4)*MS
        obs = dict(visual={"lock":(480,225) if lock else None},world=None,pairing="missing",continuous=True)
        ctrl.policy.current = np.zeros((12,166),np.float32)
        answer = dict(score=.99 if shared_high else .01,suggest=shared_high)
        with patch.object(ctrl.policy,"observe",return_value=answer),patch(
                "enemy_vision.weapon_guard.Geometry.observe",return_value=obs):
            ctrl.observe(frame,combat(),[])
        return ctrl.decision

    def test_strict_trial_requires_a_calibrated_package_even_on_a_new_opponent(self):
        self.mock_capture([self.actor]*5+[encounters.MONK],postflight=True)
        self.enterContext(redirect_stderr(StringIO()))
        for raw in (b"damaged",package(calibrated=False),package(),
                    package(metrics=dict(METRICS,unmatched_per_min=6.01)),
                    package(boss="monk",metrics=METRICS),package(metrics=METRICS)):
            self.path.write_bytes(raw)
            with self.assertRaises(SystemExit):
                live.main(["--live","--marker","front","--specialist-only"])
        self.records.assert_not_called()
        self.assertFalse((self.folder/weights.OPENING).exists())

    def test_auto_does_not_treat_damaged_or_foreign_weights_as_a_cold_start(self):
        invalid = (b"damaged", package(), package(metrics=dict(METRICS,unmatched_per_min=6.01)),
                   package(boss="monk",metrics=METRICS),package(marker="unknown",metrics=METRICS),
                   package(speed=1.,metrics=METRICS))
        self.mock_capture([self.actor]*len(invalid))
        self.enterContext(redirect_stderr(StringIO()))
        for raw in invalid:
            self.path.write_bytes(raw)
            with self.assertRaises(SystemExit):
                live.main(["--live","--marker","front","--specialist"])
        self.records.assert_not_called()

    def test_auto_reselects_after_each_switch_and_never_uses_another_fights_guard(self):
        cold = weights.location("monk","front",None)
        cold.parent.mkdir(parents=True)
        cold.write_bytes(package(boss="monk",calibrated=False))
        actors = [self.actor,encounters.MONK,encounters.PRIMARY["true_monk"],
                  encounters.TARGETS["monkeys"][0],encounters.PRIMARY["dragon"],self.actor]
        self.mock_capture(actors)
        live.main(["--live","--marker","front","--specialist"])
        expected = ["calibrated","uncalibrated","no_package","special_objective","special_objective","calibrated"]
        for actor,reason,record in zip(actors,expected,self.records.call_args_list,strict=True):
            opts = record.kwargs
            boss = encounters.key(actor)
            spec,route = opts["reflection"],opts["routing"]
            self.assertEqual(route["guard_selection"],dict(requested="specialist",reason=reason))
            self.assertEqual(spec["binding"],"simulate" if reason=="special_objective" else "right-mouse")
            self.assertEqual(spec["mode"],"specialist" if boss=="emma" else "shared")
            self.assertEqual("controller" in spec,boss=="emma")
            self.assertEqual(spec["cutoff"],.7 if boss=="emma" else shared.CUTOFF)
            self.assertEqual(Path(route["score_store"]).parent,encounters.bank(boss))
            self.assertEqual(route["specialist"],False)  # motion choices, independent of guard
        self.assertTrue(all(reader.closed for reader in self.readers))

    def test_every_regular_form_can_use_its_own_calibrated_specialist(self):
        actors = []
        for boss, targets in encounters.TARGETS.items():
            actors.extend(targets)
            if shared.supports_combat(boss):
                path = weights.location(boss,"front",1.25)
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(package(boss=boss,speed=1.25,metrics=METRICS))
        self.mock_capture(actors)
        live.main(["--live","--marker","front","--speed","1.25","--specialist"])
        for actor,record in zip(actors,self.records.call_args_list,strict=True):
            boss = encounters.key(actor)
            spec = record.kwargs["reflection"]
            self.assertEqual(spec["first_target"],actor)
            if shared.supports_combat(boss):
                self.assertEqual(spec["controller"],control.select(boss,"front",1.25))
                self.assertEqual(spec["binding"],"right-mouse")
                self.assertEqual(spec["score_sources"],dict(guard="specialist",approach="shared",exploration="shared"))
            else:
                self.assertEqual(spec["binding"],"simulate")
                self.assertNotIn("controller",spec)

    def test_check_can_start_with_no_matching_specialist_and_does_not_create_banks(self):
        for name in ("SekiroWindow","capture_class","check_installation","_WinAPI","ClientArea","qpc_offset_ns"):
            self.enterContext(patch.object(live,name))
        self.enterContext(patch.object(live,"_field_plan",return_value=None))
        self.enterContext(patch.object(live,"record",side_effect=AssertionError("unexpected recording")))
        before = set(self.root.rglob("*"))
        with redirect_stdout(StringIO()) as log:
            live.main(["--check","--marker","front","--speed","1.25","--specialist"])
        self.assertIn("专属防御 0 个，共享防御 17 个，仅观察 2 个，不可启动 0 个",log.getvalue())
        with redirect_stdout(StringIO()),self.assertRaisesRegex(ValueError,"没有与当前"):
            live.main(["--check","--marker","front","--speed","1.25","--specialist-only"])
        self.path.write_bytes(b"damaged")
        with redirect_stdout(StringIO()),self.assertRaisesRegex(ValueError,"永真"):
            live.main(["--check","--marker","front","--specialist"])
        self.assertEqual(set(self.root.rglob("*")),before)

    def test_stop_and_duration_override_automatic_selection(self):
        self.mock_capture([self.actor,encounters.MONK,encounters.PRIMARY["owl"]])
        live.main(["--simulate","--marker","front","--specialist","--seconds","1"])
        self.assertEqual(self.records.call_count,1)
        from . import teacher_stream
        review = teacher_stream._StopSignal.reviewing

        def stop_in_review(signal):
            teacher_stream.request_guard_stop(signal.root)
            return review(signal)

        with patch.object(teacher_stream._StopSignal,"reviewing",stop_in_review):
            live.main(["--live","--marker","front","--specialist"])
        self.assertEqual(self.records.call_count,2)
        self.assertFalse(self.readers[2].closed)

    def test_ineligible_or_replaced_snapshot_cannot_drive(self):
        for uid in ("earlier","validation"):
            with self.assertRaises(ValueError):
                self.controller(uid)
        self.path.write_bytes(package(metrics=METRICS,cutoff=.82))
        with self.assertRaisesRegex(ValueError,"开场权重"):
            self.controller()
        self.assertFalse((self.folder/weights.OPENING).exists())
        self.backend.send.assert_not_called()

    def test_prior_observer_only_weights_cannot_be_activated(self):
        model = weights.Network.load(self.path.read_bytes(),"emma","front",None)
        old = dict(model.info["scope"],version=weights.OBSERVER_VERSION,shadow_only=True)
        old.pop("activation")
        raw = weights.encode(dict(model.info,scope=old),model.layers)
        archive = weights.Network.load(raw,"emma","front",None,archived_observer=True)
        with self.assertRaises(ValueError):
            control.Driver(archive,"live")
        self.path.write_bytes(raw)
        with self.assertRaises(ValueError):
            control.select("emma","front",None)

    def test_only_specialist_can_press_and_missing_lock_releases(self):
        ctrl = self.controller()
        try:
            with patch.object(weights.Network,"forecast",return_value=(.99,np.eye(13,dtype=np.float32)[-1])):
                for t in (100,120):
                    event = self.tick(ctrl,t,shared_high=True)
                    self.assertTrue(event["base_suggest"])
                    self.assertEqual(event["request"],"wait")
                    self.assertEqual(event["student_score"],0.)
            self.backend.send.assert_not_called()
            first = self.tick(ctrl,140)
            self.assertEqual(first["request"],"press")
            self.assertFalse(first["base_suggest"])
            self.assertEqual(shared.policy_score(first),.01)
            self.assertTrue(ctrl.held)
            missing = self.tick(ctrl,160,lock=False)
            self.assertEqual(missing["guard_abstention"],"no_lock_or_geometry")
            self.assertEqual(missing["request"],"release")
            self.assertFalse(ctrl.held)
        finally:
            cfg = ctrl.close()
        self.assertEqual(cfg["model_sha256"],self.plan["controller"]["model"])
        self.assertEqual(cfg["shared_sha256"],shared.WEIGHT_SHA256)
        self.assertEqual(self.backend.send.call_args_list,[call(True),call(False)])

    def test_blocked_press_is_never_queued_or_charged_to_new_authorization(self):
        ctrl = self.controller()
        try:
            self.backend.blocked_reason.side_effect = [None,"focus_lost"]
            blocked = self.tick(ctrl,100)
            self.assertEqual(blocked["result"],"blocked")
            self.backend.send.assert_not_called()
            self.backend.blocked_reason.side_effect = None
            self.backend.generation += 1
            good = self.tick(ctrl,120)
            self.assertEqual(good["result"],"sent")
            self.backend.blocked_reason.return_value = "focus_lost"
            ctrl.supervise()
            self.assertFalse(ctrl.held)
            self.assertEqual(self.backend.send.call_args_list,[call(True),call(False)])
        finally:
            ctrl.close()

    def test_stale_or_unarmed_predictions_never_press(self):
        ctrl = self.controller()
        try:
            self.backend.armed = False
            self.backend.blocked_reason.return_value = "modifier_pressed"
            paused = self.tick(ctrl,100)
            self.assertFalse(paused["student_suggest"])
            self.backend.armed = True
            self.backend.blocked_reason.return_value = None
            original = ctrl.driver.net.forecast
            def delayed(window):
                result = original(window)
                self.now += 55*MS
                return result
            with patch.object(weights.Network,"forecast",side_effect=delayed):
                old = self.tick(ctrl,120)
            self.assertEqual(old["result"],"blocked")
            self.assertEqual(old["reason"],"stale_frame")
            self.assertFalse(old["student_suggest"])
            self.backend.send.assert_not_called()
        finally:
            ctrl.close()

    def test_hold_cooldown_shutdown_and_emergency_release(self):
        ctrl = self.controller()
        try:
            for t in range(100,281,20):
                self.tick(ctrl,t)
            self.assertEqual(self.backend.send.call_args_list,[call(True),call(False)])
            self.tick(ctrl,300)
            self.assertFalse(ctrl.held)
            self.tick(ctrl,320,lock=False)
            self.tick(ctrl,340)
            self.assertTrue(ctrl.held)
            self.now += 51*MS
            ctrl.supervise()
            self.assertFalse(ctrl.held)
            self.assertEqual(self.backend.send.call_args_list,[call(True),call(False)]*2)
        finally:
            self.assertFalse(ctrl.close()["held_at_end"])

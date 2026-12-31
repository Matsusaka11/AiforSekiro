"""Knockdown recovery tests with synthetic telemetry, images, and a mock device."""
from collections import deque
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from .control_fixtures import OfflineControlCase
from . import combat_review, exploration_feedback, exploration_memory, exploration_review, guard_report, knockdown
from .arena import MONK, locate
from .exploration import Explorer, UNCERTAIN_RED
from .exploration_insights import draw_changes
from .exploration_learning import RoundTeacher, empty_totals
from .exploration_policy import OPENING
from .explore_guard import ExploreGuard
from .explore_input import buttons
from .guard_control import MS
from .guard_latency import lines
from .knockdown import Rise, background, camera_shift
from .test_arena_local import field, step
from .test_combat_filter import combat
from .test_exploration import scene, view
from .test_exploration_learning import sample
from .test_recording import shot


def textured():
    image = combat()
    image[80:440] = np.random.default_rng(66).integers(0, 150, (360,960,3), dtype=np.uint8)
    return image


class DetectionTests(TestCase):
    def setUp(self):
        self.rise = Rise()
        self.assertIsNone(self.rise.observe(shot(0,100), [sample(100)], 1))

    def test_inclusive_fraction_of_maximum_even_from_partial_health(self):
        for hp, drop, expected in ((1000,299,False),(590,300,True),(450,200,False),(620,500,True)):
            self.rise.reset()
            self.rise.observe(shot(0,100), [sample(100,wolf_hp=hp)], 1)
            hit = self.rise.observe(shot(1,120), [sample(110,wolf_hp=hp-drop),sample(120,wolf_hp=hp-drop)], 1)
            self.assertEqual(bool(hit),expected)
            if expected:
                self.assertEqual(hit,dict(hit_ns=110*MS,loss=drop,max_hp=1000))

    def test_two_smaller_hits_do_not_add_up(self):
        self.assertIsNone(self.rise.observe(shot(1,120),
                          [sample(110,wolf_hp=830),sample(120,wolf_hp=620)], 1))

    def test_pending_read_between_confirmed_values_is_never_used_as_hp(self):
        unconfirmed = sample(110,wolf_hp=1,coordinate_status="pending")
        hit = self.rise.observe(shot(1,120),[unconfirmed,sample(120,wolf_hp=700)],1)
        self.assertEqual(hit, dict(hit_ns=120*MS,loss=300,max_hp=1000))
        other = Rise()
        other.observe(shot(0,100),[sample(100)],1)
        self.assertIsNone(other.observe(shot(1,120),[unconfirmed,sample(120)],1))

    def test_never_look_past_capture_or_use_incomplete_reads(self):
        frame = dict(shot(1,120),capture_start_ns=112*MS)
        past, future = sample(108), sample(116,wolf_hp=500)
        self.assertIsNone(self.rise.observe(frame, [past, future], 1))
        self.assertEqual(self.rise.observe(shot(2,140),[past,future],1)["hit_ns"],116*MS)
        for update in (dict(sample_end_ns=121*MS),dict(coordinate_status="pending"),
                       dict(segment=2),dict(wolf_max_hp=999),dict(wolf_hp=None),
                       dict(wolf_hp=0),dict(sample_start_ns=-1)):
            self.setUp()
            self.assertIsNone(self.rise.observe(shot(1,120), [dict(sample(120,wolf_hp=500),**update)], 1))

    def test_no_rearming_on_old_drop_gap_or_refill(self):
        for auth, t in ((2,120),(1,128),(1,180)):
            self.setUp()
            self.assertIsNone(self.rise.observe(shot(1,t),[sample(t,wolf_hp=500)],auth))
        for new, auth, next_read in ((shot(2,140),1,sample(140)),
                        (shot(2,140),2,sample(140,wolf_hp=500)),
                        (dict(shot(2,140),segment=2),1,dict(sample(140,wolf_hp=500),segment=2)),
                        (shot(2,175),1,sample(175,wolf_hp=500))):
            self.setUp()
            self.assertTrue(self.rise.observe(shot(1,120), [sample(120,wolf_hp=500)],1))
            self.assertIsNone(self.rise.observe(new,[next_read],auth))

    def test_no_hidden_retrigger_or_empty_receipt(self):
        for t in range(120, 1700, 20):
            f = shot(t//20,t)
            hit = self.rise.observe(f,[sample(t,wolf_hp=700)],1)
            if t == 500:
                plan = self.rise.plan(f,None,view(),t*MS)
                self.assertEqual(plan["phase"],"ready")
                with self.assertRaises(ValueError):
                    self.rise.accept(dict(action="rise",result="sent",rise=plan), [], None, view())
                self.assertEqual(self.rise.attempts,0)
            if t == 900:
                self.assertEqual(self.rise.plan(f,None,view(),t*MS)["phase"],"protect")
        self.assertIsNone(hit)

    def test_visual_reference_excludes_enemy_hud_and_minor_shake(self):
        image = textured()
        before = background(image)
        other = np.roll(image, 8, axis=1)
        other[:,250:710] = 253
        other[:75] = 0
        other[440:] = 0
        self.assertIs(camera_shift(before, background(other)),False)
        self.assertIs(camera_shift(before, background(np.roll(image,60,axis=1))),True)
        self.assertIsNone(camera_shift(before, background(combat())))
        self.assertIsNone(camera_shift(None, before))


class PolicyTests(TestCase):
    def test_confirmed_refill_protects_teacher_only_and_expires(self):
        boundary = 104*MS-100
        before = [sample(92,wolf_hp=301),sample(96,wolf_hp=1,coordinate_status="pending"),
                  sample(100,wolf_hp=1)]
        after = [sample(t,2,track_start_ns=boundary) for t in (104,108,112)]
        frame = dict(shot(0,112),segment=2,episode=2,track_start_ns=boundary)
        next_frame = dict(frame,frame=1,source_ns=951*MS,capture_start_ns=951*MS)
        self.assertEqual(knockdown.refill_mask([frame,next_frame],before+after),{0})
        self.assertIsNone(knockdown.refill_hit(dict(frame,capture_start_ns=103*MS),before+after))
        ctrl = Rise()
        ctrl.observe(shot(0,92),before[:1],1)
        ctrl.observe(shot(1,100),before,1)
        self.assertIsNone(ctrl.observe(frame,before+after,1))
        teacher = RoundTeacher(keep_rows=True)
        weights = teacher.begin(2)
        p = dict(frame=0,authorization=1,guard_seq=0,lock=(480,200),sample_ns=112*MS,
                 choice="wait",context="near",result="idle",probabilities=weights["near"],
                 decision_ns=116*MS,rise_version=knockdown.VERSION)
        g = dict(result="wait",armed=True,binding="right-mouse",timeline="live",
                 authorization=1,position_sample_ns=112*MS,seq=0,request="wait")
        teacher.observe(frame,before+after,g,p,[])
        self.assertEqual(teacher.rows[0]["exclusion"],"heavy_refill")
        self.assertNotIn("reward",teacher.rows[0])
        self.assertEqual(teacher.totals,empty_totals())
        for replacement in (dict(wolf_hp=300),dict(coordinate_status="pending"),
                            dict(sample_end_ns=90*MS),dict(segment=3)):
            history = [dict(before[0],**replacement)]+before[1:]+after
            self.assertIsNone(knockdown.refill_hit(frame,history))
        moved = [dict(after[0],wolf_xyz=[0.,0.,0.])]+after[1:]
        self.assertIsNone(knockdown.refill_hit(frame,before+moved))

    def test_independent_of_peril_wall_plan_and_random_draws(self):
        self.assertEqual(buttons("rise",None),("space",))
        with self.assertRaises(ValueError):
            buttons("rise","W")
        info = dict(phase="ready", attempts=0)
        for ctrl in (Explorer(0,weights=OPENING,auto_escape=False),
                     Explorer(0,weights=OPENING,wall_plan=field())):
            ctrl.step(**scene(20))
            ctrl.pending = (0,dict(choice="jump"),0)
            rng = ctrl.rng.getstate()
            plan = ctrl.step(**scene(40,score=.25,lock=None,rise=info))
            self.assertEqual(plan["action"],"rise")
            self.assertIsNone(plan["choice"])
            self.assertNotIn("roll",plan)
            self.assertIsNone(ctrl.pending)
            self.assertEqual(rng,ctrl.rng.getstate())
            for t,change in enumerate((dict(guard=True),dict(warn=.8),dict(duplicate=True),
                                      dict(view=None),dict(sample_ns=None),dict(warn=UNCERTAIN_RED)),3):
                self.assertIsNone(ctrl.step(**scene(20*t,rise=info,**change))["action"])

    def test_hit_cancels_old_pending_escape_without_learning_a_blocked_direction(self):
        ctrl = Explorer(123,weights=OPENING,wall_plan=field())
        step(ctrl,20)
        guide = ctrl.guide
        guide.local.pending = (1,2,3)
        plan = step(ctrl,40,rise=dict(phase="protect",attempts=0),busy=True,
                    ongoing=dict(action="escape",move="W"))
        self.assertTrue(plan["cancel"])
        self.assertNotIn("movement_check",plan)
        self.assertIsNone(guide.local.pending)
        self.assertFalse(guide.local.failed)
        self.assertNotIn("wall",plan)

    def test_wall_outcome_during_knockdown_is_not_a_route_label(self):
        from .test_arena_local import OutcomeTests
        fs,ss,gs,journal,cfg = OutcomeTests().record(damage=True)
        plans = [p for p in journal if p["kind"]=="plan"]
        plans[0]["rise_version"] = cfg["exploration"]["rise_version"] = knockdown.VERSION
        for f,g,p in zip(fs,gs,plans,strict=True):
            if 1500*MS <= f["source_ns"] < 2900*MS:
                g["rise_hit_ns"] = 1500*MS
                p.pop("wall",None)
                p["rise"] = dict(hit_ns=1500*MS,loss=30,max_hp=100,attempts=0,outcome=None)
        rows,report = exploration_review.review(fs,ss,gs,journal,cfg)
        self.assertEqual(rows[0]["exclusion"],"knockdown")
        self.assertEqual(report["footprint"]["local"]["routes"],[])
        self.assertEqual(report["wall_guide"]["route_feedback"],dict(unconfirmed=1))

    def test_teacher_skips_choices_during_recovery_and_keeps_earlier_credit(self):
        for start, why in ((102, "knockdown"), (200, None)):
            teacher = RoundTeacher(keep_rows=True)
            weights = teacher.begin(1)
            for t in range(100,800,20):
                p = dict(frame=t, authorization=1, guard_seq=t, lock=(480,200),
                         sample_ns=t*MS, choice="wait", context="near", result="idle",
                         probabilities=weights["near"], decision_ns=(t+4)*MS)
                if t >= start:
                    p["rise"] = dict(hit_ns=start*MS)
                elif t > 100:
                    p["choice"] = None
                g = dict(result="wait", armed=True, binding="right-mouse",timeline="live",
                         authorization=1,position_sample_ns=t*MS,seq=t,request="wait")
                teacher.observe(shot(t,t),[sample(t,wolf_hp=700 if t>=start else 1000)],g,p,[])
            teacher.finish()
            self.assertEqual(len(teacher.rows),1)
            self.assertEqual(teacher.rows[0]["exclusion"],why)
            self.assertEqual("reward" in teacher.rows[0], why is None)


class ControllerTests(OfflineControlCase):
    """Run the real key interlock, teacher and reconstruction on a mock device."""

    def exercise(self, *, camera="still", travel=0., guard_ms=None, wall=False, interrupt=False):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        run = Path(temp.name)
        folder = run/"teacher"
        folder.mkdir()
        (run/"student").mkdir()
        from .reflection_guard import profile
        spec = profile("monk",dict(target_id=MONK),binding="right-mouse")
        def should_guard(f,*_):
            guard = f["source_ns"]//MS == guard_ms
            return dict(score=.8 if guard else .01,suggest=guard)
        self.enterContext(patch("enemy_vision.reflection_guard.SharedStudent.observe",side_effect=should_guard))
        def geometry(f,*_):
            return dict(world=dict(sample_ns=f["source_ns"]),visual={},pairing="ok")
        self.enterContext(patch("enemy_vision.weapon_guard.Geometry.observe",side_effect=geometry))
        device = Mock(binding="right-mouse",live=True,generation=1,armed=True,
                      toggle=True,auto_foreground=True,transition="ready")
        device.blocked_reason.return_value = None
        clock = [0]
        def tick():
            # Edges within one picture are ordered, including the safety
            # release of Space just before a student's new guard press.
            clock[0] += 100
            return clock[0]
        c = ExploreGuard(folder/"actions.jsonl",reflection=spec,backend=device,learning=empty_totals(),
                         target=MONK,seed=7,clock=tick,wall_plan=field() if wall else None)
        raw = combat() if camera=="unreadable" else textured()
        second = raw.copy()
        if camera=="shift":
            second[80:440] = np.roll(raw[80:440],60,axis=1)
        second[110:375,360:600] = 220
        samples = []
        for image in (raw,second):
            _, data = cv2.imencode(".jpg", image)
            samples.append((data.tobytes(),cv2.imdecode(data,cv2.IMREAD_COLOR)))
        frames, states, recent = [], [], deque(maxlen=96)
        try:
            for i,t in enumerate(range(100,1480,20)):
                # The exact threshold is first hit at t=120. Position changes
                # starting at t=600 are visible only after the first receipt.
                x = travel if t>=600 else 0.
                for j in range(t-16,t+1,4):
                    s = sample(j,wolf_hp=700 if j>=120 else 1000, target_id=MONK,
                               wolf_xyz=[x,0.,0.],enemy_xyz=[x+1.5,0.,0.],wolf_velocity=[0.,0.,0.])
                    states.append(s)
                    recent.append(s)
                f = dict(shot(i,t),target_id=MONK,image=f"{i:08}.jpg")
                frames.append(f)
                data,pixels = samples[int(t>=600)]
                (run/"student"/f["image"]).write_bytes(data)
                clock[0] = (t+5)*MS
                if interrupt and t>=540:
                    device.armed = False
                    device.generation = 2
                    device.blocked_reason.return_value = "paused"
                observed = scene(t,lock=None,score=.8 if t==guard_ms else .01,view=locate(MONK,s["wolf_xyz"],s["enemy_xyz"]))
                with patch("enemy_vision.explore_guard.observe_scene",return_value=observed):
                    c.observe(f,pixels,recent)
        finally:
            cfg = c.close()
        guards, journal = lines(folder/"actions.jsonl"), lines(folder/"exploration.jsonl")
        guard_report.audit(dict(run_id=frames[0]["run_id"],guard_test=cfg),frames,folder/"actions.jsonl",replay=False)
        rows, report = exploration_review.review(frames,states,guards,journal,cfg)
        self.assertTrue(all(q["exclusion"]=="knockdown" for q in rows))
        self.assertFalse(cfg["exploration"]["held_at_end"] or cfg["held_at_end"])
        actual, graded = exploration_memory.reconstruct(frames, states, guards, journal, cfg, images=run)
        self.assertEqual(actual,cfg["exploration"]["teacher"])
        self.assertEqual(graded,[])
        self.assertEqual(draw_changes(journal,cfg["exploration"])["total"],0)
        self.assertTrue(all(q["action"]=="rise" and not q.get("choice") for q in journal if q.get("action")))
        trials,_,_ = combat_review.feedback(frames,states,guards,replay=False,toggle=True)
        if guard_ms is not None:
            self.assertEqual(len(trials),1)
            self.assertEqual(trials[0]["learning_exclusion"],"knockdown")
            self.assertFalse(trials[0]["observations"])
        keys = [e for e in journal if e["kind"]=="key"]
        self.calls = [q for q in device.mock_calls if q[0] in ("send_extra","send")]
        self.assertEqual([q.args for q in device.send_extra.call_args_list],
                         [("space",k["down"]) for k in keys])
        self.inputs = frames,states,guards,journal,cfg
        self.images = run
        self.presses = [q for q in journal if q["kind"]=="plan" and q["result"]=="sent"]
        return report["rise"]

    def test_two_separate_taps_with_receipt_based_delay(self):
        outcome = self.exercise()
        self.assertEqual((outcome["first"],outcome["retry"]),(1,1))
        self.assertEqual(outcome["after_first"],dict(still=1))
        self.assertEqual(outcome["after_retry"],dict(still=1))
        self.assertEqual(len(self.presses),2)
        a,b = self.presses
        self.assertGreaterEqual(a["source_ns"],(120+knockdown.FIRST_MS)*MS)
        self.assertGreaterEqual(b["source_ns"]-b["rise"]["receipt_ns"],knockdown.CHECK_MS*MS)

    def test_motion_and_background_change_prevent_retry(self):
        result = self.exercise(camera="shift",travel=1.,wall=True)
        self.assertEqual(result["after_first"],dict(shifted=1))
        self.assertEqual((result["first"],result["retry"]),(1,0))

    def test_lock_pan_alone_does_not_confirm_response(self):
        result = self.exercise(camera="shift",travel=.04,wall=True)
        self.assertEqual(result["after_first"],dict(pan_only=1))
        self.assertEqual(result["retry"],1)

    def test_no_blind_retry_on_unreadable_background_or_after_interruption(self):
        self.assertEqual(self.exercise(camera="unreadable")["after_first"],dict(unknown=1))
        self.assertEqual(len(self.presses),1)
        result = self.exercise(interrupt=True)
        self.assertEqual(result["after_first"],dict(interrupted=1))
        self.assertEqual(result["retry"],0)

    def test_real_guard_owns_actuator_but_is_not_a_learning_trial(self):
        result = self.exercise(guard_ms=460)
        self.assertEqual(result["ungraded_guards"],1)
        self.assertEqual(result["first"],1)
        self.assertGreater(self.presses[0]["source_ns"],(460+180)*MS)

    def test_guard_interrupts_an_active_tap_and_releases_space_first(self):
        result = self.exercise(guard_ms=500)
        self.assertEqual(self.calls[:4], [call.send_extra("space",True),call.send_extra("space",False),
                                         call.send(True),call.send(False)])
        self.assertEqual(result["ungraded_guards"],1)

    def test_report_shows_the_frames_of_both_attempts(self):
        result = self.exercise()
        frames,_,guards,journal,_ = self.inputs
        data = knockdown.summary((q for q in journal if q["kind"]=="plan"),guards,include_cases=True)
        self.assertEqual(result,{k:v for k,v in data.items() if k!="cases"})
        text = exploration_feedback.rise_text(data,{f["frame"]:f for f in frames},
                    lambda f,label: f'{label}-{f["frame"]}')
        for case in data["cases"]:
            self.assertIn(f'发现掉血-{case["frame"]}',text)
            self.assertEqual(len(case["taps"]),2)
            for caption,tap in zip(("首按","补按"),case["taps"]):
                self.assertIn(f'{caption}决策-{tap["frame"]}',text)
                self.assertIn(f'{caption}后观察-{tap["checked_frame"]}',text)

    def test_reject_forged_retry_different_hp_and_mixed_actions(self):
        self.exercise()
        frames,states,guards,journal,cfg = self.inputs
        for field_name,value in (("choice","attack"),("move","W"),("action","step")):
            broken = deepcopy(journal)
            next(q for q in broken if q.get("action")=="rise")[field_name] = value
            with self.assertRaises(ValueError):
                exploration_review.audit(frames,guards,broken,cfg)
        fake = deepcopy(journal)
        next(q for q in fake if q.get("state")=="rise_retry")["rise"]["travel"] = 900.
        with self.assertRaises(ValueError):
            exploration_memory.reconstruct(frames,states,guards,fake,cfg,images=self.images)
        with self.assertRaises(ValueError):
            exploration_memory.reconstruct(frames,[dict(q,wolf_hp=1000) for q in states],
                                           guards,journal,cfg,images=self.images)

"""Synthetic streams and mocked Win32 only. No game or system input."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import teacher_live, teacher_stream, test_guard_input
from .arena import BOUNDS, ESCAPE_STEP, S, TARGET, locate, margins
from .explore_guard import ExploreGuard
from .explore_input import WindowsExplorer, buttons
from .exploration import ESCAPE_COOLDOWN_MS, UNCERTAIN_RED, Explorer, observe_scene
from .exploration_policy import KEYMAP, OPENING
from .exploration_review import review
from .guard_control import MS
from .guard_input import InterlockChanged, WAITING_FOREGROUND
from .test_combat_filter import combat
from .test_teacher_live import Simulated, rows
from .test_recording import shot, state


def point(u, v):
    return ((u-v)*S, 54., (u+v)*S)


def view(u=90., v=247., distance=1.5, velocity=None):
    return locate(TARGET, point(u, v), point(u+distance, v), velocity)


def scene(t, **overrides):
    item = dict(now=t*MS, segment=1, view=view(), score=.01, lock=(480., 200.),
                axis=True, warn=0., closing=0., height=0., threat=0., sweep=False,
                sample_ns=t*MS)
    item.update(overrides)
    return item


class ArenaTests(unittest.TestCase):
    def test_normals_and_camera_depend_on_facing(self):
        u = BOUNDS[0]+2.
        toward_center = view(u)
        self.assertAlmostEqual(toward_center.clearance, 2.)
        self.assertAlmostEqual(toward_center.back, -1.2)
        self.assertTrue(toward_center.risk())
        self.assertFalse(view(u, distance=-1.5).risk())
        self.assertTrue(view(u, distance=-1.5, velocity=(-6., 0., -6.)).risk())
        self.assertFalse(view().risk())
        self.assertAlmostEqual(margins(*point(u, 247.)[::2])[0], 2.)

    def test_corner_escape_improves_both_constraints(self):
        for v in (236., 246., 257.):
            for dist in (.85, 1.45, 4.):
                wall = view(77.8, v, dist)
                move = wall.steer()
                self.assertIsNotNone(move)
                self.assertGreater(wall.project(move)[0], wall.clearance)
                if dist <= 1.5:
                    self.assertNotEqual(move, "W")

    def test_unknown_region_air_and_other_enemies(self):
        w, e = point(90, 247), point(92, 247)
        for target, wolf, enemy in [(0, w, e), (TARGET, (0, 54, 0), e),
                                    (TARGET, w, w), (TARGET, (w[0], 56, w[2]), e),
                                    (TARGET, w, (float("nan"), 54, 240))]:
            self.assertIsNone(locate(target, wolf, enemy))

    def test_turn_at_second_wall_even_if_previous_move_improves_camera(self):
        v = locate(TARGET, (-111.8753, 54., 221.7623), (-111.6137, 54., 222.7905))
        self.assertLess(v.project("WD")[0], v.clearance)
        self.assertEqual(v.steer("WD"), "WA")
        self.assertGreater(v.project("WA")[0], v.clearance)

    def test_pair_cutoff_skips_future_and_pending_never_uses_outcomes(self):
        stamp = dict(shot(3, 50), capture_start_ns=48*MS)
        p = dict(state(1, 47, 1), coordinate_status="valid", wolf_velocity=(0, 0, 0),
                 wolf_xyz=point(90,247), enemy_xyz=point(91,247), wolf_hp=object(),
                 enemy_posture=object())
        pending = dict(p, sample_ns=48*MS, coordinate_status="pending", wolf_xyz=None)
        future = dict(sample_ns=49*MS)
        row = dict(visual={}, world=dict(sample_ns=47*MS, velocity=(0,0,0), closing=0, height=0),
                   combined_threat=None, stable=False)
        def obs(ps):
            return observe_scene(stamp, None, ps, row, .01, lambda *_: 0.)["view"]
        self.assertEqual(obs([p, pending, future]), view(distance=1.))
        self.assertIsNone(obs([dict(p, segment=5)]))
        self.assertIsNone(obs([dict(p, sample_ns=49*MS)]))
        self.assertIsNone(obs([dict(p, coordinate_status="pending")]))
        self.assertIsNone(obs([dict(p, sample_ns=46*MS, sample_end_ns=46*MS)]))


class PolicyTests(unittest.TestCase):
    def test_calm_opportunity_actually_changes_the_draw(self):
        # Seed 20 draws .9056: circle at .84/.08/.08, attack with the calm bonus.
        calm, ordinary = Explorer(20, weights=OPENING), Explorer(20, weights=OPENING)
        def first(policy, threat):
            return next(q for t in range(0,200,20) if (q:=policy.step(**scene(t, threat=threat)))["choice"])
        a, b = first(calm, .10), first(ordinary, .34)
        self.assertEqual(a["roll"],b["roll"])
        self.assertEqual((a["choice"],a["quiet_ms"]),("attack",60.))
        self.assertEqual((b["choice"],b["quiet_ms"]),("circle",100.))
        self.assertEqual(b["probabilities"],OPENING["near"])
        self.assertEqual(calm.weights["near"],OPENING["near"])
        self.assertGreater(a["probabilities"]["attack"],.92)
        self.assertGreater(a["probabilities"]["wait"],0.)

    def test_calm_time_is_continuous_and_does_not_override_threat(self):
        for interruption in (dict(threat=.6),dict(score=.1),dict(sweep=True),
                             dict(axis=False),dict(guard=True),dict(lock=None)):
            p = Explorer(1, weights=OPENING)
            for t in range(0,80,20):
                self.assertFalse(p.step(**scene(t))["action"])
            self.assertFalse(p.step(**scene(80,**interruption))["action"])
            for t in (100,120,140):
                self.assertFalse(p.step(**scene(t))["action"])
        p = Explorer(1,weights=OPENING)
        for t in range(0,120,20):
            self.assertFalse(p.step(**scene(t,threat=.35 if t==60 else .10))["action"])
        q = p.step(**scene(120))
        self.assertEqual(q["probabilities"],OPENING["near"])

    def test_intent_and_one_draw(self):
        p = Explorer(1)
        data = [p.step(**scene(t)) for t in range(0, 600, 15)]
        # The first stable frame starts a 60 ms calm window.
        self.assertEqual(data[1]["intent"], 0.)
        self.assertAlmostEqual(data[3]["intent"], .5)
        self.assertEqual(data[5]["intent"], 1.)
        self.assertEqual([d["choice"] for d in data if d["choice"]], ["attack"])
        self.assertAlmostEqual(sum(data[5]["probabilities"].values()), 1.)

    def test_no_carry_after_threat_segment_or_gap(self):
        for change in (dict(view=None), dict(guard=True), dict(lock=None), dict(sweep=True),
                       dict(closing=5.), dict(threat=.75), dict(segment=2), dict(score=.21),
                       dict(height=1.), dict(warn=.9), dict(busy=True), dict(now=350*MS),
                       dict(threat=None), dict(axis=False)):
            p = Explorer(1)
            for t in range(0, 300, 20):
                p.step(**scene(t))
            x = p.step(**scene(300, **change))
            self.assertIsNone(x["action"])
            self.assertIsNone(p.step(**scene(370))["action"])

    def test_unknown_weapon_motion_and_extreme_camera_do_not_charge_attack(self):
        for bad in [dict(threat=None), dict(lock=(478,112)), dict(lock=(510,341))]:
            p = Explorer(1)
            data = [p.step(**scene(t, **bad)) for t in range(0, 1500, 20)]
            self.assertFalse(any(d["action"] or d["intent"] for d in data))

    def test_escape_and_stop_if_wall_does_not_move(self):
        p = Explorer(42)
        data = [p.step(**scene(t, view=view(77.6))) for t in range(0, 1800, 20)]
        actions = [(i*20,d) for i,d in enumerate(data) if d["action"]]
        self.assertEqual([d["action"] for _,d in actions], ["escape"]*2)
        self.assertGreaterEqual(actions[1][0]-actions[0][0], ESCAPE_COOLDOWN_MS)
        for _, d in actions:
            self.assertEqual(buttons("escape",d["move"]), (*d["move"],"space"))
            self.assertEqual((d["projected"],d["projected_back"]), view(77.6).project(d["move"],ESCAPE_STEP))
        self.assertIn("stuck", [d["state"] for d in data])
        self.assertTrue(all(d["projected"] > d["clearance"] for d in data if d["action"]))

    def test_noescape_tracks_boundary_without_taking_over(self):
        p = Explorer(1, weights=OPENING, auto_escape=False)
        near = view(77.6)
        data = [p.step(**scene(t,view=near)) for t in range(0,500,20)]
        self.assertTrue(all(d["risk"] for d in data))
        self.assertEqual([d["action"] for d in data if d["action"]], ["attack"])
        self.assertEqual(p.moves, [])
        self.assertFalse(p.step(**scene(500))["risk"])

    def test_noescape_preserves_counter_pressure_and_guard_priority(self):
        cue = dict(context="after_deflect",phase="ready")
        for change,state,action in (
                (dict(counter=cue),"after_deflect","attack"),
                (dict(pressure=dict(phase="ready")),"pressure","attack"),
                (dict(pressure=dict(phase="yield")),"yield_to_enemy",None),
                (dict(counter=cue,guard=True),"defend",None),
                (dict(counter=cue,warn=UNCERTAIN_RED),"warning",None)):
            p = Explorer(1,weights=OPENING,auto_escape=False)
            p.step(**scene(0,view=view(77.6)))
            q = p.step(**scene(20,view=view(77.6),**change))
            self.assertEqual((q["state"],q["action"]),(state,action))

    def test_noescape_keeps_forward_landing_checks(self):
        p = Explorer(1,weights=OPENING,auto_escape=False)
        data = [p.step(**scene(t,view=view(78.4,distance=-1.4),warn=.95 if t<40 else 0.))
                for t in range(0,800,20)]
        self.assertIn("unsafe_step",[d["state"] for d in data])
        self.assertFalse(any(d["action"] for d in data))

    def test_danger_one_choice_with_initial_distance_and_short_missed_strokes(self):
        for distance, delay in ((1., 700), (3., 400)):
            p = Explorer(1)
            data = [p.step(**scene(t, warn=.92 if t < 670 and t != 80 else .1,
                                   view=view(distance=distance if t <= 20 else 1.5)))
                    for t in range(0, 1100, 20)]
            self.assertEqual([d["choice"] for d in data if d["choice"]], ["jump"])
            self.assertEqual([i*20 for i,d in enumerate(data) if d["action"]], [20+delay])
        p = Explorer(2)
        data = [p.step(**scene(t, warn=.9, guard=t>=700)) for t in range(0, 1100, 20)]
        self.assertEqual(data[1]["choice"], "step")
        self.assertFalse(any(d["action"] for d in data))

    def test_interruption_discards_queued_action_and_allows_normal_choices(self):
        p = Explorer(1)
        for t in range(0, 400, 20):
            p.step(**scene(t, warn=.9))
        p.reset()
        data = [p.step(**scene(t)) for t in range(400, 1600, 20)]
        self.assertIsNone(p.pending)
        self.assertFalse(any(d["action"] in ("jump","step") for d in data))
        self.assertTrue(any(d["context"]=="near" for d in data if d["choice"]))

    def test_persistent_icon_not_repeated_and_movement_rechecked(self):
        p = Explorer(1)
        data = [p.step(**scene(t, warn=.9)) for t in range(0, 3100, 20)]
        self.assertEqual(sum(bool(d["choice"]) for d in data), 1)
        p.reset()
        p.step(**scene(3200))
        self.assertEqual(p.step(**scene(3220, busy=True, ongoing=dict(
            action="approach",move="W")))["state"], "brake")
        self.assertEqual(p.step(**scene(3240, view=view(77.6), busy=True, ongoing=dict(
            action="escape",move="S")))["state"], "reorient")


class LockTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((540,960,3),np.uint8)

    def stream(self, duration=3000, *, restore=None, startup=False, **conditions):
        p = Explorer(1, weights=OPENING)
        for t in range(0,duration,20):
            lock = (480.,205.) if ((not startup and t<100) or (restore and t>=restore)) else None
            yield t,p.step(**scene(t,lock=lock,relock_image=self.image,**conditions))

    def test_only_two_spaced_retries_after_loss_and_stop_on_restore(self):
        def attempts(**kwargs):
            return [(t,q["relock"]["attempt"]) for t,q in self.stream(6100,**kwargs)
                    if q["action"]=="relock"]
        self.assertEqual(attempts(),[(560,1),(2020,2)])
        self.assertEqual(attempts(restore=500),[])
        self.assertEqual(attempts(restore=600),[(560,1)])
        self.assertEqual(attempts(startup=True),[(960,1),(2420,2)])
        self.assertEqual(attempts(view=view(distance=1.)),[(1060,1),(2520,2)])

    def test_edge_dot_and_repeated_frames_do_not_toggle_a_lock(self):
        self.image[368:372,731:735] = 250
        self.assertNotIn("relock",[q["action"] for _,q in self.stream()])
        self.image.fill(0)
        for condition in (dict(duplicate=True),dict(view=None),dict(sample_ns=None),
                          dict(sample_ns=0),dict(sample_ns=99999*MS),dict(score=None),
                          dict(threat=None),dict(axis=False),dict(guard=True),dict(warn=.94),
                          dict(warn=UNCERTAIN_RED),dict(busy=True),dict(threat=.65),dict(sweep=True)):
            self.assertNotIn("relock",[q["action"] for _,q in self.stream(**condition)])

    def test_gap_and_new_segment_discard_missing_history(self):
        p = Explorer(1, weights=OPENING)
        for t in range(0,2000,20):
            if t in (680,700,720):
                continue
            q = p.step(**scene(t, segment=1 if t<1480 else 2, lock=None, relock_image=self.image))
            self.assertIsNone(q["action"])

    def test_no_wide_search_on_normal_frames_or_short_losses(self):
        with patch("enemy_vision.lock_recovery.marker") as detect:
            list(self.stream(500))
            detect.assert_not_called()


class NativeTests(unittest.TestCase):
    rect = staticmethod(test_guard_input.GuardInputTests.rect)
    setUp = test_guard_input.GuardInputTests.setUp

    def arm(self):
        dev = WindowsExplorer(self.window,self.reader)
        self.assertEqual(dev.blocked_reason(False),WAITING_FOREGROUND)
        dev.armed = True
        self.assertIsNone(dev.blocked_reason(False))
        self.keys.clear()
        return dev

    def test_input_scope_and_manual_takeover(self):
        dev = self.arm()
        self.keys.add(ord("A"))
        with self.assertRaises(InterlockChanged):
            dev.send_extra("left", True)
        self.user.SendInput.assert_not_called()
        self.assertFalse(dev.armed)
        self.keys.clear()
        self.assertEqual(dev.blocked_reason(False), WAITING_FOREGROUND)
        for action, move in [("attack","W"), ("approach","S"), ("escape","V"), ("click",None)]:
            with self.assertRaises(ValueError):
                buttons(action, move)

    def test_shift_owned_only_and_keyup_after_focus_loss(self):
        dev = self.arm()
        dev.send_extra("W", True)
        self.keys.add(ord("W"))
        dev.send_extra("shift", True)
        self.keys.update((0x10, 0xA0))
        self.assertIsNone(dev.blocked_reason(False))
        self.keys.add(0xA1)
        self.assertEqual(dev.blocked_reason(False), "modifier_pressed")
        self.window.foreground.return_value = 99
        dev.send_extra("shift", False)
        dev.send_extra("W", False)
        self.assertEqual(len(dev.owned), 0)
        self.assertEqual(self.user.SendInput.call_count, 4)

    def test_click_flags_and_escape(self):
        dev = self.arm()
        dev.send_extra("left", True)
        dev.send_extra("left", False)
        self.assertEqual([a.args[1]._obj.mi.dwFlags for a in self.user.SendInput.call_args_list],
                         [2, 4])
        self.keys.add(0x1B)
        self.assertEqual(dev.blocked_reason(False), "already_pressed")

    def test_u_scan_code_and_manual_override(self):
        self.user.MapVirtualKeyW.side_effect = lambda vk,_: 0x16 if vk == ord("U") else 0x25
        dev = self.arm()
        self.assertEqual(buttons("relock",None),("U",))
        dev.send_extra("U",True)
        self.keys.add(ord("U"))
        self.assertIsNone(dev.blocked_reason(False))
        dev.send_extra("U",False)
        with self.assertRaises(InterlockChanged):
            dev.send_extra("U",True)
        self.assertFalse(dev.armed)
        self.assertEqual([(a.args[1]._obj.type,a.args[1]._obj.ki.wScan,a.args[1]._obj.ki.dwFlags)
                          for a in self.user.SendInput.call_args_list],[(1,0x16,8),(1,0x16,10)])


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.student = Mock(cutoff=.76,file_digest="test")
        self.student.observe.return_value = dict(score=.01, suggest=False)
        self.enterContext(patch("enemy_vision.weapon_guard.SharedStudent", return_value=self.student))
        self.backend = Mock(live=True, armed=True, generation=1, binding="right-mouse",
                            auto_foreground=True,transition="foreground_ready")
        self.backend.blocked_reason.return_value = None
        self.now = 0
        self.log = self.root/"actions.jsonl"
        self.events = []
        self.backend.send.side_effect = lambda down: self.events.append(("guard", down))
        self.backend.send_extra.side_effect = lambda k,d: self.events.append((k,d))

    def control(self, **extra):
        from .test_teacher_live import simulation
        fixture = simulation("right-mouse")
        extra.setdefault("learning",fixture["learning"])
        g = ExploreGuard(self.log,reflection=fixture["reflection"],backend=self.backend,
                         seed=42,clock=lambda:self.now,warning=lambda *_:0.,**extra)
        self.addCleanup(lambda: None if g.log.closed else g.close())
        return g

    def feed(self, g, i, action=None, move=None):
        f = dict(shot(i, 100+i*17), image=f"{i:08d}.jpg")
        self.now = f["source_ns"]+5*MS
        plan = dict(state="test", context="near", action=action, move=move, cancel=False)
        with patch.object(g.explorer, "step", return_value=plan):
            from .test_weapon_guard import locked
            g.observe(f, locked(), [])

    def test_guard_preempts_diagonal_before_press(self):
        g = self.control()
        self.feed(g, 0, "escape", "WA")
        self.student.observe.return_value = dict(score=.95, suggest=True)
        self.feed(g, 1, "attack")
        g.close()
        self.assertEqual(self.events, [("W", True), ("A", True), ("space", True),
                                       ("space", False), ("A", False), ("W", False),
                                       ("guard", True), ("guard", False)])
        self.assertEqual(rows(self.log)[-1]["kind"], "safety")

    def test_relock_after_loss_uses_u_once_then_gives_way_to_guard(self):
        from .exploration_learning import empty_totals
        g = self.control(learning=empty_totals())
        image = combat()
        for i in range(40):
            t = 100+i*17
            f = dict(shot(i,t), image=f"{i:08d}.jpg")
            self.now = f["source_ns"]+5*MS
            sample = scene(t, lock=(480,210) if i<3 else None)
            if self.events:
                self.student.observe.return_value = dict(score=.95, suggest=True)
            with patch("enemy_vision.explore_guard.observe_scene",return_value=sample):
                position = dict(state(i,t-2,2),coordinate_status="valid")
                g.observe(f,image,[position])
            if ("guard",True) in self.events:
                break
        cfg = g.close()["exploration"]
        self.assertEqual(self.events,[("U",True),("U",False),("guard",True),("guard",False)])
        self.assertFalse(cfg["held_at_end"])
        self.assertNotIn("scored",cfg["teacher"]["counts"])
        decision, = [q for q in rows(self.log.with_name("exploration.jsonl"))
                     if q["kind"]=="plan" and q["action"]=="relock"]
        self.assertTrue(decision["relock"]["previously_locked"])

    def test_relock_released_on_timeout_and_focus_loss(self):
        g = self.control()
        self.feed(g,0,"relock")
        for i in (1,2):
            self.feed(g,i)
        self.assertEqual(self.events,[("U",True)])
        self.feed(g,3)
        self.assertEqual(self.events,[("U",True),("U",False)])
        self.feed(g,4,"relock")
        self.backend.blocked_reason.return_value = "focus_lost"
        self.feed(g,5)
        self.assertFalse(g.close()["exploration"]["held_at_end"])
        self.assertEqual(self.events,[("U",True),("U",False)]*2)

    def test_escape_does_not_arm_mikiri_or_hold_directions_if_space_is_blocked(self):
        from .exploration_learning import empty_totals
        g = self.control(learning=empty_totals())
        self.feed(g,0,"escape","WD")
        self.assertIsNone(g.watch.context)
        self.feed(g,5)
        self.assertEqual(self.events,[("W",True),("D",True),("space",True),
                                      ("space",False),("D",False),("W",False)])
        def refuse(k, d):
            if k == "space":
                raise InterlockChanged(13, "focus_lost")
            self.events.append((k, d))
        self.backend.send_extra.side_effect = refuse
        self.feed(g,6,"escape","WA")
        cfg = g.close()["exploration"]
        self.assertFalse(cfg["held_at_end"])
        self.assertEqual(cfg["counts"]["blocked"],1)
        self.assertEqual(self.events[-4:],[("W",True),("A",True),("A",False),("W",False)])

    def test_guard_releases_the_long_left_press_before_defending(self):
        g = self.control()
        self.feed(g, 0, "thrust")
        for i in range(1,10):
            self.feed(g, i)
        self.assertEqual(self.events,[("left",True)])
        self.student.observe.return_value = dict(score=.95,suggest=True)
        self.feed(g,10)
        stats = g.close()
        self.assertEqual(self.events,[("left",True),("left",False),("guard",True),("guard",False)])
        self.assertFalse(stats["exploration"]["held_at_end"])

    def test_long_left_press_finishes_once_or_stops_on_lost_focus(self):
        g = self.control()
        self.feed(g,0,"thrust")
        for i in range(1,23):
            self.feed(g,i)
        self.assertEqual(self.events,[("left",True)])
        self.feed(g,23)
        self.assertEqual(self.events,[("left",True),("left",False)])
        self.feed(g,24,"thrust")
        self.backend.blocked_reason.return_value = "focus_lost"
        self.feed(g,25)
        g.close()
        self.assertEqual(self.events,[("left",True),("left",False)]*2)

    def test_partial_chord_cancelled_on_final_interlock(self):
        g = self.control()
        def refuse(k, d):
            if k == "shift":
                raise InterlockChanged(13, "focus_lost")
            self.events.append((k, d))
        self.backend.send_extra.side_effect = refuse
        self.feed(g, 0, "jump")
        stats = g.close()
        self.assertEqual(self.events, [("W", True), ("W", False)])
        self.assertFalse(stats["exploration"]["held_at_end"])
        self.assertEqual(stats["exploration"]["counts"], {"blocked":1})

    def test_deadline_pause_and_watchdog(self):
        g = self.control()
        self.feed(g, 0, "attack")
        self.feed(g, 1)
        self.now += 32*MS
        g.supervise()
        self.assertFalse(g.keys)
        self.feed(g, 3, "approach", "W")
        self.now += 51*MS
        g.supervise()
        self.assertFalse(g.keys)
        self.backend.disarm.assert_called_with("frame_timeout")
        self.feed(g, 7, "step")
        self.backend.blocked_reason.return_value = WAITING_FOREGROUND
        g.supervise()
        self.feed(g, 8, "attack")
        g.close()
        self.assertEqual(self.events, [(k,d) for k in ("left","W","space") for d in (True,False)])

    def test_stale_frame_or_rearmed_during_extra_inference(self):
        g = self.control()
        def expire(*_):
            self.now += 50*MS
            return 0.
        g.warning = expire
        self.feed(g, 0, "attack")
        def toggle(*_):
            self.backend.generation += 2
            return 0.
        g.warning = toggle
        self.feed(g, 5, "attack")
        self.assertFalse(self.events)
        self.assertEqual(g.close()["exploration"]["counts"], {"blocked":2})

    def test_real_replay_forbidden(self):
        with self.assertRaises(ValueError):
            self.control(replay=True)

    def test_error_in_second_key_unwinds_and_stops(self):
        g = self.control()
        self.backend.send_extra.side_effect = [None, OSError("test"), None]
        with self.assertRaises(OSError):
            self.feed(g, 0, "escape", "WD")
        self.assertEqual([x.args for x in self.backend.send_extra.call_args_list],
                         [("W", True), ("D", True), ("W", False)])
        self.assertTrue(g.stopped)
        self.assertFalse(g.keys)

    def test_cli_rejects_wrong_modes_before_capture(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            teacher_live.main(["--check","--no-auto-escape"])
        with redirect_stderr(StringIO()):
            for more in ([], ["--weapon-live","right-mouse"], ["--sequence-trial","--weapon-live","k"]):
                with self.assertRaises(SystemExit):
                    teacher_live.main(["--output", str(self.root/"run"), "--explore", "basic", *more])

    def test_collector_wires_opt_in_only_and_closes_even_on_interrupt(self):
        sim = Simulated()
        self.backend.armed, self.backend.generation = False, 0
        for binding in ("simulate","right-mouse"):
            camera = Mock()
            camera.start.side_effect = KeyboardInterrupt()
            folder = self.root/binding
            with patch("enemy_vision.explore_input.WindowsExplorer", return_value=self.backend) as native, \
                    patch("enemy_vision.explore_guard.Warning"):
                from .test_teacher_live import simulation
                stats = teacher_stream.record(sim,sim,folder,seconds=1,**simulation(binding),
                                              source_factory=lambda *_:camera)
            if binding == "simulate":
                native.assert_not_called()
            else:
                native.assert_called_once_with(sim,sim)
            self.assertFalse(self.events)
            self.assertEqual(stats["guard_test"]["exploration"]["mode"],"peril")
            self.assertEqual(stats["practice_loop"], binding=="right-mouse")
            self.assertEqual(rows(folder/"teacher/exploration.jsonl"), [])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.frames = [shot(i, 100+17*i) for i in range(35)]
        self.states = [dict(state(i, 100+5*i, 1), coordinate_status="valid",
                            wolf_xyz=point(78+i/100, 246), enemy_hp=100-int(i>=20)*8)
                       for i in range(120)]
        self.guards, self.plans = [], []
        for f in self.frames:
            i, t = f["frame"], f["source_ns"]
            self.guards.append(dict(frame=i, seq=i+1, position_sample_ns=t, kind="decision",
                                    request="wait", result="wait", armed=True, authorization=1,
                                    held_after=False, decision_ns=t+2*MS))
            self.plans.append(dict(kind="plan", frame=i, guard_seq=i+1, sample_ns=t, segment=1,
                                   start_ns=t+3*MS, source_ns=t, decision_ns=t+4*MS,
                                   result="idle", state="quiet", action=None, choice=None,
                                   move=None, authorization=1, lock=(480,240), axis=True,
                                   risk=True, clearance=.8, back=-1., distance=1.))
        self.plans[0].update(action="escape", choice="escape", move="W", result="sent",keymap=KEYMAP)
        self.down = dict(kind="key", frame=0, down=True, action="escape", key="W", result="sent",
                         start_ns=105*MS, end_ns=106*MS, reason="start")
        self.up = dict(self.down, down=False, start_ns=255*MS, end_ns=256*MS, reason="duration")
        self.config = dict(live_input=True, exploration=dict(
            mode="peril", keymap=KEYMAP, held_at_end=[], seed=42, counts=dict(sent=1, idle=34)))

    def run_review(self):
        down, up = [self.down], [self.up]
        if self.down["action"] == "escape":
            down.append(dict(self.down, key="space", start_ns=107*MS, end_ns=108*MS))
            up.insert(0, dict(self.up, key="space", start_ns=self.up["start_ns"]-2*MS,
                              end_ns=self.up["end_ns"]-2*MS))
        journal = self.plans[:1]+down+self.plans[1:9]+up+self.plans[9:]
        return review(self.frames, self.states, self.guards, journal, self.config)

    def test_noescape_requires_consistent_metadata_and_no_escape_presses(self):
        self.config["exploration"]["auto_escape"] = False
        with self.assertRaisesRegex(ValueError,"首帧"):
            self.run_review()
        self.plans[0]["auto_escape"] = False
        with self.assertRaisesRegex(ValueError,"离墙决策"):
            self.run_review()

    def test_keys_match_recorded_escape_version_and_order(self):
        self.config["exploration"]["keymap"] = self.plans[0]["keymap"] = "space-step-shift-jump"
        with self.assertRaisesRegex(ValueError, "按键映射"):
            self.run_review()
        self.config["exploration"]["keymap"] = self.plans[0]["keymap"] = KEYMAP
        with self.assertRaisesRegex(ValueError,"组合不完整"):
            review(self.frames,self.states,self.guards,
                   self.plans[:1]+[self.down]+self.plans[1:9]+[self.up]+self.plans[9:],self.config)
        space = dict(self.down,key="space",start_ns=107*MS,end_ns=108*MS)
        release = dict(self.up,key="space",start_ns=172*MS,end_ns=173*MS)
        self.up.update(start_ns=174*MS,end_ns=175*MS)
        keys = [self.down,space,release,self.up]
        journal = self.plans[:1]+keys+self.plans[1:]
        rows, stats = review(self.frames,self.states,self.guards,journal,self.config)
        self.assertEqual(stats["escapes"],1)
        self.assertEqual(rows[0]["hold_ms"],67.)
        release["key"]="W"
        with self.assertRaisesRegex(ValueError,"依次松开"):
            review(self.frames,self.states,self.guards,journal,self.config)

    def test_measure_stable_dot_after_u_skip_duplicates_and_pauses(self):
        self.config["exploration"]["keymap"] = self.plans[0]["keymap"] = KEYMAP
        self.plans[0].update(action="relock",move=None,choice=None,lock=None,
                             relock=dict(attempt=1,missing_ms=600.,previously_locked=True))
        for edge in (self.down,self.up):
            edge.update(action="relock",key="U")
        self.frames[2]["duplicate_image"] = True
        rows, stats = self.run_review()
        self.assertEqual(rows[0]["relock"]["frame"],4)
        self.assertEqual(stats["relock"],dict(sent=1,stable=1,not_seen=0,incomplete=0))
        self.plans[3]["authorization"]=2
        self.assertEqual(self.run_review()[1]["relock"]["incomplete"],1)
        self.plans[0]["lock"]=(480,225)
        with self.assertRaisesRegex(ValueError,"重新锁定"):
            self.run_review()

    def test_archived_pause_and_distant_frames_are_excluded_from_old_wall_statistics(self):
        self.config["exploration"]["version"]=self.plans[0]["policy_version"]="exploration-8"
        self.plans[1].update(lock=None)
        self.plans[2].update(axis=False)
        self.plans[3].update(distance=3.,lock=None)
        self.plans[4].update(state="finisher",axis=False)
        self.plans[5].update(risk=False,lock=None)
        _, stats = self.run_review()
        self.assertTrue(stats["auto_escape"])
        self.assertEqual(stats["near_wall"],dict(frames=32,missing_lock=1,missing_blade=1,attacks=0))

    def test_current_recording_rejects_retired_pause_fields(self):
        self.config["exploration"]["version"]=self.plans[0]["policy_version"]="exploration-9"
        original=self.plans[4]
        for change in (dict(warn=-1.),dict(state="finisher"),dict(warning_source="finisher")):
            self.plans[4]=dict(original,**change)
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,"旧版暂停"):
                self.run_review()
        self.plans[4]=dict(original,warn=UNCERTAIN_RED,state="warning",warning_source="obscured")
        self.run_review()

    def test_teacher_outcome_only_for_actual_complete_trial(self):
        rows, stats = self.run_review()
        self.assertEqual(stats["increased"], 1)
        # The chord starts once Space has joined W, and ends when W is released.
        self.assertEqual(rows[0]["send_end_ns"], 108*MS)
        self.assertEqual(rows[0]["hold_ms"], 148.)
        self.assertEqual(rows[0]["observation"]["enemy_hp_loss"], 8)
        self.states[55]["segment"] = 2
        self.assertEqual(self.run_review()[0][0]["exclusion"], "interruption")
        self.states[55]["segment"] = 1
        self.states[21]["wolf_hp"] += 1
        self.assertEqual(self.run_review()[0][0]["exclusion"], "refill")

    def test_simulation_excluded_even_when_followed_by_damage(self):
        self.config.update(live_input=False)
        self.config["exploration"]["counts"] = dict(simulated=1, idle=34)
        self.down["result"] = self.up["result"] = self.plans[0]["result"] = "simulated"
        rows, stats = self.run_review()
        self.assertEqual(stats["trials"], 0)
        self.assertIsNone(rows[0]["observation"])

    def test_shortened_attempt_is_visible_but_excluded_from_standalone_trials(self):
        self.up.update(start_ns=138*MS, end_ns=139*MS, reason="threat")
        rows, stats = self.run_review()
        self.assertEqual(stats["escapes"],0)
        self.assertEqual(rows[0]["exclusion"],"cut_short")
        self.assertEqual(rows[0]["release"],"threat")

    def test_reject_wrong_frame_authorization_future_key_or_missing_up(self):
        for entry, key, invalid in ((self.plans[0],"guard_seq",0), (self.guards[0],"armed",False),
                                    (self.plans[0],"sample_ns",101*MS), (self.up,"down",True),
                                    (self.down,"key","A"), (self.up,"result","simulated")):
            original, entry[key] = entry[key], invalid
            with self.assertRaises(ValueError):
                self.run_review()
            entry[key] = original

    def test_separate_guard_commit_and_exploration(self):
        self.guards[2].update(result="sent", request="press", send_start_ns=140*MS)
        self.guards[14].update(result="sent", request="release", send_start_ns=340*MS)
        with self.assertRaisesRegex(ValueError, "重叠"):
            self.run_review()
        self.guards[2]["send_start_ns"] = 260*MS
        self.assertEqual(self.run_review()[0][0]["exclusion"], "another_input")



if __name__ == "__main__":
    unittest.main()

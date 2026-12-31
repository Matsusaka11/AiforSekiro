"""Practice refill and idle watchdog tests. All backend calls stay in memory."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .control_fixtures import OfflineControlCase
from .guard_control import MS
from .guard_input import WAITING_FOREGROUND
from .test_teacher_live import simulation
from .test_weapon_guard import locked
from unittest.mock import patch
from .practice import REFILL, transition
from .teacher_stream import _Pipe
from .test_recording import shot, state
from .weapon_guard import WeaponGuard


class Fake:
    live = True
    binding = "right-mouse"
    generation, armed, transition = 1, True, "foreground_ready"
    block = None

    def __init__(self):
        self.sent = []

    def send(self, down):
        if down and not self.armed:
            raise AssertionError("unarmed press")
        self.sent.append(down)

    def disarm(self, reason):
        if self.armed:
            self.generation += 1
            self.armed = False
            self.transition = reason

    def confirm_frame(self, stamp, recent):
        return False

    def blocked_reason(self, held):
        if self.block:
            self.disarm(self.block)
            return self.block
        return None if self.armed else WAITING_FOREGROUND


class PracticeTest(OfflineControlCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.score = self.enterContext(patch("enemy_vision.reflection_guard.temporal_probability",return_value=.9))
        self.backend = Fake()
        self.pipe = _Pipe()
        self.a = dict(state(5, 90, 2), wolf_hp=1, enemy_hp=82)
        self.b = state(6, 94, 2.03)
        self.pipe.track.update(self.a)
        self.pipe.active.set()
        self.journal = self.root/"actions.jsonl"

    def control(self, loop=True):
        g = WeaponGuard(self.journal,reflection=simulation("right-mouse")["reflection"],
                        backend=self.backend,clock=lambda:self.now,
                        active=self.pipe.tracking,refill_after=self.pipe.refill_after if loop else None)
        self.addCleanup(lambda: None if g.log.closed else g.close())
        return g

    def stamp(self, frame, when, segment=1):
        return dict(shot(frame,when),image=f"{frame:08d}.jpg",segment=segment,episode=segment)

    def step(self, g, frame, when, segment=1, lag=7):
        self.now = (when+lag)*MS
        g.observe(self.stamp(frame,when,segment),locked(),[])

    def test_narrow_refill_signature(self):
        self.assertEqual(transition(self.a,self.b), REFILL)
        self.assertEqual(transition(self.a,dict(self.b,state_tick=5)),REFILL)
        self.assertNotEqual(transition(self.a,self.b,interrupted=True),REFILL)
        for changes in (dict(wolf_hp=95),dict(enemy_hp=82),dict(enemy_max_hp=110,enemy_hp=110),
                        dict(wolf_max_hp=120,wolf_hp=120),dict(target_id=0),dict(run_id="other"),
                        dict(state_tick=4),dict(state_tick=7),dict(sample_ns=100*MS),
                        dict(wolf_xyz=[1,0,0]),dict(enemy_xyz=[2,1,0]),dict(wolf_xyz=[float('nan'),0,0]),
                        dict(sample_start_ns=88*MS),dict(wolf_xyz=None)):
            with self.subTest(changes=changes):
                self.assertNotEqual(transition(self.a,dict(self.b,**changes)),REFILL)
        for hp in (0,2,80,100):
            self.assertNotEqual(transition(dict(self.a,wolf_hp=hp),self.b),REFILL)

    def test_normal_refill_keeps_authorization_but_splits_trajectory(self):
        g = self.control()
        self.step(g,0,70)
        self.pipe.track.update(self.b)
        self.assertEqual(self.pipe.refill_after(1),2)
        self.now = 97*MS
        g.supervise()
        self.step(g,2,105,2)
        self.assertTrue(self.backend.armed)
        self.assertEqual(len(g.policy.window.window.buffer),1)
        self.assertEqual(self.backend.sent,[])
        self.step(g,3,122,2)
        self.assertEqual(self.backend.sent,[True])
        self.assertEqual(g.close()["carried_refills"],1)

    def test_release_is_immediate_at_refill(self):
        g = self.control()
        self.step(g,0,53)
        self.step(g,1,70)
        self.pipe.track.update(self.b)
        self.now = 96*MS
        g.supervise()
        self.assertEqual(self.backend.sent,[True,False])
        self.assertTrue(self.backend.armed)
        self.step(g,2,101,2)
        g.close()
        safety = [json.loads(s) for s in self.journal.read_text(encoding="utf-8").splitlines()
                  if json.loads(s)["kind"]=="safety"]
        self.assertEqual([r["reason"] for r in safety],[REFILL])

    def test_refill_during_inference_blocks_old_press(self):
        g = self.control()
        self.step(g,0,53)
        def reset(*_):
            self.pipe.track.update(self.b)
            self.now = 96*MS
            return .9
        self.score.side_effect = reset
        self.step(g,1,70)
        self.assertEqual(self.backend.sent,[])
        self.assertEqual(json.loads(self.journal.read_text(encoding="utf-8").splitlines()[-1])["reason"],REFILL)

    def test_default_still_disarms(self):
        g = self.control(loop=False)
        self.step(g,0,70)
        self.pipe.track.update(self.b)
        self.step(g,2,104,2)
        self.assertFalse(self.backend.armed)
        self.assertEqual(self.backend.transition,"segment_changed")

    def test_gap_or_hud_loss_revokes_permission(self):
        g = self.control()
        self.step(g,0,70)
        self.pipe.gap()
        self.pipe.track.update(self.b)
        self.pipe.active.set()
        self.assertIsNone(self.pipe.refill_after(1))
        g.supervise()
        self.assertFalse(self.backend.armed)
        self.assertEqual(self.backend.transition,"inactive_track")

    def test_manual_pause_at_refill_never_arms(self):
        g = self.control()
        self.step(g,0,70)
        self.pipe.track.update(self.b)
        self.backend.block = WAITING_FOREGROUND
        g.supervise()
        self.backend.block = None
        self.step(g,2,104,2)
        self.step(g,3,121,2)
        self.assertFalse(self.backend.armed)
        self.assertEqual(self.backend.sent,[])

    def test_long_frame_gap_during_confirmed_refill_disarms(self):
        g = self.control()
        self.step(g,0,70)
        self.pipe.track.update(self.b)
        self.step(g,3,120,2)
        self.assertFalse(self.backend.armed)

    def test_in_progress_image_only_keeps_idle_watchdog_alive(self):
        g = self.control()
        self.step(g,0,70)
        g.preparing(self.stamp(2,107))
        self.now = 121*MS
        g.supervise()
        self.assertTrue(self.backend.armed)
        self.assertEqual(g.watchdog_refreshes,1)
        self.assertEqual(self.backend.sent,[])
        self.step(g,2,107,lag=15)
        self.assertEqual(self.backend.sent,[True])

    def test_in_progress_image_expires_too(self):
        g = self.control()
        self.step(g,0,70)
        g.preparing(self.stamp(2,107))
        self.now = 158*MS
        g.supervise()
        self.assertFalse(self.backend.armed)
        self.assertEqual(self.backend.transition,"stale_frame")

    def test_in_progress_frame_never_extends_a_hold(self):
        g = self.control()
        self.step(g,0,53)
        self.step(g,1,70)
        g.preparing(self.stamp(3,107))
        self.now = 121*MS
        g.supervise()
        self.assertEqual(self.backend.sent,[True,False])
        self.assertFalse(self.backend.armed)

    def test_pending_does_not_override_focus_loss(self):
        g = self.control()
        self.step(g,0,70)
        g.preparing(self.stamp(2,107))
        self.now = 121*MS
        self.backend.block = "focus_lost"
        g.supervise()
        self.assertFalse(self.backend.armed)
        self.assertEqual(self.backend.transition,"focus_lost")

    def test_pending_blocked_on_episode_gap(self):
        g = self.control()
        self.step(g,0,70)
        g.preparing(self.stamp(4,122))
        self.now = 130*MS
        g.supervise()
        self.assertFalse(self.backend.armed)

    def test_expired_decision_after_new_pending_cannot_press(self):
        g = self.control()
        self.step(g,0,53)
        def stall(*_):
            g.preparing(self.stamp(3,107))
            self.now = 121*MS
            return .9
        self.score.side_effect = stall
        self.step(g,1,70)
        self.assertEqual(self.backend.sent,[])
        self.assertFalse(self.backend.armed)

    def test_refill_during_final_interlock_blocks_the_pending_press(self):
        g = self.control()
        self.step(g,0,53)
        calls = []
        def interlock(held):
            calls.append(held)
            if len(calls)==2:
                self.pipe.track.update(self.b)
                self.now = 96*MS
        self.backend.blocked_reason = interlock
        self.step(g,1,70)
        self.assertEqual(self.backend.sent,[])
        self.assertTrue(self.backend.armed)

    def test_held_and_stale_before_refill_cannot_preserve_authorization(self):
        g = self.control()
        self.step(g,0,53)
        self.step(g,1,70)
        self.pipe.track.update(self.b)
        self.step(g,3,114,2,lag=12)
        self.assertEqual(self.backend.sent,[True,False])
        self.assertFalse(self.backend.armed)

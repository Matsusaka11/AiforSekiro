"""Exercise the single weapon guard with synthetic frames and fake inputs only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2

from .control_fixtures import OfflineControlCase
from .guard_control import MS
from .guard_input import InterlockChanged, WAITING_FOREGROUND
from .test_combat_filter import combat
from .test_teacher_live import rows, simulation
from .test_recording import shot
from .weapon_guard import WeaponGuard


def locked():
    image = combat()
    cv2.circle(image,(480,155),2,(255,255,255),-1)
    return image


class SharedGuardTests(OfflineControlCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.score = self.enterContext(patch("enemy_vision.reflection_guard.temporal_probability",return_value=.8))
        self.journal = self.root/"actions.jsonl"
        self.backend = Mock(live=True, binding="right-mouse", generation=1, armed=True)
        self.backend.blocked_reason.return_value = None
        self.now = 0

    def guard(self, backend):
        obj = WeaponGuard(self.journal,reflection=simulation("right-mouse")["reflection"],
                          backend=backend,clock=lambda:self.now)
        self.addCleanup(lambda: None if obj.log.closed else obj.close())
        return obj

    def step(self, obj, i):
        f = shot(i, 30+17*i)
        self.now = f["source_ns"] + 7*MS
        obj.observe(dict(f, image=f"{i:08d}.jpg"), locked(), [])

    def test_no_trigger_never_falls_back_to_fixed_pulse(self):
        self.score.return_value = .1
        g = self.guard(self.backend)
        for i in range(18):
            self.step(g,i)
        g.close()
        self.backend.send.assert_not_called()
        self.assertFalse(any(row["student_suggest"] for row in rows(self.journal)))

    def test_continuous_high_paused_goes_to_log_only_then_two_new_rises(self):
        g = self.guard(self.backend)
        self.score.side_effect = ([.8]*20 + [.05] + [.9]*16 + [.05] + [.9]*22)
        self.backend.confirm_frame.return_value = False
        self.backend.blocked_reason.return_value = WAITING_FOREGROUND
        self.backend.armed = False
        for i in range(9):
            self.step(g, i)
        self.backend.armed = True
        self.backend.blocked_reason.return_value = None
        for i in range(9, 20):
            self.step(g, i)
        self.backend.send.assert_not_called()
        for i in range(20, 60):
            self.step(g, i)
        stats = g.close()
        self.assertEqual([v.args for v in self.backend.send.call_args_list], [(True,), (False,)]*2)
        log = rows(self.journal)
        self.assertEqual([(v["frame"], v["result"]) for v in log if v["student_suggest"]],
                         [(1,"blocked"), (22,"sent"), (39,"sent")])
        self.assertTrue(all(v["kind"] == "decision" for v in log))
        self.assertFalse(stats["one_shot"] or stats["held_at_end"])
        self.assertEqual(stats["policy"], "weapon_live")

    def test_pause_and_gap_release_while_armed(self):
        g = self.guard(self.backend)
        self.step(g, 0)
        self.step(g, 1)
        self.assertTrue(g.held)
        self.backend.confirm_frame.return_value = False
        self.backend.blocked_reason.return_value = WAITING_FOREGROUND
        self.backend.armed = False
        g.supervise()
        self.assertFalse(g.held)
        self.step(g, 6)
        self.backend.disarm.assert_called()
        g.close()
        self.assertEqual([r["reason"] for r in rows(self.journal) if r["kind"]=="safety"], [WAITING_FOREGROUND])

    def test_no_press_if_toggled_during_inference_or_during_send(self):
        g = self.guard(self.backend)
        self.step(g, 0)
        def change_generation(*_):
            self.backend.generation += 2
            return .9
        self.score.side_effect = change_generation
        self.step(g, 1)
        self.backend.send.assert_not_called()
        self.assertEqual(rows(self.journal)[-1]["reason"], "authorization_changed")
        self.score.side_effect = ([.0]*13 + [.9]*2)
        self.backend.send.side_effect = InterlockChanged(13, WAITING_FOREGROUND)
        for i in range(2, 17):
            self.step(g, i)
        self.assertEqual(g.failures, 0)
        self.assertFalse(g.held)
        g.close()
        last = rows(self.journal)[-1]
        self.assertEqual((last["result"],last["reason"],last["send_start_ns"]), ("blocked", WAITING_FOREGROUND, None))

    def test_sustained_high_score_is_a_single_pulse(self):
        g = self.guard(self.backend)
        for i in range(38):
            self.step(g,i)
        stats = g.close()
        self.assertEqual([e.args for e in self.backend.send.call_args_list],[(True,),(False,)])
        self.assertFalse(stats["held_at_end"])
        self.assertEqual(sum(e["student_suggest"] for e in rows(self.journal)),1)

    def test_release_on_focus_loss_and_skip_resets_trigger(self):
        g = self.guard(self.backend)
        self.step(g,0)
        self.backend.blocked_reason.return_value = "focus_lost"
        self.step(g,1)
        self.backend.blocked_reason.return_value = None
        self.step(g,2)
        self.backend.send.assert_not_called()
        self.step(g,3)
        self.backend.send.assert_called_once_with(True)
        self.backend.blocked_reason.return_value = "focus_lost"
        g.supervise()
        self.backend.blocked_reason.return_value = None
        for i in range(4,22):
            self.step(g,i)
        g.close()
        self.assertEqual([r.args for r in self.backend.send.call_args_list], [(True,), (False,)])
        self.assertEqual([e["reason"] for e in rows(self.journal) if e["kind"]=="safety"], ["focus_lost"])

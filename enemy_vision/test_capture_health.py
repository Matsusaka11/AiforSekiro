"""Failure and recovery checks with synthetic timestamps. No real input or game window."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import hud_bridge
from .capture_health import empty_message
from .guard_control import FRAME_LIMIT, MS
from .guard_input import WAITING_FOREGROUND
from .teacher_live import wait_for_fight
from .teacher_stream import _Pipe, _watch_recording
from .game_window import NS


def decision(now, age=12*MS, reason=None):
    return dict(kind="decision", source_ns=now-age, decision_ns=now, reason=reason,
                result="blocked" if reason else "wait")


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.pipe = _Pipe()
        self.pipe.active.set()
        self.health = self.pipe.health
        self.hud = hud_bridge.Channel.__new__(hud_bridge.Channel)
        self.hud.status = [0]*9
        self.backend = Mock(live=True, armed=False)
        self.writer = SimpleNamespace(control=SimpleNamespace(backend=self.backend),
                                      frames=0, samples=2846, hud=self.hud)
        self.out = self.enterContext(patch("builtins.print"))

    def tick(self, now):
        return self.health.update(now, self.pipe, self.writer)

    def test_first_frame_missing_repeated_stale_and_manual_recovery(self):
        self.assertEqual(hud_bridge.waiting_panel(self.hud.status).enemy, "等待画面")
        self.tick(0)
        self.assertEqual(self.tick(NS)["last_status"], "no_signal")
        self.assertEqual(hud_bridge.waiting_panel(self.hud.status).enemy, "未收到画面")
        self.assertIsNone(self.tick(2*NS))  # Rate limited.
        for i in range(54):
            t = 3*NS + i*20*MS
            self.health.arrived(t, 120*MS)
            self.pipe.reject("stale_frame")
            self.tick(t)
        self.assertEqual(self.health.state, "late")
        self.assertEqual(self.health.summary()["active_wgc_arrivals"], 54)
        self.assertEqual(self.health.summary()["over_control_limit"], 54)
        self.assertEqual(self.health.summary()["max_arrival_ms"], 120)
        self.assertEqual(self.pipe.callbacks, 0)
        self.assertEqual(hud_bridge.waiting_panel(self.hud.status).enemy, "画面延迟过高")
        self.assertIn("54 帧", empty_message(self.pipe.camera_counts, self.health.summary()))
        self.health.arrived(5*NS, 4*MS)
        self.health.processed(decision(5*NS, reason=WAITING_FOREGROUND))
        self.assertEqual(self.tick(5*NS)["last_status"], "ready")
        self.assertIn("等待前台战斗确认", self.out.call_args.args[0])
        self.assertFalse(self.backend.armed)
        self.assertEqual(self.backend.method_calls, [])
        self.assertFalse(self.pipe.reset.is_set())

    def test_focus_pause_menu_and_delayed_processing_have_distinct_causes(self):
        h = self.health
        h.arrived(NS, 10*MS)
        for code in ("focus_lost", "paused_tick"):
            h.last_sample_issue = code
            self.assertEqual(h.reason(NS, False), code)
        self.assertEqual(h.reason(NS, True), "pairing")
        self.pipe.reject("menu_or_hidden_hud")
        self.assertEqual(h.reason(NS, True), "menu_or_hidden_hud")
        h.processed(decision(NS, FRAME_LIMIT + 1, "stale_frame"))
        self.assertEqual(h.reason(NS, True), "slow_writer")
        self.assertEqual(h.summary()["decisions_within_limit"], 0)
        h.processed(dict(decision(NS, reason="duplicate_image"), kind="skip"))
        self.assertEqual(h.reason(NS, True), "duplicate_image")
        h.processed(decision(NS, FRAME_LIMIT))
        self.assertEqual(h.reason(NS, True), "ready")
        self.assertEqual(h.reason(3*NS, True), "no_signal")
        self.assertEqual(h.summary()["decisions_within_limit"], 1)

    def test_waiting_for_foreground_reports_why_without_opening_game(self):
        window = Mock()
        window.foreground.return_value = None
        with self.assertRaises(TimeoutError):
            wait_for_fight(window, 6, clock=iter([0, NS, 3*NS, 5*NS, 6*NS]).__next__, sleep=Mock())
        self.out.assert_called_once()
        self.assertIn("切回", self.out.call_args.args[0])

    def test_abrupt_exit_leaves_a_reason_before_session_summary(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder/"teacher").mkdir()
            stop = self.pipe.stop
            with patch.object(stop, "wait"), \
                    patch.object(stop, "is_set", side_effect=[False,False,True]), \
                    patch("enemy_vision.teacher_stream.time.perf_counter_ns", side_effect=[0,NS]), \
                    patch("enemy_vision.teacher_stream.shutil.disk_usage",return_value=Mock(free=2**32)):
                _watch_recording(folder, self.pipe, False, self.writer)
            row = json.loads((folder/"teacher/capture-status.jsonl").read_text("utf-8"))
            self.assertEqual((row["last_status"],row["samples"]), ("no_signal",2846))
            self.assertFalse((folder/"session.json").exists())

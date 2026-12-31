"""All control tests use local arrays and simulated or mocked inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch

from . import guard_control as gc, guard_report, teacher_stream
from .test_combat_filter import combat, menu
from .test_teacher_live import Simulated, rows


def frame(i, segment=1, duplicate=False):
    source = (20 + 17*i) * gc.MS
    return dict(frame=i, image=f"{i:08d}.jpg", run_id="a", segment=segment, duplicate_image=duplicate,
                capture_start_ns=source, capture_end_ns=source+gc.MS, source_ns=source,
                backend="wgc", episode=1, target_id=1110800, track_start_ns=1)


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "actions.jsonl"
        self.pixels = combat()
        self.now = 0
        self.backend = Mock(live=True, binding="right-mouse")
        self.backend.blocked_reason.return_value = None
        self.cmd = "press"
        self.control = gc.GuardControl(self.path, backend=self.backend, clock=lambda: self.now,
                                       policy=lambda image: self.cmd)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        if not self.control.log.closed:
            self.control.close()

    def step(self, i, delay=1, **kw):
        meta = frame(i, **kw)
        self.now = meta["capture_end_ns"] + delay*gc.MS
        self.control.observe(meta, self.pixels)

    def edges(self):
        return [args[0][0] for args in self.backend.send.call_args_list]

    def test_policy_sees_only_pixels_and_repeats_do_not_send(self):
        policy = Mock(side_effect=["press", "press", "wait", "release", "release"])
        self.control.policy = policy
        for i in range(5):
            self.step(i)
        self.assertEqual(self.edges(), [True, False])
        self.assertTrue(all(len(c.args) == 1 and c.args[0] is self.pixels and not c.kwargs
                            for c in policy.call_args_list))
        self.assertEqual([r["result"] for r in rows(self.path)],
                         ["sent", "unchanged", "wait", "sent", "unchanged"])
        self.assertFalse(self.control.close()["held_at_end"])

    def test_duplicate_menu_expired_and_disarmed_do_not_press(self):
        self.step(0, duplicate=True)
        self.step(1, delay=52)
        self.pixels = menu()
        self.step(2)
        self.pixels = combat()
        self.backend.blocked_reason.return_value = "already_pressed"
        self.step(3)
        self.control.supervise(stop=True)
        self.step(4)
        self.assertEqual(self.edges(), [])
        self.assertEqual([r["reason"] for r in rows(self.path)],
                         ["duplicate_image", "stale_frame", "hud_hidden", "already_pressed", "stopped"])

    def test_time_rechecked_after_slow_inference(self):
        def slow(image):
            self.now += 75 * gc.MS
            return "press"
        self.control.policy = slow
        self.step(0)
        self.assertEqual(self.edges(), [])
        row, = rows(self.path)
        self.assertEqual((row["result"], row["reason"]), ("blocked", "stale_frame"))
        self.assertIsNone(row["send_start_ns"])

    def test_interrupt_can_release_while_policy_is_blocked(self):
        self.step(0)
        entered, resume = Event(), Event()
        def slow(image):
            entered.set()
            resume.wait(2)
            return "press"
        self.control.policy = slow
        worker = Thread(target=self.step, args=(1,))
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.control.supervise(stop=True)
            self.assertEqual(self.edges(), [True, False])
        finally:
            resume.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.edges(), [True, False])
        self.assertEqual([r["result"] for r in rows(self.path)], ["sent", "sent", "blocked"])

    def test_lost_focus_releases_only_our_button(self):
        self.step(0)
        self.backend.blocked_reason.return_value = "focus_lost"
        self.control.supervise()
        self.control.supervise()
        self.control.close()
        self.assertEqual(self.edges(), [True, False])
        event = rows(self.path)[-1]
        self.assertEqual((event["kind"], event["frame"], event["reason"]), ("safety", 0, "focus_lost"))

    def test_frame_timeout_and_held_limit(self):
        self.step(0)
        self.now += gc.FRAME_LIMIT
        self.control.supervise()
        self.step(4)
        self.cmd = "wait"
        for i in range(5, 17):
            self.step(i)
        self.control.close()
        self.assertEqual(self.edges(), [True, False, True, False])
        self.assertEqual([r["reason"] for r in rows(self.path) if r["kind"] == "safety"],
                         ["frame_timeout", "hold_limit"])

    def test_new_segment_drops_previous_hold_before_wait(self):
        self.step(0)
        self.cmd = "wait"
        self.step(1, segment=2)
        self.assertEqual(self.edges(), [True, False])
        self.assertEqual(rows(self.path)[1]["reason"], "segment_changed")

    def test_send_failure_never_claims_press(self):
        self.backend.send.side_effect = OSError("blocked")
        with self.assertRaises(OSError):
            self.step(0)
        stats = self.control.close()
        self.assertEqual(self.edges(), [True])
        self.assertEqual(stats["failures"], 1)
        row, = rows(self.path)
        self.assertEqual(row["result"], "failed")
        self.assertFalse(row["held_after"])

    def test_release_failure_retried_on_exit(self):
        self.backend.send.side_effect = [None, OSError("not accepted"), None]
        self.step(0)
        self.cmd = "release"
        with self.assertRaises(OSError):
            self.step(1)
        self.assertFalse(self.control.close()["held_at_end"])
        self.assertEqual(self.edges(), [True, False, False])
        self.assertTrue(rows(self.path)[1]["held_after"])

    def test_replay_cannot_use_live_backend(self):
        for backend in (self.backend, None):
            with self.subTest(backend=backend), self.assertRaisesRegex(TypeError, "replay"):
                gc.GuardControl(self.folder/"other", backend=backend, replay=True, policy=lambda image: "wait")
        self.assertFalse((self.folder/"other").exists())
        self.assertEqual(self.edges(), [])

    def test_inactive_before_press_disarms_before_new_segment(self):
        self.cmd = "wait"
        self.step(0)
        self.step(1)
        self.control.active = lambda _: False
        self.control.supervise()
        self.backend.disarm.assert_called_once()
        self.control.active = lambda _: True
        self.step(2, segment=2)
        self.assertEqual(self.edges(), [])
        self.assertEqual(self.backend.disarm.call_count, 2)

    def test_permanent_failure_has_bounded_immediate_retries(self):
        self.step(0)
        self.backend.send.side_effect = OSError("failed release")
        self.control.supervise(stop=True)
        self.assertEqual(self.edges(), [True, False, False, False])
        self.assertTrue(self.control.close()["held_at_end"])
        self.assertEqual(self.edges(), [True, False, False, False])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.run = self.root / "run"

    def run_simulated(self):
        (self.run/"teacher").mkdir(parents=True)
        (self.run/"student").mkdir()
        pipe = teacher_stream._Pipe()
        sim = Simulated()
        path = self.run/"teacher"/"actions.jsonl"
        requests = iter(["wait"]*2+["press"]+["wait"]*4+["release"]+["wait"]*4)
        control = gc.GuardControl(path, policy=lambda image: next(requests), clock=lambda: self.now)
        writer = teacher_stream._Writer(self.run, pipe, control=control)
        with (self.run/"teacher"/"frames.jsonl").open("x", encoding="utf8") as log:
            for i in range(12):
                stamp = frame(i)
                for delta in (-1, 2):
                    state = sim.sample()
                    t = stamp["source_ns"] + delta*gc.MS
                    state.update(sample_ns=t, sample_start_ns=t-100, sample_end_ns=t, state_tick=i)
                    writer.recent.append(pipe.track.update(state))
                pixels = combat()
                pixels[200:240, 90:130] = i*20
                self.now = stamp["capture_end_ns"] + 5*gc.MS
                writer._save(stamp, pixels, log)
        stats = control.close()
        meta = dict(frames=writer.frames, backend="wgc", run_id=pipe.track.run_id, guard_test=stats)
        (self.run/"session.json").write_text(json.dumps(meta), encoding="utf8")
        return path

    def test_writer_audits_journal_without_teacher_state(self):
        with patch("enemy_vision.guard_input.WindowsGuard") as native:
            path = self.run_simulated()
            summary = guard_report.report(self.run)
            self.assertEqual(summary["frames"], 12)
            self.assertEqual(summary["requested"], dict(wait=10, press=1, release=1))
            self.assertEqual(summary["source_to_send_ms"]["count"], 0)
            native.assert_not_called()
        self.assertFalse((self.run/"teacher"/"positions.jsonl").exists())
        self.assertEqual(len(rows(path)),12)

    def test_tampering_is_detected(self):
        path = self.run_simulated()
        original = rows(path)
        for field, value in (("frame", 20), ("source_ns", 0), ("run_id", "other"),
                             ("result", "sent"), ("send_end_ns", 0), ("held_before", True)):
            with self.subTest(field=field):
                data = [dict(r) for r in original]
                data[2][field] = value
                path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf8")
                with self.assertRaises(ValueError):
                    guard_report.report(self.run)

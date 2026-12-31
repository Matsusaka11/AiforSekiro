"""Foreground exploration with fake Win32 and synthetic, timestamped observations only."""

from contextlib import ExitStack, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import teacher_live, teacher_stream, test_guard_input
from .battle_hud import Presenter, snapshot
from .explore_guard import ExploreGuard
from .explore_input import WindowsExplorer
from .guard_control import MS
from .guard_input import InterlockChanged, WAITING_FOREGROUND
from .test_combat_filter import combat, menu
from .test_recording import shot, state


class AutomaticControlTests(unittest.TestCase):
    rect = staticmethod(test_guard_input.GuardInputTests.rect)

    def setUp(self):
        test_guard_input.GuardInputTests.setUp(self)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        from .test_teacher_live import simulation
        opts = simulation("right-mouse")
        self.student = Mock(cutoff=.76,file_digest="test")
        self.student.observe.return_value = dict(score=.01, suggest=False)
        self.enterContext(patch("enemy_vision.weapon_guard.SharedStudent", return_value=self.student))
        self.backend = WindowsExplorer(self.window, self.reader)
        self.now = 0
        self.active = True
        self.control = ExploreGuard(self.root/"actions.jsonl",backend=self.backend,
                                    reflection=opts["reflection"],learning=opts["learning"],
                                    clock=lambda:self.now, active=lambda _:self.active, warning=lambda *_:0.)
        self.addCleanup(self.control.close)

    def feed(self, i, *, segment=1, tick=None, age=5, duplicate=False, visible=True,
             offset=-2, manual_plan=None):
        t = 100 + 17*i
        stamp = dict(shot(i,t), segment=segment, duplicate_image=duplicate, image=f"{i:08d}.jpg")
        sample = dict(state(i if tick is None else tick, t+offset, 2), segment=segment,
                      coordinate_status="valid")
        self.now = stamp["source_ns"] + age*MS
        plan = dict(state="test", context="near", action=manual_plan, move=None, cancel=False)
        with patch.object(self.control.explorer, "step", return_value=plan):
            self.control.observe(stamp, combat() if visible else menu(), [sample])
        return self.control.decision, Presenter().show(snapshot(stamp,self.control))

    def test_without_v_and_never_from_polls_or_send_attempts(self):
        self.keys.add(ord("V"))
        for _ in range(4):
            self.assertEqual(self.backend.blocked_reason(False), WAITING_FOREGROUND)
        first, panel = self.feed(0)
        self.assertFalse(first["armed"])
        self.assertNotIn("按 V", panel.recent)
        for _ in range(3):
            self.control.supervise()
        with self.assertRaises(InterlockChanged):
            self.backend.send(True)
        with self.assertRaises(InterlockChanged):
            self.backend.send_extra("left",True)
        self.user.SendInput.assert_not_called()
        second, panel = self.feed(1, manual_plan="attack")
        self.assertTrue(second["armed"])
        self.assertEqual(second["authorization_reason"], "foreground_ready")
        self.assertEqual(panel.mode,"自动操作")
        self.assertEqual(self.backend.owned, {"left"})
        self.keys.clear()
        self.control.supervise()
        self.keys.add(ord("V"))
        self.control.supervise()
        self.assertTrue(self.backend.armed)
        self.assertNotIn(ord("V"), [call.args[0] for call in self.user.GetAsyncKeyState.call_args_list])

    def test_menu_duplicate_stale_clock_no_future_and_segments(self):
        for i,change in enumerate([{}, {"tick":0}, {"offset":1}, {}, {"duplicate":True},
                                   {}, {"visible":False}, {}, {"age":60}, {}, {"segment":2}]):
            event, _ = self.feed(i, **change)
            self.assertFalse(event["armed"], i)
        self.assertTrue(self.feed(11,segment=2)[0]["armed"])
        self.user.SendInput.assert_not_called()

    def test_focus_loss_releases_attack_before_auto_resume_and_shutdown(self):
        self.feed(0)
        self.feed(1,manual_plan="attack")
        self.assertEqual(self.user.SendInput.call_count, 1)
        self.window.foreground.return_value = 41
        self.control.supervise()
        self.assertFalse(self.backend.armed)
        self.assertFalse(self.backend.owned)
        self.assertEqual(self.user.SendInput.call_count, 2)
        self.window.foreground.return_value = self.reader.hwnd
        self.control.supervise()
        self.assertFalse(self.feed(2,manual_plan="attack")[0]["armed"])
        self.assertEqual(self.user.SendInput.call_count, 2)
        resumed = self.feed(3,manual_plan="attack")[0]
        self.assertEqual(resumed["authorization"], 3)
        self.control.supervise(stop=True)
        self.assertFalse(self.backend.owned)
        self.assertFalse(self.feed(4)[0]["armed"])
        self.assertFalse(self.feed(5)[0]["armed"])
        self.assertEqual(self.user.SendInput.call_count, 4)

    def test_cursor_manual_input_and_inactive_segment_interrupt_confirmation(self):
        self.feed(0)
        self.keys.add(ord("A"))
        self.control.supervise()
        self.keys.clear()
        self.assertFalse(self.feed(1)[0]["armed"])
        self.user.WindowFromPoint.return_value = 44
        self.assertEqual(self.feed(2)[0]["reason"],"cursor_outside")
        self.user.WindowFromPoint.return_value = self.reader.hwnd
        self.assertFalse(self.feed(3)[0]["armed"])
        self.assertTrue(self.feed(4)[0]["armed"])
        self.active = False
        self.control.supervise()
        self.assertFalse(self.backend.armed)
        self.active = True
        self.assertFalse(self.feed(5)[0]["armed"])
        self.assertTrue(self.feed(6)[0]["armed"])
        self.now += 60*MS
        self.control.supervise()
        self.assertFalse(self.backend.armed)
        self.assertFalse(self.feed(11)[0]["armed"])
        self.assertTrue(self.feed(12)[0]["armed"])
        self.user.SendInput.assert_not_called()

    def test_interruption_mid_inference_cannot_rearm_or_send(self):
        self.feed(0)
        def invalidate(*args,**kwargs):
            self.window.foreground.return_value = 43
            return dict(score=.95,suggest=True)
        self.student.observe.side_effect = invalidate
        row,_ = self.feed(1)
        self.assertEqual(row["reason"],"focus_lost")
        self.assertFalse(row["armed"])
        self.user.SendInput.assert_not_called()


@unittest.skipUnless(sys.platform == "win32", "Windows exclusive file sharing")
class ForegroundRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.marker = self.root / teacher_stream.FOREGROUND_ACTIVE

    def test_recover_idle_marker_without_inheriting_its_stop(self):
        for content in (b"", b"1", b"111"):
            with self.subTest(content=content):
                self.marker.write_bytes(content)
                with teacher_stream.foreground_session(self.root) as stop:
                    self.assertFalse(stop())
                    with self.assertRaisesRegex(ValueError, "已有前台探索"):
                        with teacher_stream.foreground_session(self.root):
                            self.fail("duplicate controller")
                    self.assertIsNone(teacher_stream.request_guard_stop(self.root))
                    self.assertTrue(stop())
                self.assertFalse(self.marker.exists())

    def test_stop_cannot_report_success_for_an_orphan(self):
        self.marker.touch()
        with self.assertRaisesRegex(ValueError, "当前没有"):
            teacher_stream.request_guard_stop(self.root)
        self.assertFalse(self.marker.exists())

    def test_retry_delete_pending_only_once_and_only_on_start(self):
        self.marker.touch()
        exclusive = teacher_stream._exclusive_windows_file
        attempts = []
        def briefly_denied(path, **options):
            attempts.append(path)
            if len(attempts) == 1:
                raise PermissionError("delete pending")
            return exclusive(path, **options)
        with patch.object(teacher_stream, "_exclusive_windows_file", side_effect=briefly_denied):
            with teacher_stream.foreground_session(self.root) as stop:
                self.assertFalse(stop())
        self.assertEqual(attempts, [self.marker, self.marker])
        self.marker.touch()
        with patch.object(teacher_stream, "_exclusive_windows_file", side_effect=PermissionError) as probe:
            with self.assertRaisesRegex(ValueError, "权限"):
                with teacher_stream.foreground_session(self.root):
                    self.fail("access denied")
            self.assertEqual(probe.call_count, 2)
            probe.reset_mock()
            with self.assertRaisesRegex(ValueError, "未发送"):
                teacher_stream.request_guard_stop(self.root)
            probe.assert_called_once()
        self.assertEqual(self.marker.read_bytes(), b"")

    def test_active_recording_still_blocks_after_foreground_recovery(self):
        run = self.root / "run-previous"
        (run / "teacher").mkdir(parents=True)
        (run / teacher_stream.GUARD_ACTIVE).write_bytes(b"recording")
        self.marker.touch()
        with (run / "teacher/actions.jsonl").open("wb"):
            with self.assertRaisesRegex(ValueError, "已有持续录制"):
                with teacher_stream.foreground_session(self.root):
                    self.fail("recording already running")
            self.assertEqual(teacher_stream.request_guard_stop(self.root), run)
            self.assertTrue((run / teacher_stream.STOP_FILE).exists())
        self.assertFalse(self.marker.exists())
        with teacher_stream.foreground_session(self.root) as stop:
            self.assertFalse(stop())

    def test_unexpected_or_linked_file_is_preserved(self):
        self.marker.write_bytes(b"unrelated")
        with self.assertRaisesRegex(ValueError, "已保留"):
            with teacher_stream.foreground_session(self.root):
                self.fail("not our marker")
        self.assertEqual(self.marker.read_bytes(), b"unrelated")
        self.marker.write_bytes(b"1")
        # Exercise both guards without requiring NTFS link creation privileges.
        for links, flags in ((2, 0), (1, teacher_stream.stat.FILE_ATTRIBUTE_REPARSE_POINT)):
            info = Mock(st_mode=self.marker.stat().st_mode, st_nlink=links, st_file_attributes=flags)
            with patch.object(teacher_stream.os, "fstat", return_value=info):
                with self.assertRaisesRegex(ValueError, "已保留"):
                    teacher_stream.request_guard_stop(self.root)
            self.assertEqual(self.marker.read_bytes(), b"1")

    def test_another_controller_can_win_the_retry(self):
        retire = teacher_stream._retire_idle_foreground_marker
        self.marker.touch()
        with ExitStack() as competitor:
            def race(marker):
                self.assertTrue(retire(marker))
                self.winner = competitor.enter_context(teacher_stream.foreground_session(self.root))
                return True
            with patch.object(teacher_stream, "_retire_idle_foreground_marker", side_effect=race):
                with self.assertRaisesRegex(ValueError, "已有前台探索"):
                    with teacher_stream.foreground_session(self.root):
                        self.fail("stole a newly created marker")
            self.assertFalse(self.winner())
            teacher_stream.request_guard_stop(self.root)
            self.assertTrue(self.winner())
        self.assertFalse(self.marker.exists())


class SessionTests(unittest.TestCase):
    def test_only_one_owner_and_stop_does_not_carry_to_next_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with teacher_stream.foreground_session(root) as stopped:
                self.assertFalse(stopped())
                with self.assertRaises(ValueError), teacher_stream.foreground_session(root):
                    self.fail("duplicate automatic controller")
                self.assertIsNone(teacher_stream.request_guard_stop(root))
                self.assertTrue(stopped())
            self.assertFalse((root / teacher_stream.FOREGROUND_ACTIVE).exists())
            with teacher_stream.foreground_session(root) as stopped:
                self.assertFalse(stopped())
            with self.assertRaises(ValueError):
                teacher_stream.request_guard_stop(root)

    def test_auto_wait_can_be_cancelled_after_old_timeout(self):
        window, reader = Mock(), Mock(hwnd=9)
        window.foreground.return_value = 9
        reader.sample.side_effect = teacher_live.NoState("outside_reflection")
        times = iter([0,1,200_000_000_000])
        with patch.object(teacher_live, "Sekiro106",return_value=reader), patch("builtins.print"):
            result = teacher_live.wait_for_fight(window,None,clock=lambda:next(times),
                          sleep=Mock(),stop_requested=Mock(side_effect=[False,True]))
        self.assertEqual(result,(None,None))
        reader.close.assert_called_once()

    def test_new_window_during_wait_is_verified_again(self):
        window, old, current = Mock(), Mock(hwnd=9), Mock(hwnd=12)
        window.foreground.side_effect = [9, 12, 12, 12, 12]
        old.sample.side_effect = teacher_live.NoState("outside_reflection")
        current.sample.side_effect = [dict(target_id=1110800, state_tick=i) for i in (2, 3)]
        with patch.object(teacher_live, "Sekiro106",side_effect=[old,current]) as verify:
            reader, state = teacher_live.wait_for_fight(window,None,sleep=Mock())
        self.assertIs(reader, current)
        self.assertEqual((state["target_id"], state["state_tick"]), (1110800, 3))
        self.assertEqual(verify.call_count,2)
        self.assertTrue(all(c.kwargs["boss"] == "auto" for c in verify.call_args_list))
        old.close.assert_called_once()

    def test_no_automatic_input_for_other_modes(self):
        with redirect_stderr(StringIO()):
            for args in [[], ["--weapon-live","simulate","--explore","peril","--sequence-trial"],
                         ["--weapon-live","right-mouse"]]:
                with self.assertRaises(SystemExit):
                    teacher_live.main(["--output","unused","--auto-foreground", *args])


if __name__ == "__main__":
    unittest.main()

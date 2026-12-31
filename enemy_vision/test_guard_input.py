"""Mock Win32, window, and session calls. Never use a real input device."""

import ctypes as ct
import unittest
from unittest.mock import Mock, patch

from enemy_vision import guard_input as guard
from enemy_vision import game_window
from enemy_vision.explore_input import WindowsExplorer


class GuardInputTests(unittest.TestCase):
    def setUp(self):
        self.keys = set()
        self.user = Mock()
        self.user.GetAsyncKeyState.side_effect = lambda k: -32768 if k in self.keys else 1
        self.user.SendInput.return_value = 1
        self.user.MapVirtualKeyW.return_value = 0x25
        self.user.GetSystemMetrics.return_value = 0
        self.user.WindowFromPoint.return_value = 0x100000042
        self.window = Mock()
        self.window.foreground.return_value = self.user.WindowFromPoint.return_value
        self.window.rect.side_effect = self.rect
        self.reader = Mock(window=self.window, hwnd=self.window.foreground.return_value,
                           pid=173, handle=790)
        self.reader.api.window_pid.return_value = self.reader.pid
        self.enterContext(patch.object(guard, "_user32", return_value=self.user))
        self.enterContext(patch.object(ct, "set_last_error", create=True))
        self.error = self.enterContext(patch.object(ct, "get_last_error", create=True))

    @staticmethod
    def rect(hwnd, address):
        address._obj.right, address._obj.bottom = 960, 540
        return 1

    def backend(self):
        dev = guard.WindowsGuard(self.window,self.reader)
        self.assertEqual(dev.blocked_reason(False), guard.WAITING_FOREGROUND)
        dev.armed = True
        return dev

    def real_window(self):
        """Construct the live adapter. Only the underlying Win32 calls are fake."""
        def title(hwnd, buffer, capacity):
            buffer.value = "Sekiro"
            return len(buffer.value)

        self.user.GetForegroundWindow.return_value = self.reader.hwnd
        self.user.GetWindowTextW.side_effect = title
        self.user.IsIconic.return_value = False
        self.user.GetClientRect.side_effect = self.rect
        with patch.object(game_window.sys, "platform", "win32"), \
                patch.object(ct, "WinDLL", create=True, return_value=self.user):
            window = game_window.SekiroWindow()
        self.reader.window = window
        return window

    def test_live_explorer_checks_the_real_window_adapter_on_first_frame(self):
        window = self.real_window()
        dev = WindowsExplorer(window, self.reader)
        self.assertEqual(dev.blocked_reason(False), guard.WAITING_FOREGROUND)
        self.assertEqual(self.user.GetClientRect.call_args.args[0], self.reader.hwnd)
        self.assertEqual(window.rect.argtypes, (guard.wt.HWND, ct.POINTER(guard.wt.RECT)))
        self.assertIs(window.rect.restype, guard.wt.BOOL)

        def convert(hwnd, pointer):
            pointer._obj.x, pointer._obj.y = x, y
            return 1

        self.user.ScreenToClient.side_effect = convert
        for x, y, inside in ((0,0,True), (959,539,True), (960,0,False), (0,540,False),
                             (-1,0,False), (0,-1,False)):
            with self.subTest(x=x, y=y):
                dev.armed = True
                self.assertEqual(dev.blocked_reason(False), None if inside else "cursor_outside")
                self.assertEqual(dev.armed, inside)
        x, y = 100, 50
        self.user.GetClientRect.side_effect = None
        self.user.GetClientRect.return_value = 0
        dev.armed = True
        self.assertEqual(dev.blocked_reason(False), "cursor_outside")
        self.assertFalse(dev.armed)
        self.user.SendInput.assert_not_called()

    def test_read_only_check_probes_client_bounds_without_game_or_input(self):
        window = self.real_window()
        self.user.GetDesktopWindow.return_value = 0x100000010
        window.check_client_rect()
        self.assertEqual(self.user.GetClientRect.call_args.args[0], 0x100000010)
        self.user.GetClientRect.side_effect = None
        for result in (0, 1):  # Failed call, then an empty client.
            self.user.GetClientRect.return_value = result
            with self.assertRaisesRegex(OSError, "客户区"):
                window.check_client_rect()
        self.user.GetForegroundWindow.assert_not_called()
        self.user.SendInput.assert_not_called()

    def test_poll_and_keyboard_never_reenable_after_focus_loss(self):
        dev = self.backend()
        self.window.foreground.return_value = 1
        self.assertEqual(dev.blocked_reason(False),"focus_lost")
        self.window.foreground.return_value = self.reader.hwnd
        for key in ("V","K"):
            self.keys.add(ord(key))
            self.assertEqual(dev.blocked_reason(False),guard.WAITING_FOREGROUND)
            with self.assertRaises(guard.InterlockChanged):
                dev.send(True)
        self.assertFalse(dev.armed)
        self.user.SendInput.assert_not_called()

    def test_right_mouse_without_motion_and_unconditional_release(self):
        backend = self.backend()
        backend.send(True)
        self.keys.add(2)
        self.assertIsNone(backend.blocked_reason(True))
        self.reader.handle = None
        self.window.foreground.return_value = None
        self.keys.clear()
        backend.send(False)
        self.assertEqual(self.user.SendInput.call_count, 2)
        for call, flags in zip(self.user.SendInput.call_args_list, (8, 16)):
            count, pointer, size = call.args
            event = pointer._obj
            self.assertEqual((count, size, event.type), (1, 40, 0))
            self.assertEqual((event.mi.dx, event.mi.dy, event.mi.dwFlags), (0, 0, flags))

    def test_replaced_or_closed_window_fails_closed(self):
        backend = self.backend()
        self.reader.api.window_pid.return_value += 1
        self.assertEqual(backend.blocked_reason(False), "window_changed")
        self.reader.api.window_pid.side_effect = OSError("closed")
        self.assertEqual(backend.blocked_reason(True), "window_changed")
        self.user.SendInput.assert_not_called()

    def test_modifiers_and_preexisting_button(self):
        for conflict in (2,0x10,0x11,0x12,0x5B,0x5C):
            with self.subTest(key=conflict):
                self.keys.clear()
                backend = self.backend()
                self.keys.add(conflict)
                reason = "already_pressed" if conflict == 2 else "modifier_pressed"
                with self.assertRaisesRegex(OSError, reason):
                    backend.send(True)
                self.assertFalse(backend.armed)
        self.user.SendInput.assert_not_called()

    def test_mouse_must_be_inside_game_client_with_unambiguous_buttons(self):
        backend = self.backend()
        self.user.WindowFromPoint.return_value = 123
        self.assertEqual(backend.blocked_reason(False), "cursor_outside")
        self.keys.clear()
        backend.blocked_reason(False)
        self.user.WindowFromPoint.return_value = self.reader.hwnd
        self.window.rect.side_effect = None  # Empty client area
        self.assertEqual(backend.blocked_reason(False), "cursor_outside")
        self.keys.clear()
        backend.blocked_reason(False)
        self.user.GetSystemMetrics.return_value = 1
        self.assertEqual(backend.blocked_reason(False), "swapped_buttons")
        self.user.SendInput.assert_not_called()

    def test_failed_insert_including_unspecified_windows_error(self):
        backend = self.backend()
        self.user.SendInput.return_value = 0
        for down, code in ((True, 5), (False, 0)):
            self.error.return_value = code
            with self.assertRaisesRegex(OSError, f"Win32 错误码 {code}"):
                backend.send(down)

    def test_invalid_window_and_missing_scan_code_cannot_send(self):
        self.user.MapVirtualKeyW.return_value = 0
        with self.assertRaises(OSError):
            WindowsExplorer(self.window,self.reader)
        self.reader.handle = None
        with self.assertRaises(ValueError):
            self.backend()
        self.user.SendInput.assert_not_called()

"""Opt-in Windows guard button for a verified Sekiro106 session.

The controller owns press/release pairing and must release on interruption.
SendInput reports insertion into the OS input stream, not in-game acceptance.
"""

import ctypes as ct
from ctypes import wintypes as wt
import errno
import sys


WAITING_FOREGROUND = "waiting_foreground"
_MODIFIERS = (0x10, 0x11, 0x12, 0x5B, 0x5C)  # Shift, Ctrl, Alt, left/right Win


# INPUT uses the full, naturally aligned union even for a single keyboard event.
class _Mouse(ct.Structure):
    _fields_ = [("dx", ct.c_int32), ("dy", ct.c_int32), ("mouseData", ct.c_uint32),
                ("dwFlags", ct.c_uint32), ("time", ct.c_uint32), ("dwExtraInfo", ct.c_size_t)]


class _Keyboard(ct.Structure):
    _fields_ = [("wVk", ct.c_uint16), ("wScan", ct.c_uint16), ("dwFlags", ct.c_uint32),
                ("time", ct.c_uint32), ("dwExtraInfo", ct.c_size_t)]


class _Payload(ct.Union):
    _fields_ = [("mi", _Mouse), ("ki", _Keyboard)]


class _Input(ct.Structure):
    _anonymous_ = ("data",)
    _fields_ = [("type", ct.c_uint32), ("data", _Payload)]


def _user32():
    if sys.platform != "win32" or ct.sizeof(_Input) != 40:
        raise OSError("防御操作需要 64 位 Windows 和 64 位 Python。")
    user = ct.WinDLL("user32", use_last_error=True)

    def bind(fn, result, *args):
        fn.argtypes, fn.restype = args, result

    bind(user.SendInput, wt.UINT, wt.UINT, ct.POINTER(_Input), ct.c_int)
    bind(user.GetAsyncKeyState, wt.SHORT, ct.c_int)
    bind(user.MapVirtualKeyW, wt.UINT, wt.UINT, wt.UINT)
    bind(user.GetCursorPos, wt.BOOL, ct.POINTER(wt.POINT))
    bind(user.WindowFromPoint, wt.HWND, wt.POINT)
    bind(user.ScreenToClient, wt.BOOL, wt.HWND, ct.POINTER(wt.POINT))
    bind(user.GetSystemMetrics, ct.c_int, ct.c_int)
    return user


class InterlockChanged(PermissionError):
    """The final interlock check refused a press before SendInput was called."""


class WindowsGuard:
    live = True
    auto_foreground = True
    binding = "right-mouse"

    def __init__(self, window, reader):
        self._window, self._reader = window, reader
        self._hwnd, self._pid = reader.hwnd, reader.pid
        if not self._hwnd or not self._pid or window is not reader.window or not reader.handle:
            raise ValueError("防御操作需要已验证的游戏窗口。")
        self._user = _user32()
        self._down = _Input(type=0, mi=_Mouse(dwFlags=0x0008))
        self._up = _Input(type=0, mi=_Mouse(dwFlags=0x0010))
        self.armed, self.generation = False, 0
        self.sent_presses = 0
        self.transition = WAITING_FOREGROUND

    def disarm(self, reason="interrupted"):
        """Only fresh, verified combat frames can restore authorization."""
        if self.armed:
            self.armed = False
            self.generation += 1
            self.transition = reason

    def _pressed(self, key):
        # Only the high bit describes the current state.
        return bool(self._user.GetAsyncKeyState(key) & 0x8000)

    def _cursor_in_game(self):
        point, rect = wt.POINT(), wt.RECT()
        return (self._user.GetCursorPos(ct.byref(point))
                and self._user.WindowFromPoint(point) == self._hwnd
                and self._user.ScreenToClient(self._hwnd, ct.byref(point))
                and self._window.rect(self._hwnd, ct.byref(rect))
                and rect.left <= point.x < rect.right and rect.top <= point.y < rect.bottom)

    def _modified(self):
        return any(self._pressed(key) for key in _MODIFIERS)

    def _interlock(self, held):
        reader = self._reader
        if (not reader.handle or reader.hwnd != self._hwnd or reader.pid != self._pid
                or reader.api.window_pid(self._hwnd) != self._pid):
            return "window_changed"
        if self._window.foreground() != self._hwnd:
            return "focus_lost"
        if self._modified():
            return "modifier_pressed"
        if not held and self._pressed(0x02):
            return "already_pressed"
        # GetAsyncKeyState uses physical buttons. Decline an ambiguous mapping.
        if self._user.GetSystemMetrics(23):
            return "swapped_buttons"
        if not self._cursor_in_game():
            return "cursor_outside"
        # Polls and final SendInput checks may revoke, never grant, control.
        return None if self.armed else WAITING_FOREGROUND

    def blocked_reason(self, held: bool) -> str | None:
        try:
            reason = self._interlock(held)
        except OSError:
            reason = "window_changed"
        if reason not in (None, WAITING_FOREGROUND):
            self.disarm(reason)
        return reason

    def send(self, down: bool) -> None:
        if type(down) is not bool:
            raise TypeError("防御指令必须明确指定按下或松开。")
        event = self._down if down else self._up
        if down:
            reason = self.blocked_reason(False)
            if reason:
                raise InterlockChanged(errno.EACCES, reason)
        self._issue(event)
        if down:
            self.sent_presses += 1

    def _issue(self, event):
        ct.set_last_error(0)
        if self._user.SendInput(1, ct.byref(event), ct.sizeof(_Input)) != 1:
            code = ct.get_last_error()
            raise OSError(code, f"SendInput 未提交输入，Win32 错误码 {code}", None, code)

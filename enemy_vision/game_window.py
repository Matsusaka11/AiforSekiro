"""Window identity and timing constants shared by capture and replay."""
import ctypes as ct
from ctypes import wintypes as wt
import sys


FPS = 60
NS = 1_000_000_000


class SekiroWindow:
    """Foreground identity and client bounds for the live input interlock."""

    def __init__(self):
        if sys.platform != "win32":
            raise OSError("实时采集需要 Windows。")
        user = ct.WinDLL("user32", use_last_error=True)

        def bind(function, result, *args):
            function.restype = result
            function.argtypes = args
            return function

        self.dpi_aware = bind(user.SetProcessDPIAware, wt.BOOL)
        self.front = bind(user.GetForegroundWindow, wt.HWND)
        self.title = bind(user.GetWindowTextW, ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int)
        self.minimized = bind(user.IsIconic, wt.BOOL, wt.HWND)
        self.rect = bind(user.GetClientRect, wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))
        self._desktop = bind(user.GetDesktopWindow, wt.HWND)

    def check_client_rect(self):
        """Probe the cursor interlock's binding without requiring a running game."""
        hwnd, rect = self._desktop(), wt.RECT()
        if (not hwnd or not self.rect(hwnd, ct.byref(rect))
                or rect.right <= rect.left or rect.bottom <= rect.top):
            raise OSError("无法读取窗口客户区范围，不能核对鼠标位置。")

    def foreground(self):
        hwnd = self.front()
        title = ct.create_unicode_buffer(64)
        if hwnd and not self.minimized(hwnd) and self.title(hwnd, title, len(title)):
            if title.value.casefold() == "sekiro":
                return hwnd
        return None

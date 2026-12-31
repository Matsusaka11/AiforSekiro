"""Windows Graphics Capture for one verified game HWND, restricted to its client."""

import ctypes as ct
from ctypes import wintypes as wt
from importlib.metadata import version
from pathlib import Path
import sys
import time

import cv2

from .position_pairs import MAX_ARRIVAL_NS, MAX_SOURCE_LEAD_NS


SITE = Path(__file__).resolve().parents[1] / ".build" / "capture-deps" / "site"


def capture_class():
    if str(SITE) not in sys.path and SITE.is_dir():
        sys.path.insert(0, str(SITE))
    try:
        from windows_capture import WindowsCapture
        if version("windows-capture") != "2.0.1":
            raise ImportError("unexpected windows-capture version")
        return WindowsCapture
    except ImportError as error:
        raise OSError("缺少 windows-capture 2.0.1，请参照 training_mod/README.md 安装。") from error


def qpc_offset_ns():
    """Map Windows SystemRelativeTime (QPC, in 100 ns units) into perf_counter_ns."""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    rate, ticks = ct.c_int64(), ct.c_int64()
    if not kernel.QueryPerformanceFrequency(ct.byref(rate)) or rate.value <= 0:
        raise OSError("无法读取系统计时频率。")
    measurements = []
    for _ in range(12):
        before = time.perf_counter_ns()
        if not kernel.QueryPerformanceCounter(ct.byref(ticks)):
            raise OSError("无法读取系统时钟。")
        after = time.perf_counter_ns()
        qpc_ns = ticks.value * 1_000_000_000 // rate.value
        measurements.append((after - before, (before + after) // 2 - qpc_ns))
    width, offset = min(measurements)
    if width > 1_000_000:
        raise OSError("无法可靠比对采集时钟。")
    return offset


def client_box(width, height, origin, size, bounds):
    """Resolve the capture surface against extended or regular window bounds."""
    w, h = size
    if w < 1 or h < 1:
        return None
    if (width, height) == size:
        return 0, 0, w, h
    for left, top, right, bottom in bounds:
        if (right - left, bottom - top) != (width, height):
            continue
        x, y = origin[0] - left, origin[1] - top
        if x >= 0 and y >= 0 and x + w <= width and y + h <= height:
            return x, y, x + w, y + h
    return None


class ClientArea:
    def __init__(self):
        user = ct.WinDLL("user32", use_last_error=True)
        self.to_screen = user.ClientToScreen
        self.to_screen.argtypes = wt.HWND, ct.POINTER(wt.POINT)
        self.rect = user.GetClientRect
        self.outer = user.GetWindowRect
        self.rect.argtypes = self.outer.argtypes = wt.HWND, ct.POINTER(wt.RECT)
        self.extended = ct.WinDLL("dwmapi").DwmGetWindowAttribute
        self.extended.argtypes = wt.HWND, wt.DWORD, wt.LPVOID, wt.DWORD

    def box(self, hwnd, width, height):
        client, origin, rect = wt.RECT(), wt.POINT(), wt.RECT()
        if not self.rect(hwnd, ct.byref(client)) or not self.to_screen(hwnd, ct.byref(origin)):
            return None
        size = (client.right, client.bottom)
        bounds = []
        if size != (width, height):
            if self.extended(hwnd, 9, ct.byref(rect), ct.sizeof(rect)) == 0:
                bounds.append((rect.left, rect.top, rect.right, rect.bottom))
            if self.outer(hwnd, ct.byref(rect)):
                bounds.append((rect.left, rect.top, rect.right, rect.bottom))
        return client_box(width, height, (origin.x, origin.y), size, bounds)


class WindowSource:
    """Own the WGC event thread. No monitor or title-substring fallback."""

    def __init__(self, window, hwnd):
        if not hwnd:
            raise ValueError("缺少已验证的游戏窗口。")
        self.window, self.hwnd = window, hwnd
        self.area = ClientArea()
        self.offset = qpc_offset_ns()
        self.capture = capture_class()(window_hwnd=hwnd, cursor_capture=False)
        self.control = None
        self.closing = False

    def start(self, sink):
        @self.capture.event
        def on_frame_arrived(frame, capture_control):
            try:
                start = time.perf_counter_ns()
                if self.closing or not sink.active.is_set():
                    return
                if self.window.foreground() != self.hwnd:
                    sink.reject("focus_lost")
                    return
                source = int(frame.timespan) * 100 + self.offset
                if source <= 0 or source > start + MAX_SOURCE_LEAD_NS:
                    raise ValueError("WGC 图像时间与本机计时器不一致。")
                sink.health.arrived(start, start - source)
                if start - source > MAX_ARRIVAL_NS:
                    sink.reject("stale_frame")
                    return
                box = self.area.box(self.hwnd, frame.width, frame.height)
                if not box:
                    sink.reject("client_geometry")
                    return
                x0, y0, x1, y1 = box
                # The mapped BGRA surface belongs to WGC. Detach before returning.
                pixels = cv2.cvtColor(frame.frame_buffer[y0:y1, x0:x1], cv2.COLOR_BGRA2BGR)
                end = time.perf_counter_ns()
                if self.window.foreground() != self.hwnd:
                    sink.reject("focus_lost")
                    return
                sink.submit(pixels, source, start, end)
            except BaseException as error:
                sink.fail(error)
                capture_control.stop()

        @self.capture.event
        def on_closed():
            if not self.closing:
                sink.fail(OSError("游戏窗口的 WGC 采集会话已关闭。"))

        self.control = self.capture.start_free_threaded()

    def check(self):
        if self.control is not None and self.control.is_finished():
            self.close()
            raise OSError("Windows 图像采集线程提前结束。")

    def close(self):
        self.closing = True
        if self.control is not None:
            control, self.control = self.control, None
            if control.is_finished():
                control.wait()
            else:
                control.stop()

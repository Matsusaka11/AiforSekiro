"""Exercise WGC timestamps and callbacks without opening a real window or capture."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from enemy_vision import wgc


class ClientBoxTests(unittest.TestCase):
    def test_client_only_and_negative_monitor_coordinates(self):
        size = (960, 540)
        self.assertEqual(wgc.client_box(*size, (-1200, 20), size, []), (0, 0, *size))
        bounds = [(-1201, 8, -239, 561), (-1205, 0, -235, 565)]
        self.assertEqual(wgc.client_box(962, 553, (-1200, 20), size, bounds), (1, 12, 961, 552))
        self.assertEqual(wgc.client_box(970, 565, (-1200, 20), size, bounds), (5, 20, 965, 560))

    def test_unmatched_or_out_of_bounds_client_has_no_fallback(self):
        for origin, size in [((1, 2), (0, 6)), ((1, 2), (6, 0)), ((-1, 0), (4, 4)),
                             ((6, 6), (5, 4)), ((0, 8), (4, 4))]:
            with self.subTest(origin=origin, size=size):
                self.assertIsNone(wgc.client_box(10, 10, origin, size, [(0, 0, 10, 10)]))
        self.assertIsNone(wgc.client_box(10, 10, (1, 1), (5, 4), [(0, 0, 11, 11)]))


class ClockTests(unittest.TestCase):
    def setUp(self):
        self.kernel = self.enterContext(patch.object(wgc.ct, "WinDLL", create=True)).return_value
        self.clock = self.enterContext(patch.object(wgc, "time")).perf_counter_ns

        def set_value(out, value):
            out._obj.value = value
            return True

        self.kernel.QueryPerformanceFrequency.side_effect = lambda p: set_value(p, 2_000_000)
        self.kernel.QueryPerformanceCounter.side_effect = lambda p: set_value(p, 2000)

    def test_offset_uses_midpoint_of_shortest_clock_measurement(self):
        # 2,000 ticks at 2 MHz is exactly 1,000,000 ns.
        self.clock.side_effect = [990_000, 999_000] * 11 + [999_870, 999_890]
        self.assertEqual(wgc.qpc_offset_ns(), -120)

    def test_clock_with_excessive_uncertainty_fails_closed(self):
        self.clock.side_effect = [0, 1_000_001] * 12
        with self.assertRaises(OSError):
            wgc.qpc_offset_ns()


class WindowSourceTests(unittest.TestCase):
    def setUp(self):
        self.area = self.enterContext(patch.object(wgc, "ClientArea")).return_value
        self.area.box.return_value = (1, 2, 5, 4)
        self.enterContext(patch.object(wgc, "qpc_offset_ns", return_value=-17))
        self.clock = self.enterContext(patch.object(wgc, "time")).perf_counter_ns
        self.clock.return_value = 200_000_000
        self.factory = Mock()
        self.enterContext(patch.object(wgc, "capture_class", return_value=self.factory))
        capture = self.factory.return_value
        self.control = capture.start_free_threaded.return_value
        self.control.is_finished.return_value = False
        self.callbacks = {}

        def register(function):
            self.callbacks[function.__name__] = function
            return function

        capture.event.side_effect = register
        self.window = Mock()
        self.window.foreground.return_value = 29
        self.sink = Mock()
        self.sink.active.is_set.return_value = True
        self.callback_control = Mock()
        self.source = wgc.WindowSource(self.window, 29)
        self.addCleanup(self.source.close)
        self.source.start(self.sink)
        self.frame = SimpleNamespace(width=6, height=5, timespan=1_999_998,
                                     frame_buffer=np.arange(5 * 6 * 4, dtype=np.uint8).reshape(5, 6, 4))

    def arrive(self):
        self.callbacks["on_frame_arrived"](self.frame, self.callback_control)

    def test_client_crop_detached_bgr_and_clock_conversion(self):
        self.factory.assert_called_once_with(window_hwnd=29, cursor_capture=False)
        self.clock.side_effect = [200_000_000, 200_003_000]
        expected = self.frame.frame_buffer[2:4, 1:5, :3].copy()
        self.arrive()
        self.area.box.assert_called_once_with(29, 6, 5)
        self.sink.submit.assert_called_once()
        pixels, source_ns, start, end = self.sink.submit.call_args.args
        self.assertEqual((source_ns, start, end), (199_999_783, 200_000_000, 200_003_000))
        self.assertFalse(np.shares_memory(pixels, self.frame.frame_buffer))
        self.frame.frame_buffer.fill(0)
        np.testing.assert_array_equal(pixels, expected)
        self.sink.fail.assert_not_called()

    def test_missing_window_is_never_replaced_with_desktop_capture(self):
        with self.assertRaises(ValueError):
            wgc.WindowSource(self.window, None)
        self.assertEqual(self.factory.call_count, 1)

    def test_focus_loss_before_or_during_callback(self):
        self.window.foreground.side_effect = [None, 29, 30]
        self.arrive()
        self.area.box.assert_not_called()
        self.arrive()
        self.area.box.assert_called_once()
        self.assertEqual([call.args for call in self.sink.reject.call_args_list],
                         [("focus_lost",), ("focus_lost",)])
        self.sink.submit.assert_not_called()
        self.sink.fail.assert_not_called()

    def test_stale_and_unrecognized_geometry_are_recoverable(self):
        self.frame.timespan = 1_000_000  # 100 ms plus 17 ns old.
        self.arrive()
        self.sink.health.arrived.assert_called_once_with(200_000_000, 100_000_017)
        self.sink.reject.assert_called_once_with("stale_frame")
        self.area.box.assert_not_called()
        self.frame.timespan = 2_000_000
        self.area.box.return_value = None
        self.arrive()
        self.sink.reject.assert_called_with("client_geometry")
        self.sink.submit.assert_not_called()
        self.sink.fail.assert_not_called()
        self.callback_control.stop.assert_not_called()

    def test_nonpositive_or_future_timestamp_stops_callback(self):
        for value in (0, 2_170_000):
            with self.subTest(timespan=value):
                self.sink.reset_mock()
                self.callback_control.reset_mock()
                self.frame.timespan = value
                self.arrive()
                self.sink.fail.assert_called_once()
                self.assertIsInstance(self.sink.fail.call_args.args[0], ValueError)
                self.callback_control.stop.assert_called_once()
        self.area.box.assert_not_called()
        self.sink.submit.assert_not_called()

    def test_inactive_and_closed_sources_ignore_pending_frames(self):
        self.sink.active.is_set.return_value = False
        self.arrive()
        self.sink.active.is_set.return_value = True
        self.source.close()
        self.source.close()
        self.arrive()
        self.callbacks["on_closed"]()
        self.window.foreground.assert_not_called()
        self.sink.submit.assert_not_called()
        self.sink.fail.assert_not_called()
        self.control.stop.assert_called_once()
        self.control.wait.assert_not_called()

    def test_unexpected_close_notifies_sink_and_joins_finished_thread(self):
        self.callbacks["on_closed"]()
        self.sink.fail.assert_called_once()
        self.assertIsInstance(self.sink.fail.call_args.args[0], OSError)
        self.control.is_finished.return_value = True
        self.source.close()
        self.control.wait.assert_called_once()
        self.control.stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Validate timestamps and receipt provenance without a native device."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import guard_latency as timing


class LatencyTests(unittest.TestCase):
    def test_frame_counts_use_exact_sixtieths(self):
        values = timing.distribution([-1,16_666_666,16_666_667,33_333_333,33_333_334])
        self.assertEqual((values['negative'],values['over_one_frame'],values['over_two_frames']),(1,3,1))

    def test_empty_and_signed_latencies(self):
        self.assertIsNone(timing.distribution([])["p95_ms"])
        result = timing.distribution([-1_000_000,2_000_000,3_000_000])
        self.assertEqual((result["median_ms"],result["negative"],result["max_ms"]),(2.,1,3.))

    def test_replay_cannot_be_logged_as_a_live_receipt(self):
        cfg = dict(live_input=False,replay=False,binding="simulate")
        summary = dict(guard_test=cfg,status="finished",nominal_fps=60,clock="perf_counter_ns")
        with TemporaryDirectory() as folder:
            for wrong in (dict(live_input=True),dict(binding="right-mouse"),dict(replay=True)):
                meta = dict(summary, guard_test=dict(cfg,**wrong))
                with patch.object(timing,"_frames",return_value=(meta,[])),self.assertRaises(ValueError):
                    timing.checked(Path(folder))

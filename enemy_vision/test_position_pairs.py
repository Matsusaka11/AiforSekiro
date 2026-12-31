"""Eligibility of timestamped samples at live decision time."""
import unittest

from .position_pairs import MAX_ARRIVAL_NS, MAX_SOURCE_LEAD_NS, past_sample, source_time_ns
from .recording import online_pairs
from .state_features import motion_samples
from .test_recording import MS, shot, state


class PairTests(unittest.TestCase):
    def setUp(self):
        self.frame = shot(1,100)
        self.row = next(motion_samples([state(1,95,3)]))

    def test_either_clock_may_limit_availability(self):
        future = dict(self.row,sample_ns=101*MS,sample_end_ns=101*MS)
        lead = dict(self.frame,source_ns=102*MS)
        self.assertEqual(source_time_ns(lead),102*MS)
        self.assertEqual(past_sample(lead,[self.row,future],None),("ok",self.row))
        lag = dict(self.frame,source_ns=94*MS)
        self.assertEqual(past_sample(lag,[self.row,future],None),("no_past_sample",None))
        for bad in (0,-1,None,1.5,100*MS+MAX_SOURCE_LEAD_NS+1):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                source_time_ns(dict(self.frame,source_ns=bad))

    def test_unusable_frames_and_untrusted_coordinates(self):
        for status, fields in [("stale_frame",dict(source_ns=100*MS-MAX_ARRIVAL_NS-1)),
                               ("duplicate_image",dict(duplicate_image=True)),
                               ("slow_capture",dict(capture_end_ns=120*MS)),
                               ("before_track",dict(track_start_ns=102*MS))]:
            with self.subTest(status=status):
                self.assertEqual(past_sample(dict(self.frame,**fields),[self.row],None),(status,None))
        for name in ("episode","segment","target_id","track_start_ns","run_id"):
            actual = past_sample(self.frame,[dict(self.row,**{name: -1})],None)
            self.assertEqual(actual, ("different_track",None))
        for status, fields in [("stale",dict(sample_ns=91*MS)),("before_track",dict(sample_start_ns=-1)),
                               ("slow_sample",dict(coordinate_status="slow")),
                               ("invalid_state",dict(sample_end_ns=96*MS)),
                               ("invalid_state",dict(enemy_xyz=None)),
                               ("no_past_sample",dict(coordinate_status="pending"))]:
            with self.subTest(status=status):
                self.assertEqual(past_sample(self.frame,[dict(self.row,**fields)],None),(status,None))

    def test_repeated_ticks_and_reversed_clock(self):
        self.assertEqual(past_sample(self.frame,[self.row],("demo",1,1)),("repeated_tick",None))
        with self.assertRaises(ValueError):
            list(online_pairs([self.frame],[state(1,90,3),state(2,80,4)]))

    def test_distant_future_and_teacher_values_are_absent_from_reconstruction(self):
        frame, rows = next(online_pairs([self.frame],[state(1,95,3),state(2,101,1)]))
        self.assertEqual(len(rows),1)
        self.assertNotIn("wolf_hp",rows[0])
        self.assertNotIn("enemy_posture",rows[0])
        self.assertEqual(past_sample(frame,rows,None)[0],"ok")

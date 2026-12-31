"""Synthetic fixtures only. No game process, recorded data or keyboard required."""
import json
from math import cos, pi, sin
import unittest

import cv2
import numpy as np

from .state_features import motion_samples
from .test_recording import MS, shot, state
from .weapon_geometry import Geometry
from .guard_marker import marker
from .recording import online_pairs
from .weapon_track import Blade, Motion, WeaponTracker, _rates, candidates, gap, sweep


def picture(x=500, y=160, angle=.2, length=110):
    im = np.zeros((540, 960, 3), np.uint8)
    if x is not None:
        dx, dy = cos(angle)*length*.5, sin(angle)*length*.5
        cv2.line(im, (round(x-dx), round(y-dy)), (round(x+dx), round(y+dy)), (255, 0, 255), 7)
    return im


class WeaponTests(unittest.TestCase):
    def test_recenter_only_with_observed_neighbor(self):
        tracker = WeaponTracker()
        fixed = WeaponTracker(follow_lock=False)
        for i, x in enumerate((548, 565, 583, 610)):
            im = picture()
            cv2.circle(im, (x, 270), 2, (255, 255, 255), -1)
            out = tracker.observe(i*17*MS, im)
            original = fixed.observe(i*17*MS, im)
            self.assertAlmostEqual(out["lock"][0], x, delta=1)
        self.assertEqual(out["lock_source"], "follow")
        self.assertIsNone(original["lock"])
        self.assertIsNone(tracker.observe(70*MS, picture())["lock"])
        self.assertIsNone(tracker.observe(87*MS, im)["lock"])
        self.assertIsNone(WeaponTracker().observe(1, im)["lock"])

    def test_wall_does_not_switch_to_bright_scenery(self):
        tracker = WeaponTracker()
        for i, (x, y) in enumerate(((545, 290), (572, 328), (601, 368))):
            im = picture()
            cv2.circle(im, (x, y), 2, (255, 255, 255), -1)
            if i == 2:
                cv2.circle(im, (538, 226), 2, (255, 255, 255), -1)
            row = tracker.observe(17*i*MS, im)
            np.testing.assert_allclose(row["lock"], [x, y], atol=1.)

    def test_angular_acceleration_requires_real_observations(self):
        points = []
        for t in (.010, .026, .042, .068, .084):
            b = Blade(470, 240, .4 + .3*t+25*t*t, 100, 1, 200)
            points.append((round(t*1e9), b, gap(b)))
        self.assertIsNone(_rates(points[:3]).angular_accel)
        self.assertAlmostEqual(_rates(points).angular_accel, 50, places=6)

    def test_axis_and_fragment_join(self):
        image = picture(455, angle=0, length=65)
        cv2.line(image, (514, 160), (560, 160), (255, 0, 255), 7)
        cv2.line(image, (590, 90), (585, 150), (255, 0, 255), 7)
        blades = candidates(image)
        self.assertGreaterEqual(len(blades), 3)
        longest = max(blades, key=lambda b: b.length)
        self.assertAlmostEqual(longest.length, 138, delta=8)
        self.assertAlmostEqual(longest.y, 160, delta=2)
        self.assertGreater(longest.quality, .85)

    def test_angle_wrap_stable_order_and_timestamps(self):
        tracker = WeaponTracker()
        for i, t in enumerate((1, 19, 37, 60)):
            row = tracker.observe(t*MS, picture(510, 100+t, pi/2-.1+.003*t))
            self.assertEqual(row["track"], 1)
        self.assertAlmostEqual(row["motion"]["spin"], 3, delta=.6)
        self.assertAlmostEqual(row["motion"]["vy"], 1000, delta=30)
        with self.assertRaises(ValueError):
            tracker.observe(60*MS, picture())

    def test_nearby_axis_wins_over_distant_distractor(self):
        tr = WeaponTracker()
        tr.observe(0, picture())
        im = picture(505)
        cv2.line(im, (55, 340), (290, 200), (255, 0, 255), 9)
        row = tr.observe(17*MS, im)
        self.assertEqual(row["track"], 1)
        self.assertAlmostEqual(row["blade"]["x"], 505, delta=2)

    def test_occlusion_does_not_invent_points(self):
        tr = WeaponTracker()
        for i in range(3):
            tr.observe((17*i)*MS, picture(490, 160+10*i))
        missed = tr.observe(50*MS, picture(None))
        self.assertIsNone(missed["ttc_ms"])
        self.assertIsNone(missed["motion"])
        self.assertIsNone(missed["blade"])
        self.assertEqual(tr.observe(65*MS, picture())["track"], 1)
        self.assertEqual(tr.observe(120*MS, picture())["status"], "warming")

    def test_nearest_point_can_be_middle_and_rotation_alone_can_hit(self):
        b = Blade(470, 240, 0., 240, 1., 200)
        self.assertGreater(gap(b), 0)
        static = Motion(0, 0, 0, 0, 0, 0)
        self.assertEqual(sweep(b, static), (None, "outside"))
        t, s = sweep(b, Motion(0, 0, 10, 0, 0, 0))
        self.assertEqual(s, "sweep")
        self.assertTrue(.08 < t < .14)
        through = Blade(470, 352, 0., 240, 1., 200)
        self.assertLess(gap(through), 0)
        self.assertEqual(sweep(through, static), (None, "overlap"))
        self.assertEqual(sweep(b, Motion(0, 0, 65, 0, 0, 0)), (None, "discontinuous"))

    def test_previous_target_and_reset(self):
        g = Geometry()
        rows = [g.observe(shot(i, 20*i+1), picture(470, 160+20*i, 0.), []) for i in range(5)]
        self.assertTrue(rows[-1]["stable"])
        self.assertEqual(rows[-1]["pairing"], "no_past_sample")
        self.assertIsNone(rows[-1]["combined_threat"])
        row = g.observe(dict(shot(5, 101), segment=2), picture(), [])
        self.assertFalse(row["stable"])
        self.assertEqual(row["visual"]["status"], "warming")
        repeated = g.observe(dict(shot(6, 121), segment=2, duplicate_image=True), picture(), [])
        self.assertIsNone(repeated["visual"])
        self.assertIsNone(repeated["target_ns"])
        with self.assertRaises(ValueError):
            g.observe(shot(5, 110), picture(), [])

    def test_same_clock_confirmed_only_and_no_outcomes(self):
        samples = list(motion_samples([state(1, 11, 5), state(2, 30, 4), state(3, 34, 4)]))
        self.assertEqual(samples[-1]["coordinate_status"], "pending")
        for item in samples:
            item.update(wolf_hp=object(), enemy_posture=object(), wolf_rotation=object())
        samples.append(dict(sample_ns=36*MS))
        g = Geometry()
        row = g.observe(dict(shot(0, 35), source_ns=38*MS), picture(), samples)
        self.assertEqual(row["world"]["sample_ns"], 30*MS)
        self.assertEqual(row["world"]["age_ns"], 5*MS)
        self.assertGreater(row["world"]["closing"], 0)
        self.assertLess(row["world"]["near_distance"], row["world"]["distance"])
        self.assertNotIn("wolf_hp", json.dumps(row, allow_nan=False))
        self.assertEqual(g.observe(shot(1, 40), picture(), samples[:3])["pairing"], "stale")

    def test_online_rebuild_drops_injected_derivatives_and_future_states(self):
        raw = [dict(state(1, 12, 4), relative_velocity=[5000]*3, wolf_hp=None),
               state(2, 29, 3), state(3, 44, 1)]
        frame = shot(0, 30)
        def observe(seq):
            f, recent = next(online_pairs([frame], seq))
            return Geometry().observe(f, picture(), recent)
        self.assertEqual(observe(raw), observe(raw[:-1]))
        self.assertEqual(observe(raw)["world"]["tick"], 2)
        self.assertEqual(Geometry().observe(dict(frame, segment=2), picture(),
                         list(motion_samples(raw)))["pairing"], "different_track")


    def test_measures_only_visible_white_disk(self):
        image = picture(x=None)
        cv2.circle(image,(480,155),2,(255,255,255),-1)
        quality,x,y = marker(image)
        self.assertGreater(quality,0)
        self.assertAlmostEqual(x,.5)
        self.assertAlmostEqual(y,155/540)
        # A bright purple weapon never constitutes white evidence by itself.
        image[:,:,1] = 0
        self.assertEqual(marker(image),(0.,0.,0.))

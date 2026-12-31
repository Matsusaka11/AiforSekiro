"""Shared guard feature, temporal boundary and cooldown tests."""
import unittest

import numpy as np

from .guard_control import MS
from .guard_sequence import features, local_view, PastWindow, Pulse, StreamingWindow
from .test_recording import shot


def signal(i,linked=True):
    return dict(frame=i,source_ns=(70+i*20)*MS,continuous=linked,world=None,
                visual=dict(lock=(480,235),blade=None,motion=None))


class SequenceTest(unittest.TestCase):
    def setUp(self):
        self.image=np.zeros((540,960,3),np.uint8)
        self.image[200:218,320:495]=[223,15,255]

    def test_future_frames_do_not_fill_missing_history(self):
        w=PastWindow()
        first=w.push(100*MS,False,np.array([7]))
        w.push(121*MS,True,np.array([12]))
        x=w.push(158*MS,True,np.array([19]))
        self.assertEqual(first[-1,0],7)
        self.assertEqual(first[:-1].sum(),0)
        self.assertEqual(x[-1,0],19)
        self.assertEqual(x[-2,0],7)
        w.push(160*MS,True,None)
        self.assertEqual(w.push(172*MS,True,np.array([2]))[:-1].sum(),0)
        self.assertEqual(w.push(230*MS,True,np.array([3]))[:-1].sum(),0)
        with self.assertRaises(ValueError):
            w.push(220*MS,True,np.array([0]))

    def test_segment_and_status_fields(self):
        row=signal(2)
        altered=dict(row,wolf_hp=1,enemy_hp=45,teacher_label="061",request="press")
        a = features(row, self.image)
        b = features(altered, self.image)
        self.assertEqual(a.shape, (96,))
        np.testing.assert_array_equal(a, b)
        w=PastWindow()
        w.push(50*MS,False,np.array([1]))
        self.assertEqual(w.push(90*MS,False,np.array([2]))[:-1].sum(),0)

    def test_crop_ignores_hud_and_preserves_blade(self):
        other=self.image.copy()
        other[:75]=other[440:]=[200,10,232]
        for lock in ((480,120),(480,375),(480,235)):
            row=signal(1)
            row["visual"]["lock"]=lock
            np.testing.assert_array_equal(local_view(self.image,row),local_view(other,row))
        self.assertGreater(local_view(self.image,signal(1))[0].sum(),0)
        row["visual"]["lock"]=None
        self.assertEqual(local_view(self.image,row).sum(),0)

    def test_only_a_new_sustained_rise_can_trigger_after_cooldown(self):
        pulse = Pulse(.76)
        result = [pulse.step(i*20*MS, bool(i), score)
                  for i, score in enumerate([.8]*5 + [.1] + [.8]*3 + [None] + [.76]*4)]
        self.assertEqual([i for i,v in enumerate(result) if v], [1,11])

    def test_packed_age_and_masks_do_not_span_a_new_track(self):
        stream = StreamingWindow()
        x = np.ones(96,dtype=np.float32)
        edge = np.ones(64,dtype=np.float32)
        stream.push(shot(1,10),False,x,edge)
        a,b = stream.push(shot(2,60),True,x,None)
        self.assertEqual(b.shape,(12,70))
        self.assertEqual(b[-2,65],.25)
        self.assertTrue(b[-2,66])
        self.assertFalse(b[-1,66])
        x[0] = 0
        a,b = stream.push(dict(shot(3,90),segment=2),True,x,edge)
        self.assertFalse(a[:-1].any())
        self.assertFalse(b[:-1].any())
        self.assertFalse(b[-1,:64].any())

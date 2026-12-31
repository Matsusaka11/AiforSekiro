"""Causality, vocabulary and scoring checks for the offline recognition student."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .motion_student import (MotionStudent, CausalWindow, assess, recognize, CHANNELS)
from .action_group_features import EXTRA, student_rows
from .test_motion_discovery import movements
from .train_motion import examples, train


class MotionStudentTests(unittest.TestCase):
    def test_only_current_and_previous_visual_evidence_can_change_inputs(self):
        f, x, valid = movements()
        extra = np.zeros((len(f),EXTRA),np.float32)
        baseline, _ = examples(f, student_rows(x,extra), valid, [])
        x[110:, 10:] = 5
        x[110:, :10] *= -45
        extra[110:,4:] = .5
        for frame in f:
            frame["wolf_hp"] = 1
            frame["student_suggest"] = True
        changed, y = examples(f, student_rows(x,extra), valid, [{"run_id":"demo","segment":1,"start":30,"end":56,"label":2}])
        np.testing.assert_array_equal(baseline[:110], changed[:110])
        self.assertEqual(int((y==2).sum()),26)
        self.assertFalse(np.array_equal(baseline[111:], changed[111:]))
        self.assertFalse(np.array_equal(baseline[110,17:33],changed[110,17:33]))
        self.assertFalse(np.array_equal(baseline[110,33:83],changed[110,33:83]))

    def test_missing_frame_and_segment_reset_every_lag(self):
        window = CausalWindow()
        f,x,_ = movements()
        x = student_rows(x,np.zeros((len(f),EXTRA),np.float32))
        window.step(f[0], x[0], True)
        window.step(f[1], x[1], False)
        current,linked = window.step(f[2], x[2], True)
        self.assertFalse(linked)
        self.assertTrue(np.all(current[CHANNELS:] == 0))
        current,linked = window.step(dict(f[3],segment=2), x[3], True)
        self.assertFalse(linked)
        self.assertTrue(np.all(current[CHANNELS:] == 0))
        with self.assertRaises(ValueError):
            window.step(f[3],x[3], True)

    def test_training_export_and_catalog_check(self):
        path = Path(self.enterContext(TemporaryDirectory()))/"m.npz"
        from .motion_policy import open_model
        frames,x,valid=movements()
        x = student_rows(x,np.zeros((len(frames),EXTRA),np.float32))
        data,y = examples(frames,x,valid,[dict(start=25,end=62,segment=1,run_id="demo",label=1)])
        train(data,y,["demo"],"actions/groups/test",path)
        digest = sha256(path.read_bytes()).hexdigest()
        labels = {"001":"A001"}
        with self.assertRaisesRegex(ValueError,"训练"):
            open_model(path,digest,"demo",labels=labels)
        for bad in (None,{},{"001":"001"},{"002":"A002"}):
            with self.subTest(labels=bad), self.assertRaises(ValueError):
                open_model(path,digest,"later",labels=bad)
        model = open_model(path,digest,"later",labels=labels).model
        baseline,_=recognize(model,frames,x,valid)
        x[101:]=0
        prefix,_=recognize(MotionStudent(path),frames,x,valid)
        self.assertEqual(prefix[:101],baseline[:101])

    def test_first_wrong_and_later_correct_are_not_interchangeable(self):
        class Fixed:
            classes=[0,1,2]
        guesses=[dict(frame=i,source_ns=i*20_000_000,stable=id_,segment=1)
                 for i,id_ in enumerate(["001","001","002","002",None,"001",None])]
        spans=[dict(start=1,end=3,frozen_id="002", evidence={"changes":[{"start_ns":50_000_000}]}),
               dict(start=3,end=5,frozen_id="003", evidence={"changes":[]}),
               dict(start=5,end=6,frozen_id=None, evidence={"changes":[]})]
        trials=[dict(frame=4,status="simulated",observations=[{}]),dict(frame=3,status="simulated",observations=[]),
                dict(frame=6,status="blocked",observations=[])]
        result=assess(Fixed(),guesses,{},spans,trials)
        self.assertEqual(result["presses"],2)
        self.assertEqual(result["presses_without_stable_id"],1)
        self.assertEqual(result["without_id_then_state_change"],1)
        self.assertEqual(result["classifiable"],1)
        self.assertEqual(result["first_correct"],0)
        self.assertEqual(result["first_wrong"],1)
        self.assertEqual(result["carried_wrong"],1)
        self.assertEqual(result["any_correct"],1)
        self.assertEqual(result["not_trained"],1)
        self.assertEqual(result["named_without_teacher_id"],1)
        self.assertEqual(result["before_change"],1)
        self.assertEqual(result["segments"][0]["first_change_minus_correct_ms"],10.)
        self.assertEqual(result["verified_contact_frames"],0)


if __name__ == "__main__":
    unittest.main()

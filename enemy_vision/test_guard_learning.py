"""Retrospective coverage and held-action scoring on synthetic clocks."""
import unittest

import numpy as np

from .guard_metrics import evaluate, scoring_windows
from .combat_coverage import opportunities
from .guard_control import MS
from .test_recording import shot
from .recording import identity


def fight():
    frames = [dict(shot(i,t),image=f"{i:08d}.jpg") for i,t in enumerate(range(40,341,20))]
    track = identity(frames[0])
    events = [dict(track=track,event=i,kind=k,start_ns=t*MS,end_ns=(t+4)*MS)
              for i,(t,k) in enumerate(((220,"hp_drop"),(270,"posture_only")),1)]
    return frames,events


def decision(i,f,*,when,pressed=True,armed=True):
    return dict(frame=f["frame"],kind="decision",seq=i,source_ns=f["source_ns"],
                decision_ns=when*MS,student_suggest=pressed,student_score=.8 if pressed else .1,
                result=("sent" if armed else "blocked") if pressed else "wait",
                request="press" if pressed else "wait",armed=armed,send_end_ns=(when+7)*MS)


class CoverageTest(unittest.TestCase):
    def test_waiting_windows_do_not_count_a_press_twice(self):
        f,e=fight()
        rows,summary=opportunities(f,[decision(1,f[6],when=170)],e,replay=False,toggle=True)
        self.assertEqual(summary["with_suggestion"],1)
        self.assertEqual(rows[0]["presses"],[1])
        self.assertEqual(rows[1]["observation"],"unobserved")

    def test_late_send_has_a_decision_but_no_timely_press(self):
        f,e=fight()
        a=decision(1,f[8],when=216)
        rows,summary=opportunities(f,[a],e[:1],replay=False,toggle=True)
        self.assertEqual((summary["with_suggestion"],summary["with_press"]),(1,0))
        self.assertEqual(rows[0]["suggestions"][0]["lead_ms"],[4.,8.])

    def test_replay_and_live_clocks_differ(self):
        f,e=fight()
        a=decision(1,f[8],when=222)
        self.assertEqual(opportunities(f,[a],e[:1],replay=False,toggle=True)[1]["with_suggestion"],0)
        replay=opportunities(f,[a],e[:1],replay=True,toggle=True)[0][0]
        self.assertEqual(replay["observation"],"unmeasured")
        self.assertEqual(replay["presses"],[1])

    def test_segment_isolation_and_manual_pause(self):
        f,e=fight()
        actions=[decision(1,f[1],when=75),decision(2,f[6],when=175,armed=False)]
        f[1]["segment"]=3
        actions[1]["authorization_reason"]="stale_frame"
        rows,summary=opportunities(f,actions,e,replay=False,toggle=True)
        self.assertEqual(rows[0]["observation"],"paused")
        self.assertEqual(rows[0]["presses"],[])
        self.assertEqual(summary["blocked_by_transition"],{"stale_frame":1})
        self.assertEqual(summary["by_observation"][0]["with_blocked_suggestion"],1)

    def test_preserve_entire_reference_in_assumed_hold(self):
        f,e=fight()
        data=dict(rows=f,times=np.array([q["source_ns"] for q in f]),events=e,
                  valid=np.ones(len(f),bool),name="demo",observed_seconds=.3)
        # Capture itself finished too late on the first row.
        f[0]["capture_end_ns"]=65*MS
        dispatch=data["times"]+20*MS
        data["eligible"]=scoring_windows(data,dispatch)
        self.assertNotIn(0,data["eligible"][0])
        self.assertNotIn(8,data["eligible"][0])
        self.assertNotIn(8,data["eligible"][1])
        self.assertIn(10,data["eligible"][1])
        bits=np.zeros(len(f),bool)
        bits[5]=True
        self.assertEqual(evaluate(data,bits)["matched"],1)

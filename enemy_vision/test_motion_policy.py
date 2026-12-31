"""Causal choice recognition, bounded exploration and verified loop evidence."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import motion_policy as mp
from .exploration import Explorer
from .exploration_learning import RoundTeacher, empty_totals
from .exploration_policy import OPENING
from .exploration_progress import uninterrupted
from .guard_control import MS
from .motion_student import MotionStudent, INPUT_SIZE
from .practice import REFILL
from .test_exploration import scene
from .test_recording import shot, state


def forest():
    # Two trees, one looks at distance, the other always returns class 42.
    m = MotionStudent.__new__(MotionStudent)
    m.classes = np.array([0, 42, 73])
    m.roots = np.array([0, 3])
    m.features = np.array([5, -1, -1, -1])
    m.thresholds = np.array([1., 0., 0., 0.])
    m.left, m.right = np.array([1,0,1,0]),np.array([2,0,0,0])
    m.leaves = np.array([[.02,.95,.03],[.02,.03,.95]],dtype=np.float32)
    return m


class CueTests(TestCase):
    def setUp(self):
        self.cue = mp.MotionCue(forest())

    def feed(self, index, *, authorized=1, segment=1, blocked=False, lock=True, delay=0, duplicate=False):
        now = 100+index*20
        f = dict(shot(index,now),segment=segment,duplicate_image=duplicate)
        s = (now+delay)*MS
        guard = dict(authorization=authorized,result="blocked" if blocked else "wait",position_sample_ns=s)
        row = dict(source_ns=now*MS,frame=index,visual=dict(lock=(480,240) if lock else None,blade=None),
                   world=dict(distance=1.,height=0.,velocity=None,sample_ns=s))
        self.cue.push(f,guard,row,image=np.zeros((180,320,3),np.uint8),recent=[])

    def test_batch_agrees_with_original_student(self):
        model = forest()
        a = np.random.default_rng(1).normal(size=(7,INPUT_SIZE)).astype("float32")
        a[0,5] = 2.
        np.testing.assert_allclose(mp._classify(model,a),np.stack([model.predict(x) for x in a]))

    def test_no_same_frame_confirmation_and_no_future_coordinate(self):
        self.feed(0)
        self.assertIsNone(self.cue.recognize())
        self.feed(1)
        match = self.cue.recognize()
        self.assertEqual((match["label"],match["first_frame"],match["frame"]),("042",0,1))
        self.feed(2,delay=1)
        self.assertIsNone(self.cue.recognize())

    def test_discontinuity_invalidates_old_label(self):
        for change in (dict(authorized=2),dict(segment=4),dict(duplicate=True),dict(blocked=True),dict(lock=False)):
            self.cue.reset()
            self.feed(0)
            self.feed(1)
            self.feed(2,**change)
            self.assertIsNone(self.cue.recognize(),change)

    def test_recent_stable_pair_expires_and_does_not_survive_disagreement(self):
        for i in range(6):
            self.feed(i)
        votes = np.array([[0.,1.,0.]]*2+[[1.,0.,0.]]*4)
        with patch.object(mp,"_classify",return_value=votes):
            self.assertEqual(self.cue.recognize()["frame"],1)
            votes[-1] = [0.,0.,1.]
            self.assertIsNone(self.cue.recognize())
        self.feed(6)
        self.assertEqual(self.cue.recent[0][0],1)
        with patch.object(mp,"_classify",return_value=np.array([[0.,1.,0.]]+[[1.,0.,0.]]*5)):
            self.assertIsNone(self.cue.recognize())


class StrategyTests(TestCase):
    def test_comparisons_preserve_aggression_and_end_after_samples(self):
        for group in mp.CONTEXTS:
            stats = mp.blank(group)
            odds = OPENING[group]
            self.assertEqual(mp.distribution(odds,group,stats,named=False),(odds,"opening"))
            top = max(odds,key=odds.get)
            stats[top] = [10,2.]
            p,mode = mp.distribution(odds,group,stats,named=False)
            self.assertEqual(mode,"compare")
            self.assertGreater(p[top],.5)
            self.assertGreater(p["wait"],odds["wait"])
            self.assertAlmostEqual(sum(p.values()),1.)
            for a in stats:
                if a != top:
                    stats[a] = [3,0.]
            self.assertEqual(mp.distribution(odds,group,stats,named=False),(odds,"pooled"))

    def test_separate_feedback_and_no_circular_dependence_on_current_outcome(self):
        t = RoundTeacher(motions={})
        t.begin(1)
        initial = deepcopy(t.motion_rules)
        q = dict(context="pressure",strategy=dict(cue=dict(label="021")),action="attack",reward=-.6)
        mp.record(t.motions,q)
        mp.record(t.motions,q,adjustment=-.2)
        self.assertEqual(t.motions["pressure"]["021"]["attack"],[1,-.8])
        t.begin(1)
        self.assertEqual(t.motion_rules,initial)
        t.begin(2)
        probe = lambda group, label:mp.decide(t.motion_rules,group,False,dict(label=label),"test")[0]
        self.assertLess(probe("pressure","021")["attack"],probe("pressure","022")["attack"])
        self.assertEqual(probe("after_deflect","021"),initial["after_deflect",False][None][0])
        self.assertEqual(t.totals,empty_totals())

    def test_contrary_returns_can_reverse_policy_without_removing_exploration(self):
        bad = {"attack":[9,-7.],"wait":[4,1.]}
        good = {"attack":[9,7.],"wait":[4,-1.]}
        p,_ = mp.distribution(OPENING["pressure"],"pressure",bad,named=True)
        q,_ = mp.distribution(OPENING["pressure"],"pressure",good,named=True)
        self.assertLess(p["attack"],.5)
        self.assertGreater(q["attack"],.5)
        self.assertGreater(min(*q.values(),*p.values()),.01)
        with self.assertRaises(ValueError):
            mp.distribution(OPENING["pressure"],"pressure",dict(bad,attack=[1,-2.]),named=True)

    def test_guard_has_priority_even_during_comparisons(self):
        e = Explorer(0,weights=OPENING)
        e.motion_rules = mp.publish(OPENING,empty_totals(),{})
        e._ordinary_cooldown(100*MS,"wait")
        self.assertGreaterEqual(e.next_try,700*MS)
        p = e.step(**scene(180),guard=True)
        self.assertEqual(p["state"],"defend")
        self.assertIsNone(p["action"])
        self.assertNotIn("strategy",p)


class ContinuityTests(TestCase):
    def setUp(self):
        self.frames = [dict(shot(i,100+i*20),segment=1 if i<3 else 2) for i in range(5)]
        self.plans = [dict(frame=i,kind="plan",authorization=1,source_ns=f["source_ns"],segment=f["segment"],
                           action="attack" if i==0 else None,result="sent" if i==0 else "idle")
                      for i,f in enumerate(self.frames)]
        self.guards = [dict(frame=i,kind="decision",armed=True,timeline="live",binding="right-mouse",
                            authorization=1,result="sent" if i==4 else "wait",request="press" if i==4 else "wait")
                       for i in range(5)]
        self.states = [dict(state(1,142,1.),segment=1,coordinate_status="valid",wolf_hp=1),
                       dict(state(2,146,1.),segment=2,coordinate_status="valid")]

    def span(self):
        return uninterrupted(self.frames,self.states,self.guards,self.plans)["longest"]

    def test_only_physical_receipts_across_confirmed_refill_count(self):
        for row in (self.plans[2],self.guards[2]):
            row.update(result="blocked",reason=REFILL)
        self.assertEqual(self.span()["seconds"],.08)
        self.assertEqual(self.span()["refills"],1)
        self.states[0]["wolf_hp"] = 2
        self.assertIsNone(self.span())

    def test_pauses_and_gaps_are_separate(self):
        self.guards[2]["armed"] = False
        self.assertIsNone(self.span())
        self.guards[2]["armed"] = True
        self.frames[4]["source_ns"] += 40*MS
        self.assertIsNone(self.span())

    def test_tick_change_must_agree_with_last_confirmed_state(self):
        self.states.insert(1,dict(self.states[0],sample_ns=144*MS,coordinate_status="pending"))
        self.assertEqual(self.span()["refills"],1)
        self.states[0]["wolf_hp"] = 20
        self.assertIsNone(self.span())

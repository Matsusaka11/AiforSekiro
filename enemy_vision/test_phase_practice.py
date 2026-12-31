"""Prior-fight phase forecasts and conditional policy tests."""
from unittest import TestCase

import numpy as np

from . import group_credit, motion_policy as mp
from .exploration_learning import empty_totals
from .exploration_policy import OPENING
from .guard_control import MS
from .motion_student import INPUT_SIZE, CHANNELS, training_mask
from .test_motion_policy import forest
from .test_motion_discovery import movements
from .train_motion import examples, feature_views


class PhaseTests(TestCase):
    def test_distinct_episodes_and_observed_successors_only(self):
        def pair(ep, stage, time, block=1):
            return dict(run_id="earlier",episode=ep,segment=1,target_id=5,block=block,
                        swing=dict(passage_ns=time*MS)),stage
        labels = {"001":"A007","002":"A007","003":"A003"}
        history = []
        for ep in (1,2,3):
            history.extend([pair(ep,1,100),pair(ep,2,710+ep*10)])
        self.assertFalse(group_credit.transitions(history[:4],labels))
        history += [pair(4,1,100),pair(4,None,400),pair(4,2,730),
                    pair(5,1,100),pair(5,2,730,2)]
        transitions = group_credit.transitions(history,labels)
        self.assertEqual(transitions,{"001":[dict(phase=2,label="A007",count=3,observed=4,
                                                   passage_interval_ms=630)]})

    def test_group_and_exact_phase_vote_on_the_same_evidence(self):
        left,right = forest(),forest()
        cue = mp.MotionCue(left,{"042":"A002","073":"A003"},phases=right,
                           stage_labels={"042":"A002","073":"A003"},
                           transitions={"042":[{"phase":73}]})
        for k in range(2):
            cue.recent.append((k,(k+1)*20*MS,np.zeros(INPUT_SIZE,np.float32),True))
        self.assertEqual(cue.recognize()["phase"],42)
        self.assertEqual(cue.recognize()["phase_frame"],1)
        self.assertEqual(cue.recognize()["phase_source_ns"],40*MS)
        self.assertEqual(cue.recognize()["transitions"],[{"phase":73}])
        # A second confident group must not be silently mapped to the first.
        right.leaves[:,[1,2]] = right.leaves[:,[2,1]]
        self.assertIsNone(cue.recognize())
        right.leaves[:]=[.8,.1,.1]
        self.assertNotIn("phase",cue.recognize())
        left.leaves[:]=[.8,.1,.1]
        right.leaves[:]=[.1,.83,.07]
        self.assertTrue(cue.recognize()["via_phase"])
        cue.reset()
        self.assertIsNone(cue.recognize())

    def test_credible_phase_refinement_never_counts_a_trial_twice(self):
        group, stage = {},{}
        def add(p,action,r):
            row = dict(context="near",action=action,reward=r,
                       strategy={"cue":{"label":"A007","phase":p}})
            mp.record(group,row)
            mp.record_stage(stage,row)
            return row
        add(1,"attack",-.7)
        add(2,"attack",.8)
        def read(p):
            return mp.decide(mp.publish(OPENING,empty_totals(),group,stage),"near",False,
                             {"label":"A007","phase":p},"hash")
        self.assertNotIn("phase_weight",read(1)[1])
        trial = add(1,"circle",.6)
        mp.record(group,trial,adjustment=.1)
        mp.record_stage(stage,trial,adjustment=.1)
        chosen, proof = read(1)
        self.assertGreater(chosen["circle"],read(2)[0]["circle"])
        self.assertLessEqual(proof["phase_weight"],.4)
        self.assertAlmostEqual(sum(chosen.values()),1.)
        self.assertEqual(sum(a[0] for a in group["near"]["A007"].values()),3)
        self.assertEqual(stage["near"]["A007"]["1"]["circle"],[1,.7])
        self.assertNotIn("phase_weight",read(2)[1])
        self.assertEqual(read(2)[0],read(None)[0])

    def test_only_past_stage_ids_matching_the_group_are_transferable(self):
        row = dict(label="A005",phase=2,context="near",action="attack",reward=.5)
        self.assertFalse(group_credit.stage_book([row],{"001":"A005"}))
        with self.assertRaises(ValueError):
            group_credit.stage_book([row],{"002":"A004"})

    def test_every_channel_is_sampled_on_its_whole_timeline(self):
        columns = list(feature_views())
        self.assertEqual(len(columns),8)
        count = np.bincount(np.concatenate(columns),minlength=INPUT_SIZE).reshape(-1,CHANNELS)
        self.assertTrue(np.all(count[:,:17]==8))
        self.assertTrue(np.all(count[:,17:-3]==1))
        self.assertTrue(np.all(count[:,-3:]==8))
        for ix in columns:
            count = np.bincount(ix%CHANNELS)
            self.assertEqual(set(count),{0,INPUT_SIZE//CHANNELS})

    def test_training_stream_mirrors_authorization_cuts_without_learning_draws(self):
        frames,_,valid = movements()
        x = np.ones((len(frames),CHANNELS),np.float32)
        extra = np.zeros((len(frames),4),np.float32)
        guards = [dict(frame=f["frame"],source_ns=f["source_ns"],kind="decision",result="wait",
                       authorization=1 if i<130 else 2) for i,f in enumerate(frames)]
        guards[113]["result"]="blocked"
        extra[101,3]=np.nan
        guards.insert(2,dict(kind="safety"))
        allowed,boundaries = training_mask(frames,valid,extra,guards)
        data,_ = examples(frames,x,allowed,[],resets=boundaries)
        self.assertEqual(len(data),len(x)-2)
        for k in (102,114,130):
            self.assertFalse(data[allowed[:k].sum(),CHANNELS:].any())
        altered = [dict(q,choice="attack",reward=12.,student_score=.9) for q in guards]
        np.testing.assert_array_equal(training_mask(frames,valid,extra,altered)[0],allowed)
        altered[-1]["source_ns"]+=1
        with self.assertRaises(ValueError):
            training_mask(frames,valid,extra,altered)

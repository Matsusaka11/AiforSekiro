"""Only synthetic inputs, or local frozen weights. Never read or send real controls."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import guard_finetune as tune, guard_forecast as forecast, guard_targets
from . import reflection_guard as shared, specialist_guard as guard
from . import specialist_review as review, specialist_samples as samples, specialist_training as training
from .guard_metrics import scoring_windows
from .guard_sequence import COOLDOWN_NS, MS, temporal_probability
from .recording import references
from .test_recording import shot, state
from .test_specialist_guard import sample_run, package


def records(last=880, *, drop=248, posture=None):
    items = []
    for i,t in enumerate(range(4,last+1,4)):
        s = state(i,t,2.)
        if drop and t>=drop:
            s["wolf_hp"] -= 20
        if posture and t>=posture:
            s["wolf_posture"] -= 20
        items.append(s)
    return items


def labels(states, times=(100,)):
    t = np.asarray(times,np.int64)*MS
    data = dict(times=t,dispatch=t+4*MS,events=list(references(states)),
                rows=[shot(i,stamp) for i,stamp in enumerate(times)],valid=np.ones(len(times),bool))
    return guard_targets.targets(data,states)


class TargetsTests(unittest.TestCase):
    def test_only_first_event_and_only_bins_with_evidence(self):
        y,mask = labels(records(posture=416),(100,260,450,840))
        np.testing.assert_array_equal(y,[[0,1,-1,-1,-1,-1],[0,2,-1,-1,-1,-1],
                                         [0,0,0,0,-1,-1],[-1]*6])
        np.testing.assert_array_equal(mask,[True,True,True,False])
        np.testing.assert_array_equal(labels(records(drop=None))[0],[[0]*6])
        # A drop wholly after the proposed hold is clear for the auxiliary label.
        y,mask = labels(records(drop=404))
        # The previous reading starts 100 ns *before* the bin boundary at 400 ms.
        np.testing.assert_array_equal(y,[[0,0,-1,-1,-1,-1]])
        self.assertTrue(mask[0])

    def test_unknown_event_clock_is_not_a_negative_label(self):
        for anchor in (244,246,248):
            y,mask = labels(records(),(anchor,))
            np.testing.assert_array_equal(y,[[-1]*6])
            self.assertFalse(mask[0])
        # 196..200 ms straddles the boundary for an observation at 100 ms.
        y,mask = labels(records(drop=200))
        np.testing.assert_array_equal(y,[[-1]*6])
        self.assertTrue(mask[0])  # the 180 ms hold still covers the entire interval

    def test_track_changes_missing_samples_and_refills_censor_the_future(self):
        for field,val in (("segment",2),("episode",2),("wolf_max_hp",120),("wolf_hp",120),
                          ("enemy_hp",120),("wolf_posture",None)):
            states = records()
            for s in states:
                if s["sample_ns"]>=240*MS:
                    s[field] = val
            with self.subTest(field=field):
                y,mask = labels(states)
                np.testing.assert_array_equal(y,[[0,-1,-1,-1,-1,-1]])
                self.assertFalse(mask[0])
        for gap in (12,40):
            # 12 ms: too wide for references(). 40 ms: breaks observation continuity too.
            states = [s for s in records() if not (248-gap)*MS<s["sample_ns"]<248*MS]
            self.assertFalse(list(references(states)))
            y,mask = labels(states)
            np.testing.assert_array_equal(y,[[0,-1,-1,-1,-1,-1]])
            self.assertFalse(mask[0])

    def test_invalid_clocks_fail_closed(self):
        states = records()
        states[5]["sample_end_ns"] -= 1
        for bad in ([],states,records()[::-1]):
            with self.assertRaises(ValueError):
                labels(bad)
        with self.assertRaises(ValueError):
            labels(records(),(200,190))


class ForecastTests(unittest.TestCase):
    def test_first_event_mass_and_hold_overlap(self):
        z = np.zeros((3,6,3))
        p = forecast.distribution(z,1.)
        np.testing.assert_allclose(p.sum(1),1.,atol=1e-6)
        np.testing.assert_allclose(p[:,0],1/3)
        np.testing.assert_allclose(p[:,7],1/9)
        np.testing.assert_allclose(p[:,-1],1/729)
        p[:] = 0
        p[0,0],p[1,7],p[2,2] = 1,1,1
        np.testing.assert_allclose(forecast.risk(p,0),[1,.8,0])
        np.testing.assert_allclose(forecast.risk(p,[40*MS,40*MS,40*MS]),[.6,1,.2])
        np.testing.assert_array_equal(forecast.risk(p,forecast.HORIZON),np.zeros(3))
        p[:] = 0
        p[:,-1] = 1
        np.testing.assert_array_equal(forecast.risk(p,0),np.zeros(3))

    def test_first_frame_warning_and_cooldown(self):
        signal = forecast.Alert(.65)
        self.assertTrue(signal.step(0,False,.65))
        self.assertFalse(signal.step(MS,True,.8))
        self.assertFalse(signal.step(5*MS,True,None))
        self.assertFalse(signal.step(15*MS,False,.9))
        self.assertTrue(signal.step(COOLDOWN_NS,True,.9))
        for t in range(210,480,10):
            self.assertFalse(signal.step(t*MS,True,.99))
        self.assertFalse(signal.step(480*MS,True,.62))
        self.assertTrue(signal.step(490*MS,True,.75))

    def test_expired_prediction_is_suppressed_before_suggesting(self):
        data,actions,x = sample_run(n=1)
        examples = samples.from_verified("fresh",data,actions,x)
        net = guard.Network.load(package(),"emma","front",None)
        shadow = guard.Shadow(net,"fresh",clock=iter([105*MS,151*MS,152*MS]).__next__)
        shadow.observe(data["rows"][0],actions[0],next(examples.windows())[1])
        self.assertFalse(shadow.error)
        self.assertFalse(shadow.trace[0][6])
        self.assertFalse(review.suggestions(examples,np.ones(1),.7,ready=np.array([151*MS]))[0])

    def test_an_early_pulse_and_a_low_score_are_different_misses(self):
        data,actions,x = sample_run(n=16)
        data["events"][0].update(start_ns=308*MS,end_ns=312*MS)
        data["eligible"] = scoring_windows(data,data["dispatch"])
        examples = samples.from_verified("fresh",data,actions,x)
        scores = np.full(len(x),.8)
        def counts():
            flags = review.suggestions(examples,scores,.7)
            result = review.measure(examples,flags,scores=scores,cutoff=.7)
            self.assertEqual(sum(result["missed_hp"].values())+result["hp"],1)
            return result["missed_hp"]
        self.assertEqual(counts()["early"],1)
        scores[:] = .01
        self.assertEqual(counts()["below_cutoff"],1)
        scores[2:] = .85
        self.assertEqual(sum(counts().values()),0)
        examples.active[:] = False
        self.assertEqual(counts()["no_active_window"],1)

    def test_a_warning_for_the_previous_hit_is_not_a_premature_warning(self):
        data,actions,x = sample_run(n=20)
        template = data["events"][0]
        data["events"] = [dict(template,start_ns=t*MS,end_ns=(t+4)*MS) for t in (225,321)]
        data["eligible"] = scoring_windows(data,data["dispatch"])
        examples = samples.from_verified("fresh",data,actions,x)
        scores = np.full(len(x),.8)
        flags = review.suggestions(examples,scores,.7)
        result = review.measure(examples,flags,scores=scores,cutoff=.7)
        self.assertEqual(result["hp"],1)
        self.assertEqual(result["missed_hp"]["previous_matched"],1)
        self.assertEqual(result["missed_hp"]["early"],0)

    def test_probabilities_replay_exactly_single_or_batched(self):
        z = np.random.default_rng(71).normal(size=(1000,6,3)).astype(np.float32)
        ages = np.arange(1000)*50000
        p = forecast.distribution(z,1.25)
        np.testing.assert_array_equal(p,np.stack([forecast.distribution(q,1.25) for q in z]))
        np.testing.assert_array_equal(forecast.risk(p,ages),[forecast.risk(q,t) for q,t in zip(p,ages)])
        labels = np.array([[1,-1,-1,-1,-1,-1]])
        expected = review.log_loss(z[:1],labels,1.25)
        z[0,1:] *= 100
        self.assertEqual(expected,review.log_loss(z[:1],labels,1.25))


class ScheduleTests(unittest.TestCase):
    def test_rank_is_tie_aware_and_not_dominated_by_safe_frames(self):
        y = np.zeros(100,bool)
        y[:5] = True
        self.assertAlmostEqual(review.average_precision(y,np.zeros(100)),.05)
        self.assertEqual(review.average_precision(y,y.astype(float)),1.)
        self.assertAlmostEqual(review.average_precision(y,~y+0.),.05)
        self.assertIsNone(review.average_precision(np.zeros(100,bool),np.zeros(100)))
        self.assertIsNone(review.average_precision(np.ones(100,bool),np.ones(100)))

    def test_worse_than_constant_is_capped_and_bad_rounds_cannot_spike(self):
        policy = tune.Schedule()
        self.assertEqual(policy.step(.01,.06),tune.LR_MAX)
        improving = [policy.step(value,.06) for value in (.15,.5,.8,.95,1.)]
        self.assertTrue(np.all(np.diff(improving)<0))
        self.assertGreater(improving[-1],tune.LR_MIN)
        self.assertEqual(policy.step(.01,.06),improving[-1])
        self.assertEqual(tune.Schedule().step(1.,.06),tune.LR_MIN)
        self.assertEqual(tune.Schedule().step(None,None),tune.FALLBACK)

    def test_chronological_validation_gap_and_short_run_fallback(self):
        data,actions,x = sample_run(n=1200)
        event = data["events"][0]
        data["events"] = [dict(event,start_ns=t*MS,end_ns=(t+4)*MS) for t in range(401,24000,500)]
        data["eligible"] = scoring_windows(data,data["dispatch"])
        data["guard_mask"] = np.ones(len(x),bool)
        data["forecast_targets"] = np.zeros((len(x),6),np.int8)
        data["forecast_targets"][data["eligible"][0],0] = 1
        run = samples.from_verified("x",data,actions,x)
        learn,reviewed = tune.partition(run,np.arange(len(x)))
        self.assertGreater(data["times"][reviewed].min()-data["times"][learn].max(),tune.PURGE_NS)
        with patch.object(tune,"MAX_ROWS",1000):
            batch = tune.training_rows([run],1)
        self.assertLessEqual(len(batch.x),1000)
        self.assertGreater(len(batch.monitor),0)
        self.assertFalse(set(batch.train) & set(batch.monitor))
        self.assertGreater(batch.x[batch.monitor,-1,24].min(),batch.x[batch.train,-1,24].max())
        learn,reviewed = tune.partition(run,np.arange(60))
        self.assertTrue(learn.all())
        self.assertFalse(reviewed.any())

    def test_invalid_lr_comparison_cannot_replace_a_model(self):
        with patch.object(training,"_idle"),self.assertRaises(ValueError):
            training.prepare("emma","front",None,publish=True,compare_lr=True)

    def test_calibration_is_shared_and_test_is_opened_only_after_all_models_are_fixed(self):
        model = guard.Network.load(package(),"emma","front",None)
        events = []
        def fetch(source,*args):
            events.append(source[0])
            return SimpleNamespace(uid=source[0])
        def rows(runs,count):
            self.assertEqual([r.uid for r in runs],["train"])
            return SimpleNamespace(monitor=np.arange(12))
        def fit(parent,rows,*,seed,fixed=None):
            self.assertIs(parent,model.layers)
            self.assertEqual(seed,17)
            events.append(fixed)
            return parent,dict(rates=[.0008,.0002],selected_epoch=1)
        def calibration(data,net):
            self.assertEqual(data.uid,"calibration")
            events.append("measure")
            return dict(calibration=data.uid,cutoff=.75)
        ledger = [(key,Path(key)) for key in ("train","calibration","test")]
        self.enterContext(patch.object(training,"_idle"))
        self.enterContext(patch.object(training,"location",return_value=Path("unused")))
        self.enterContext(patch.object(samples,"records",return_value=ledger))
        self.enterContext(patch.object(samples,"load",side_effect=fetch))
        self.enterContext(patch.object(tune,"initial_layers",return_value=model.layers))
        self.enterContext(patch.object(tune,"training_rows",side_effect=rows))
        self.enterContext(patch.object(tune,"fit",side_effect=fit))
        self.enterContext(patch.object(training,"calibration_values",side_effect=calibration))
        compare = self.enterContext(patch.object(training,"_test"))
        result = training.prepare("emma","front",None,test_last=True,compare_lr=True)
        self.assertEqual(events,["train",None,.0008,.0005,"calibration",*(["measure"]*4),"test"])
        self.assertEqual(compare.call_count,4)
        self.assertEqual(result.info["train"],["train"])
        self.assertEqual(result.info["calibration"],"calibration")


@unittest.skipUnless(shared.EXPORT.exists() and (tune.PARENT/"student.npz").exists(),"requires frozen parent")
class ParentTests(unittest.TestCase):
    def test_every_shared_layer_is_copied_exactly(self):
        parent = shared.SharedStudent("emma")
        with patch.object(shared,"SharedStudent",return_value=parent):
            layers = tune.initial_layers("emma")
        for (w,b),(v,c) in zip(parent.layers,layers[:-1],strict=True):
            np.testing.assert_array_equal(w[0],v)
            np.testing.assert_array_equal(b[0,0],c)
            self.assertFalse(np.shares_memory(w,v) or np.shares_memory(b,c))
        rng = np.random.default_rng(72)
        for _ in range(12):
            x = rng.normal(size=(12,166)).astype(np.float32)
            x[:rng.integers(0,11)] = 0
            p,z = guard.forward(layers,x[None])
            self.assertEqual(float(p[0]),temporal_probability(parent.layers,x))
            self.assertEqual(z.shape,(1,6,3))
        layers[0][0][0,0] += 1
        self.assertNotEqual(layers[0][0][0,0],parent.layers[0][0][0,0,0])
        self.assertEqual(sha256(shared.EXPORT.read_bytes()).hexdigest(),shared.WEIGHT_SHA256)

    def test_mismatched_joint_archive_cannot_start_a_new_fit(self):
        with TemporaryDirectory() as tmp,patch.object(tune,"PARENT",Path(tmp)):
            for name in ("student.npz","calibration.json"):
                (Path(tmp)/name).write_bytes(b"mismatch")
            with self.assertRaisesRegex(ValueError,"来源"):
                tune.initial_layers("emma")

    @unittest.skipUnless(find_spec("torch"),"requires torch")
    def test_fit_is_private_reproducible_and_fixed_control_gets_same_first_step(self):
        import torch
        layers = tune.initial_layers("emma")
        before = [(w.copy(),b.copy()) for w,b in layers]
        rng = np.random.default_rng(72)
        x = rng.normal(size=(32,12,166)).astype(np.float32)
        y = np.arange(32)%3==1
        future = np.full((32,6),-1,np.int64)
        future[:,0] = y
        rows = tune.Rows(x,y.astype(np.float32),np.ones(32,bool),future,np.full(32,8*MS),
                         np.arange(24),np.arange(24,32))
        old_seed,threads = torch.random.get_rng_state(),torch.get_num_threads()
        adaptive,stats = tune.fit(layers,rows,epochs=1)
        fixed,control = tune.fit(layers,rows,epochs=1,fixed=stats["rates"][0])
        self.assertEqual(stats["monitor_ap"],control["monitor_ap"])
        self.assertEqual(len(stats["monitor_ap"]),2)
        self.assertEqual(stats["lr_policy"],"adaptive")
        self.assertEqual(control["lr_policy"],"fixed")
        for a,b,src,untouched in zip(adaptive,fixed,layers,before,strict=True):
            for v,w,p,q in zip(a,b,src,untouched,strict=True):
                np.testing.assert_array_equal(v,w)
                np.testing.assert_array_equal(p,q)
        self.assertTrue(torch.equal(old_seed,torch.random.get_rng_state()))
        self.assertEqual(torch.get_num_threads(),threads)

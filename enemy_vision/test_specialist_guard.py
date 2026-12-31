"""Enemy guard contracts. No game process or native input is used."""
import copy
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .control_fixtures import OfflineControlCase
from . import encounters, reflection_guard as shared, specialist_guard as guard
from . import guard_forecast as forecast, guard_finetune as tune
from . import specialist_review as review, specialist_samples as samples, specialist_training as training
from .guard_metrics import scoring_windows
from .recording import identity, MS
from .test_recording import shot


def package(*, calibrated=True, boss="emma", marker="front", speed=None, **changes):
    layers = [(np.zeros((m,n),np.float32),np.zeros(n,np.float32)) for m,n in guard.SHAPES]
    layers[-2][1][0] = -6.  # a low auxiliary scalar must not suppress a timing warning
    layers[-1][1][1] = 6.
    info = dict(scope=guard.scope(boss,marker,speed), train=["earlier"],
                temperature=forecast.TEMPERATURE,
                calibration="validation" if calibrated else None, cutoff=.7 if calibrated else None)
    info.update(changes)
    return guard.encode(info,layers)


def sample_run(n=6, *, uid="fresh", actor=None):
    frames = [dict(shot(i,100+i*20), run_id=uid, target_id=actor or encounters.PRIMARY["emma"])
              for i in range(n)]
    times = np.array([f["source_ns"] for f in frames])
    data = dict(name="example",rows=frames,times=times,observed_seconds=.12,
                valid=np.ones(n,bool),dispatch=times+4*MS,
                events=[dict(track=identity(frames[0]),kind="hp_drop",start_ns=125*MS,end_ns=129*MS)])
    data["eligible"] = scoring_windows(data, data["dispatch"])
    actions = [dict(f,kind="decision",decision_ns=f["source_ns"]+4*MS,guard_abstention=None,
                    student_score=.01,raw_suggest=False,guard_continuous=bool(i),
                    binding="right-mouse",armed=True,authorization=1,result="wait")
               for i,f in enumerate(frames)]
    x = np.zeros((n,guard.WIDTH),np.float32)
    x[:,160] = x[:,0] = x[:,162] = 1.
    x[:,24] = np.arange(n)
    return data, actions, x


class EnemyGuardTests(OfflineControlCase):
    def setUp(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.root = tmp/"outputs"
        self.enterContext(patch.object(encounters,"ROOT",self.root))
        self.folder = self.root/"teacher-live"/"run-1-2"
        (self.folder/"teacher").mkdir(parents=True)
        self.spec = shared.profile("emma", {"target_id":encounters.PRIMARY["emma"]},
                                   binding="right-mouse",marker="front")
        self.path = guard.location("emma","front",None)
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(package())

    def test_readonly_and_isolation(self):
        net = guard.Network.load(package(),"emma","front",None)
        self.assertEqual(sum(a.size for layer in net.layers for a in layer),28739)
        for layer in net.layers:
            for a in layer:
                self.assertFalse(a.flags.writeable)
        for args in (("monk","front",None), ("emma","unknown",None), ("emma","front",1.),
                     ("emma","front",None,"validation"),("emma","front",None,"earlier")):
            with self.subTest(args=args),self.assertRaises(ValueError):
                guard.Network.load(package(),*args)
        for changes in (dict(train=["validation"]),dict(train=["a","a"]),dict(cutoff=None),
                        dict(calibration=None),dict(cutoff=0.),dict(cutoff=1.1),
                        dict(temperature=0.),dict(temperature=None),dict(temperature=2.),
                        dict(scope={**net.info["scope"],"version":"enemy-guard-1"}),
                        dict(scope={**net.info["scope"],"source":"other"}),
                        dict(scope={**net.info["scope"],"shadow_only":False})):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                guard.Network.load(package(**changes),"emma","front",None)
        for boss in ("dragon","monkeys"):
            with self.assertRaises(ValueError):
                guard.location(boss,"front",None)
            self.assertIsNone(guard.open_shadow(self.folder,dict(combat=False),None,"fresh"))
        with np.load(BytesIO(package()),allow_pickle=False) as src:
            arrays = dict(src)
        arrays["w0"][0,0] += 1
        raw = BytesIO()
        np.savez(raw,**arrays)
        with self.assertRaises(ValueError):
            guard.Network.load(raw.getvalue(),"emma","front",None)

    @unittest.skipUnless(shared.EXPORT.is_file(),"requires the verified shared model")
    def test_frozen_shared_window_and_past_only_reconstruction(self):
        data, actions, x = sample_run()
        student = shared.SharedStudent("emma")
        self.assertTrue(all(not a.flags.writeable for layer in student.layers for a in layer))
        replay = samples.from_verified("fresh",data,actions,x)
        observed = []
        for i, window in replay.windows():
            v = x[i]
            student.step(data["rows"][i],bool(i),v[:96],v[96:160])
            np.testing.assert_array_equal(window,student.current)
            self.assertFalse(student.current.flags.writeable)
            observed.append(window)
        x[-1,24] += 100.
        data["events"].clear()
        before = [w for _,w in replay.windows()]
        np.testing.assert_array_equal(before[:-1],observed[:-1])
        self.assertFalse(np.array_equal(before[-1],observed[-1]))
        student.step(dict(data["rows"][-1],source_ns=235*MS),True,None,None)
        self.assertIsNone(student.current)

    def test_historic_score_only_and_no_control_side_effects(self):
        self.path.write_bytes(package(calibrated=False))
        data,actions,x = sample_run()
        unchanged = copy.deepcopy(actions)
        shadow = guard.open_shadow(self.folder,self.spec,None,"fresh")
        replay = samples.from_verified("fresh",data,actions,x)
        for i,window in replay.windows():
            shadow.clock = lambda:data["dispatch"][i]+MS
            shadow.observe(data["rows"][i],actions[i],window)
        self.assertIsNone(shadow.error)
        self.assertEqual(actions,unchanged)
        self.assertTrue(all(row[5]>.7 and not row[6] and row[7]<.01 for row in shadow.trace))
        self.assertFalse(hasattr(shadow,"backend"))
        self.assertIsNone(shadow.alert)
        self.assertIn("只评分", guard.readiness("emma","front",None))
        self.assertIn("仅共享", guard.readiness("emma","unknown",None))

    @unittest.skipUnless(shared.EXPORT.is_file(),"requires the verified shared model")
    def test_capture_writer_scores_only_after_the_controller(self):
        from .exploration_learning import empty_totals
        from .explore_guard import ExploreGuard
        from .state_features import MotionTracker
        from .teacher_stream import _Writer
        from .test_combat_filter import combat
        from .test_recording import state

        (self.folder/"student").mkdir()
        actor = encounters.PRIMARY["emma"]
        spec = shared.profile("emma",{"target_id":actor},binding="simulate",marker="front")
        log = self.folder/"teacher/actions.jsonl"
        now = [0]
        control = ExploreGuard(log,reflection=spec,target=actor,seed=5,learning=empty_totals(),clock=lambda:now[0])
        writer = _Writer(self.folder,None,control=control)
        writer.shadow = guard.open_shadow(self.folder,spec,None,"fresh")
        writer.shadow.clock = lambda:now[0]+1000
        frames = StringIO()
        tracker = MotionTracker()
        try:
            for i in range(3):
                t = 100+i*20
                pixels = combat()
                pixels[160:210,40:80] = 40+i*45
                for tick in (t-1,t+2):
                    writer.recent.append(tracker.update(dict(state(i,tick,1.5),run_id="fresh",target_id=actor)))
                now[0] = (t+4)*MS
                writer._save(shot(i,t),pixels,frames)
                self.assertEqual(len(writer.shadow.trace),i+1,writer.shadow.error)
                self.assertLess(control.decision["decision_ns"],writer.shadow.trace[-1][2])
                self.assertIsNotNone(control.policy.current)
                scalar,logits = writer.shadow.net.predict(control.policy.current)
                self.assertEqual(writer.shadow.trace[-1][7],scalar)
                np.testing.assert_array_equal(writer.shadow.trace[-1][8],
                                               forecast.distribution(logits,forecast.TEMPERATURE))
        finally:
            stats = control.close()
        self.assertFalse(stats["live_input"])
        self.assertEqual(writer.shadow.finish(self.folder)["count"],3)
        self.assertNotIn("specialist",log.read_text(encoding="utf8"))

    def test_unavailable_damaged_and_cross_boss_are_optional(self):
        self.assertIsNone(guard.open_shadow(self.folder,self.spec,2.,"fresh"))
        for bad in (b"damaged",package(boss="monk"),package(marker="unknown"),
                    package(train=["fresh"]),package(calibration="fresh")):
            self.path.write_bytes(bad)
            self.assertIsNone(guard.open_shadow(self.folder,self.spec,None,"fresh"))
        self.assertFalse((self.folder/"teacher"/guard.OPENING).exists())
        shadow = guard.Shadow(guard.Network.load(package(),"emma","front",None),"fresh")
        data,actions,x = sample_run(actor=encounters.MONK)
        shadow.observe(data["rows"][0],actions[0],x)
        self.assertTrue(shadow.finish(self.folder)["error"])
        self.assertFalse(shadow.trace)

    def test_authorization_discontinuities_and_invalid_frames(self):
        for reason in ("blocked","unarmed","skip","track","serial","missing","late","abstain","gap"):
            data,actions,x = sample_run()
            if reason=="blocked":
                actions[0]["result"] = "blocked"
            elif reason=="unarmed":
                actions[0]["armed"] = False
            elif reason=="serial":
                actions[0]["authorization"] = 0
            elif reason=="gap":
                actions[1]["guard_continuous"] = False
            elif reason=="track":
                data["rows"][0]["segment"] = 2
                actions[0]["segment"] = 2
            elif reason=="skip":
                actions[0]["kind"] = "skip"
                data["dispatch"][0] = -1
            elif reason=="late":
                actions[0]["decision_ns"] += 51*MS
            elif reason=="abstain":
                actions[0]["guard_abstention"] = "no_lock_or_geometry"
            if reason in ("missing","skip"):
                x[0] = 0.
                data["valid"][0] = False
                actions[0]["student_score"] = None
            replay = samples.from_verified("fresh",data,actions,x)
            shadow = guard.Shadow(guard.Network.load(package(),"emma","front",None),"fresh")
            windows = dict(replay.windows())
            for i,f in enumerate(data["rows"]):
                shadow.clock = lambda:actions[i]["decision_ns"]+MS
                shadow.observe(f,actions[i],windows.get(i))
            with self.subTest(reason=reason):
                self.assertIsNone(shadow.error)
                first = 0 if reason in ("track","gap","serial") else 1
                self.assertEqual([row[0] for row in shadow.trace if row[6]],[first])
                _,logits = review.predict(replay,shadow.net)
                scores = forecast.risk(forecast.distribution(logits,forecast.TEMPERATURE),5*MS)
                flags = review.suggestions(replay,scores,.7)
                np.testing.assert_array_equal(np.flatnonzero(flags),[first])

    def test_audit_uses_snapshot_and_actual_clock(self):
        data,actions,x = sample_run()
        actions[0]["armed"] = False
        replay = samples.from_verified("fresh",data,actions,x)
        shadow = guard.open_shadow(self.folder,self.spec,None,"fresh")
        self.path.write_bytes(package(calibrated=False))
        for i,w in replay.windows():
            shadow.clock = iter(int(data["dispatch"][i])+d*MS for d in (1,1,2)).__next__
            shadow.observe(data["rows"][i],actions[i],w)
        info = shadow.finish(self.folder)
        meta = dict(guard_test=dict(reflection=self.spec,specialist_guard=info),run_id="fresh")
        result = review.audit(self.folder,meta,replay)
        self.assertEqual(result["same_time"]["hp"],1)
        self.assertEqual(result["at_completion"]["hp"],0)
        self.assertEqual(result["elapsed"]["median_ms"],1)
        path = self.folder/"teacher"/guard.TRACE
        with np.load(path,allow_pickle=False) as src:
            rows = src["rows"]
        for field in ("score","suggest","guard","prob","frame","start","source","ready","end"):
            edited = rows.copy()
            edited[field][1] = 0
            np.savez(path,rows=edited)
            info["trace"] = sha256(path.read_bytes()).hexdigest()
            with self.subTest(field=field),self.assertRaises(ValueError):
                review.audit(self.folder,meta,replay)

    def test_expired_shadow_warning_cannot_count_as_early(self):
        data,actions,x = sample_run(n=2)
        actions[0]["armed"] = False
        data["events"][0].update(start_ns=225*MS,end_ns=229*MS)
        data["eligible"] = scoring_windows(data,data["dispatch"])
        replay = samples.from_verified("fresh",data,actions,x)
        shadow = guard.open_shadow(self.folder,self.spec,None,"fresh")
        shadow.clock = iter([105*MS,105*MS,106*MS,125*MS,125*MS,171*MS]).__next__
        for i,w in replay.windows():
            shadow.observe(data["rows"][i],actions[i],w)
        meta = dict(guard_test=dict(reflection=self.spec,specialist_guard=shadow.finish(self.folder)),
                    run_id="fresh")
        result = review.audit(self.folder,meta,replay)
        self.assertEqual((result["stale"],result["stale_suggestions"]),(1,1))
        self.assertEqual(result["same_time"]["hp"],1)
        self.assertEqual(result["at_completion"]["hp"],0)
        actions[1]["send_end_ns"] = 126*MS
        with self.assertRaises(ValueError):
            review.audit(self.folder,meta,samples.from_verified("fresh",data,actions,x))

    def test_partition_and_cold_start(self):
        sources = [(str(i),self.folder) for i in range(8)]
        self.assertEqual(training.split(sources[:1]), (sources[:1],None,None))
        self.assertEqual(training.split(sources[:2]), (sources[:1],sources[1],None))
        self.assertEqual(training.split(sources,test_last=True),(sources[2:6],sources[6],sources[7]))
        for invalid in ([],sources[:2],sources+sources[:1]):
            with self.assertRaises(ValueError):
                training.split(invalid,test_last=True)
        data,actions,x = sample_run()
        examples = samples.from_verified("fresh",data,actions,x)
        self.assertEqual(training.calibrate(examples,np.zeros(len(x))),(None,None))
        self.assertEqual(training.calibrate(examples,np.full(len(x),.93))[0],.93)
        examples.active[0] = False
        examples.data.update(guard_mask=np.ones(len(x),bool),
                             forecast_targets=np.zeros((len(x),forecast.BINS),np.int8))
        examples.data["forecast_targets"][1,0] = 1
        with patch.object(tune,"MAX_ROWS",len(x)):
            rows = tune.training_rows([examples],1)
        self.assertEqual(len(rows.x),len(x)-1)
        self.assertEqual(int(rows.guard.sum()),1)
        self.assertEqual(len(rows.monitor),0)

    def test_only_eligible_verified_ledger_sources_in_insertion_order(self):
        db = sqlite3.connect(self.path.parent/"motions.sqlite3")
        try:
            db.execute("CREATE TABLE runs(run_id TEXT, source TEXT)")
            for uid, change in (("z",{}),("sim",dict(binding="simulate")),("a",{}),
                                ("marker",dict(marker="unknown")),("speed",{}),("retained",{})):
                run = self.folder.parent/uid
                (run/"combat").mkdir(parents=True)
                db.execute("INSERT INTO runs VALUES(?,?)",(uid,str(run)))
                summary = dict(uid=uid,spec=dict(self.spec,**change),speed=2. if uid=="speed" else None,
                               active=True,scores=dict(shared=dict(references=1)))
                (run/"combat/reflection-guard.json").write_text(json.dumps(summary),encoding="utf8")
                if uid=="retained":
                    (run/"teacher").mkdir()
                    (run/"teacher/recording-retention.json").touch()
            db.commit()
        finally:
            db.close()
        self.assertEqual([s[0] for s in samples.records("emma","front",None)],["z","a"])
        self.assertEqual(samples.records("monk","front",None),[])
        old = self.path.read_bytes()
        with patch.object(training,"busy_for_maintenance",return_value=True),self.assertRaises(ValueError):
            training.prepare("emma","front",None,publish=True)
        self.assertEqual(self.path.read_bytes(),old)

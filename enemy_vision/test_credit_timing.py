"""Regression tests for teacher-only attribution. No input device or game required."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import credit_timing as ct, group_credit
from .exploration_learning import RoundTeacher, empty_totals
from .exploration_memory import _commit, load
from .guard_control import MS
from .test_exploration_learning import sample, trace
from .test_recording import shot
from .recording import identity


class AttributionTests(TestCase):
    def test_boundaries(self):
        for ms, reason in ((-401,None),(-400,"recent_injury"),(0,"recent_injury"),
                           (1,"immediate_injury"),(50,"immediate_injury"),(51,None)):
            proof = ct.evidence(500*MS,(500+ms)*MS,123)
            self.assertEqual((proof or {}).get("reason"),reason)
        self.assertIsNone(ct.evidence(100,101,0))

    def test_receipt_not_decision_and_raw_result_survives(self):
        for action,expected,delta in (("attack","recent_injury",-1),("wait","immediate_injury",1)):
            tc = trace(action, change=lambda t:dict(wolf_hp=700 if t>=104 else 1000))
            q, = tc.rows
            self.assertEqual(tc.finish()["attribution"],ct.VERSION)
            self.assertEqual(q["exclusion"],expected)
            self.assertEqual(q["injury_timing"]["delta_ns"],delta*MS)
            self.assertEqual(q["raw_outcome"]["reward"],0 if delta<0 else -1)
            self.assertNotIn("reward",q)
            self.assertEqual(tc.totals,empty_totals())
            self.assertEqual(tc.counts["scored"],0)
            self.assertIsNone(tc.pending)

    def test_recent_hit_does_not_create_a_neutral_or_an_ordinary_strategy(self):
        t = RoundTeacher(keep_rows=True, motions={},grouped=True)
        trace(teacher=t,change=lambda j:dict(wolf_hp=700 if j>=96 else 1000,
                                              enemy_hp=9000 if j>=740 else 10000))
        self.assertEqual(t.rows[0]["exclusion"],"recent_injury")
        self.assertEqual(t.motions,{})
        self.assertEqual(t.counts["late_adjusted"],0)
        self.assertEqual(t.begin(2),RoundTeacher().begin(2))
        with TemporaryDirectory() as folder:
            db = Path(folder)/"ledger.sqlite3"
            self.assertEqual(_commit(db,t.rows,"verified_live")["added"],0)
            self.assertEqual(load(db),empty_totals())

    def test_later_damage_and_old_recordings_keep_their_own_scoring(self):
        for at, enabled, why in ((128,True,"immediate_injury"),(156,True,None),(128,False,None)):
            t = RoundTeacher(keep_rows=True,attribute_hits=enabled)
            trace(teacher=t,change=lambda j:dict(wolf_hp=600 if j>=at else 1000))
            q, = t.rows
            self.assertEqual(q["exclusion"],why)
            self.assertEqual(t.counts["scored"],int(why is None))
            if not why:
                self.assertEqual(q["reward"],-1)
            self.assertEqual("attribution" in t.finish(),enabled)
            self.assertEqual("attribution" in q,enabled)

    def test_history_beyond_deque_no_future_refill_or_cross_authorization(self):
        guard = dict(armed=True,timeline="live",result="wait",authorization=5)
        tracker = ct.HitHistory()
        readings = [sample(90),sample(95,coordinate_status="pending",wolf_hp=100),
                    sample(100,wolf_hp=700),sample(101,wolf_hp=600)]
        tracker.observe(dict(shot(1,103),capture_start_ns=100*MS),readings,guard)
        self.assertEqual(tracker.prior(103*MS)["hp_loss"],300)
        for t in range(120,501,20):
            tracker.observe(shot(t,t),[sample(t,wolf_hp=700)],guard)
        self.assertEqual(tracker.prior(500*MS)["delta_ns"],-400*MS)
        self.assertIsNone(tracker.prior(501*MS))
        tracker.observe(shot(5,510),[sample(510,wolf_hp=600)],guard)
        self.assertEqual(tracker.prior(511*MS)["hp_loss"],100)
        tracker.observe(shot(6,515),[sample(510,wolf_hp=600),sample(515)],guard)
        self.assertIsNone(tracker.prior(515*MS))
        tracker.observe(shot(7,520),[sample(520,wolf_hp=100)],guard)
        tracker.observe(shot(8,525),[sample(515),sample(520,wolf_hp=100)],dict(guard,authorization=6))
        self.assertIsNone(tracker.prior(526*MS))

    def test_gap_and_other_episode_cannot_supply_a_hit(self):
        tracker = ct.HitHistory()
        guard = dict(armed=True,timeline="live",result="wait",authorization=5)
        tracker.observe(shot(1,100),[sample(50),sample(100,wolf_hp=500)],guard)
        self.assertIsNone(tracker.prior(100*MS))
        tracker.observe(shot(2,120),[sample(120,wolf_hp=100)],guard)
        self.assertIsNotNone(tracker.prior(120*MS))
        tracker.observe(dict(shot(3,140),episode=2,segment=2),[sample(140,episode=2)],guard)
        self.assertIsNone(tracker.prior(140*MS))

    def test_archive_uses_valid_reads_around_pending_samples(self):
        rows = [sample(t,wolf_hp=700 if t>=100 else 1000,
                       coordinate_status="pending" if t in (96,100) else "valid")
                for t in range(4,128,4)]
        def check(track, hp):
            stream = BytesIO(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
            return group_credit._confirmed_drop(stream,track,96*MS-100,100*MS,hp)
        track = identity(rows[0])
        self.assertEqual(check(track,700),(0,104*MS,300))
        self.assertIsNone(check(track,500))
        self.assertIsNone(check(identity(sample(100,episode=2)),700))
        for r in rows:
            if 70*MS < r["sample_ns"] < 100*MS:
                r["coordinate_status"]="pending"
        self.assertIsNone(check(track,700))

"""No system input, captured frames or production databases required."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import group_credit as gc, motion_policy as mp
from .arena import TARGET
from .exploration_learning import VERSION, empty_totals, probabilities
from .exploration_policy import OPENING, changed_fraction
from .guard_control import MS


class CreditTests(TestCase):
    def test_delayed_pressure_reads_only_previous_authorized_interval(self):
        row = dict(run_id="old",episode=2,segment=3,context="after_deflect",strategy={},
                   start_ns=100*MS,end_ns=700*MS,observed_until_ns=700*MS,follow_until_ns=990*MS,
                   follow_end="another_input",short_reward=0.,terms={"damage":0.})
        samples = [dict(run_id="old",episode=2,segment=3,target_id=TARGET,state_tick=t//20,
                        sample_ns=t*MS,sample_end_ns=t*MS,wolf_hp=100,enemy_hp=500,
                        wolf_max_hp=100,enemy_max_hp=500,coordinate_status="valid",
                        enemy_max_posture=5000,wolf_posture=80,enemy_posture=4850 if t>=800 else 5000)
                   for t in range(0,1150,10)]
        with TemporaryDirectory() as folder:
            path = Path(folder)/"positions.jsonl"
            path.write_text("".join(json.dumps(s)+"\n" for s in samples),encoding="utf8")
            with path.open("rb") as stream:
                for item in samples:
                    self.assertEqual(gc._seek_sample(stream,item["sample_ns"]),item)
                self.assertIsNone(gc._seek_sample(stream,904*MS))
            self.assertEqual(gc._prior_pressure(row,path)["adjustment"],.09)
            for replacement in [dict(run_id="other"),dict(segment=4),dict(episode=9),
                                dict(observed_until_ns=703*MS),dict(follow_until_ns=810*MS),
                                dict(follow_end="state_gap"),dict(follow_end="hp_change")]:
                self.assertIsNone(gc._prior_pressure(dict(row,**replacement),path))
            samples[90]["wolf_hp"] -= 1
            path.write_text("".join(json.dumps(s)+"\n" for s in samples),encoding="utf8")
            self.assertIsNone(gc._prior_pressure(row,path))

    def setUp(self):
        db = self.db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
        ATTACH DATABASE ':memory:' AS experience;
        ATTACH DATABASE ':memory:' AS acts;
        CREATE TABLE experience.attempts (
            run_id,frame,episode,context,action,reward,details,source,policy);
        CREATE TABLE acts.sessions(uid,mode);
        CREATE TABLE acts.samples(uid,start,target,info,decision,phase);
        CREATE TABLE acts.phases(id,target,action);
        INSERT INTO acts.sessions VALUES ('old','recorded'),('sim','replay');
        """)
        db.execute("INSERT INTO acts.phases VALUES (1,?,7)", (TARGET,))
        self.interval(5, 15)
        self.interval(16, 20, recognized=False)

    def test_archive_formats_only_select_position_logs(self):
        self.db.execute("ALTER TABLE acts.sessions ADD COLUMN source")
        self.db.execute("UPDATE acts.sessions SET source='run-earlier' WHERE uid='old'")
        self.db.execute("INSERT INTO acts.sessions VALUES ('new','recorded','run-recent')")
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            for uid, name, version in (("old", "run-earlier", "ordinary-choice-1"),
                                       ("new", "run-recent", mp.GROUP_VERSION)):
                folder = base/name
                folder.mkdir()
                data = dict(run_id=uid, guard_test=dict(exploration=dict(motion_version=version)))
                (folder/"session.json").write_text(json.dumps(data), encoding="utf8")
            sources, past = gc._archives(self.db, base)
            self.assertEqual(sources, {"old": base/"run-earlier", "new": base/"run-recent"})
            self.assertEqual(past, {"old": base/"run-earlier/teacher/positions.jsonl"})

    def interval(self, start, end, *, recognized=True):
        info = dict(start=start,end=end,run_id="old",episode=2,segment=3,target_id=TARGET)
        vote = dict(status="recognized" if recognized else "unknown",
                    phase_before=1 if recognized else None,action_before="A010")
        self.db.execute("INSERT INTO acts.samples VALUES ('old',?,?,?,?,1)",
                        (start,TARGET,json.dumps(info),json.dumps(vote)))

    def put(self, frame, label=None, *, segment=3, run="old", source="verified_live"):
        cue = None if label is None else dict(label=label)
        q = dict(run_id=run,frame=frame,episode=2,segment=segment,context="pressure",action="attack",
                 strategy=dict(model="forest",cue=cue),reward=.45,exclusion=None)
        self.db.execute("INSERT INTO experience.attempts VALUES (?,?,?,?,?,?,?,?,?)",
                        (run,frame,2,q["context"],"attack",q["reward"],json.dumps(q),source,VERSION))

    def test_imported_same_number_is_never_proof_of_agreement(self):
        self.put(6,"A010")
        self.put(7)
        self.db.execute("CREATE TABLE experience.r3_imports(uid PRIMARY KEY)")
        self.db.execute("INSERT INTO experience.r3_imports VALUES ('old')")
        refs,skipped = gc._references(self.db,{"A007"})
        self.assertEqual([q["frame"] for q in refs],[7])
        self.assertEqual(skipped,{"previous_catalog":1})

    def test_before_the_first_student_only_verified_r3_pressure_can_be_reassigned(self):
        for frame in (6,7,8,17):
            self.put(frame)
        self.db.execute("""UPDATE experience.attempts SET
            details=json_remove(details,'$.strategy')""")
        self.db.execute("""UPDATE experience.attempts SET details=json_set(details,
            '$.ordinary_policy',?) WHERE frame!=6""",(mp.GROUP_VERSION,))
        self.db.execute("""UPDATE experience.attempts SET details=json_set(details,
            '$.previous_receipt_ns',100) WHERE frame!=7""")
        refs, skipped = gc._references(self.db,{"A007"})
        self.assertEqual([(x["frame"],x["from_pool"]) for x in refs],[(8,True)])
        self.assertEqual(skipped,{"unknown":1})

    def test_known_group_with_wrong_exact_phase_is_excluded(self):
        self.put(6,"A010")
        self.db.execute("UPDATE experience.attempts SET details=json_set(details,'$.strategy.cue.phase',2)")
        self.assertEqual(gc._references(self.db,{"A007"}),([],{"phase_conflict":1}))

    def test_mibu_same_group_number_needs_matching_frame_target_and_credit(self):
        from .encounters import MONK
        self.put(6)
        allowed = {"A007"}
        self.assertFalse(gc._references(self.db,allowed,expected=MONK)[0])
        self.db.execute("UPDATE acts.phases SET target=?", (MONK,))
        self.db.execute("UPDATE acts.samples SET target=?,info=json_set(info,'$.target_id',?)",(MONK,MONK))
        self.assertFalse(gc._references(self.db,allowed,expected=MONK)[0])
        self.db.execute("UPDATE experience.attempts SET details=json_set(details,'$.target_id',?)",(MONK,))
        self.assertEqual(gc._references(self.db,allowed,expected=MONK)[0][0]["label"],"A007")
        self.assertFalse(gc._references(self.db,allowed)[0])

    def test_hit_quarantine_removes_both_paths_once_and_preserves_unaffected_rows(self):
        from unittest.mock import patch
        from .exploration_memory import _totals
        from .credit_timing import VERSION as fixed
        self.put(5)
        self.put(6,"A010")
        self.put(7)
        self.put(8,"A010")
        self.put(9,segment=4)
        self.db.execute("UPDATE experience.attempts SET details=json_set(details,'$.start_ns',?)",(150*MS,))
        self.db.execute("UPDATE experience.attempts SET details=json_set(details,'$.attribution',?) WHERE frame=7",(fixed,))
        self.db.execute("UPDATE experience.attempts SET details=json_set(details,'$.start_ns',?) WHERE frame=8",(601*MS,))
        original = _totals(self.db)
        pooled = deepcopy(original)
        with patch.object(gc,"_archive_hits",return_value={(3,2,TARGET):[(0,200*MS,300)]}):
            held = gc._quarantine(self.db,{"old":Path(".")},pooled,TARGET)
        self.assertEqual(set(held),{("old",5),("old",6)})
        self.assertEqual(pooled["pressure"]["attack"],[2,.9])
        refs,_ = gc._references(self.db,{"A007"},held=held)
        self.assertEqual([r["frame"] for r in refs],[7,8])
        self.assertEqual(_totals(self.db),original)

    def test_matching_is_by_run_episode_segment_and_half_open_interval(self):
        self.put(3)
        self.put(5)
        self.put(6,"007")
        self.put(7,"A010")
        self.put(8,"A007")
        self.put(9,segment=2)
        self.put(10,source="interrupted_receipts")
        self.put(11,run="sim")
        self.put(15)
        self.put(16)
        refs,skips = gc._references(self.db,{"A007"})
        self.assertEqual([q["frame"] for q in refs],[5,6,7])
        self.assertEqual([q["from_pool"] for q in refs],[True,False,False])
        self.assertEqual(skips,dict(no_interval=2,different_track=1,conflict=1,unknown=1))
        self.assertEqual(gc._book(refs,{"A007"},{"old"})["pressure"]["A007"]["attack"],[3,1.35])
        self.assertFalse(gc._references(self.db,{"A010"})[0])
        with self.assertRaises(ValueError):
            gc._book(refs+refs,{"A007"},{"old"})

    def test_restore_rejects_self_history_and_mismatched_model(self):
        self.put(6)
        refs,_ = gc._references(self.db,{"A007"})
        record = dict(version=mp.GROUP_VERSION, labels={"001":"A007"}, runs=["old"],
                      references=refs, pooled=empty_totals(), model="verified",stages={"labels":{"001":"A007"}})
        data = json.dumps(record).encode()
        digest = sha256(data).hexdigest()
        with TemporaryDirectory() as tmp:
            (Path(tmp)/mp.SNAPSHOT_FILE).write_bytes(data)
            self.assertIn("pressure",gc.restore(tmp,digest,"verified","new")["totals"])
            for name,uid,signature in [("other","new",digest),("verified","old",digest),
                                       ("verified","new","mismatch")]:
                with self.assertRaises(ValueError):
                    gc.restore(tmp,signature,name,uid)


class DistributionTests(TestCase):
    def test_support_separates_alternatives_from_repeating_one_choice(self):
        stats = {"pressure":{
            "A001":{"attack":[17,0.], "wait":[0,0.]},
            "A002":{"attack":[2,0.], "wait":[1,0.]},
            "A003":{"attack":[3,0.], "wait":[2,0.]},
            "001":{"attack":[3,0.], "wait":[2,0.]},
            "A004":{"attack":[0,0.], "wait":[0,0.]}},
            "near":{"A001":{"attack":[1,1.], "circle":[0,0.], "wait":[0,0.]}}}
        self.assertEqual(mp.group_support(stats),dict(pairs=4, outcomes=26, single_outcome=1,
                                                      comparable=2,repeated=1))

    def test_canonical_namespace_and_invalid_numbers(self):
        for name in ("A001","A1000","A908"):
            self.assertTrue(mp.group_id(name))
        for name in ("001","A000","A1","A0001","Ａ001","P003","A-1","A1.5",None):
            self.assertFalse(mp.group_id(name))

    def test_no_global_extra_probe_after_moving_scored_trials(self):
        totals = empty_totals()
        totals["pressure"]["attack"] = [11,1.]
        book = {"pressure":{"A001":{"attack":[2,1.],"wait":[3,-1.]}}}
        weights = probabilities(totals)
        prior = deepcopy((totals,book))
        rules = mp.publish(weights,totals,book)
        self.assertEqual(rules["pressure",False][None],(weights["pressure"],"pooled"))
        self.assertEqual((totals,book),prior)
        self.assertNotIn("001",rules["pressure",False])

    def test_ordered_relative_rewards_with_a_nonzero_probability_floor(self):
        for ctx in mp.CONTEXTS:
            base = OPENING[ctx]
            for values in product((-3,0,3),repeat=len(base)):
                stats = {key:[3,v] for key,v in zip(base,values)}
                p,mode = mp.distribution(base,ctx,stats,named=True,grouped=True)
                self.assertEqual(mode,"local")
                self.assertAlmostEqual(sum(p.values()),1.)
                self.assertGreater(min(p.values()),0.)
                if len(set(values))==1:
                    self.assertEqual(p,base)
                for k,v in stats.items():
                    if v[1] == 3:
                        continue
                    better = dict(stats,**{k:[3,v[1]+1]})
                    q,_ = mp.distribution(base,ctx,better,named=True,grouped=True)
                    self.assertGreaterEqual(q[k]+1.e-12,p[k])

    def test_counterfactuals_keep_counts_and_isolate_prior_results(self):
        ctx,base = "pressure",OPENING["pressure"]
        prior = {"attack":[2,.1],"wait":[1,-1.]}
        current = {"attack":[3,-.9],"wait":[1,-1.]}
        other = mp.score_controls(base,ctx,prior,current)
        p,_ = mp.distribution(base,ctx,current,named=True,grouped=True)
        self.assertGreater(other["without_session"]["attack"],p["attack"])
        self.assertLess(other["without_history"]["attack"],p["attack"])
        self.assertGreater(other["without_probe"]["attack"],p["attack"])
        self.assertAlmostEqual(changed_fraction(other["without_scores"],p),
                               abs(other["without_scores"]["attack"]-p["attack"]))
        self.assertEqual(changed_fraction(p,p),0.)
        with self.assertRaises(ValueError):
            changed_fraction(p,dict(reversed(p.items())))

    def test_first_failure_does_not_ban_attack_and_repeated_losses_reverse_it(self):
        def attack(n):
            stats = {"attack":[n,-n],"wait":[0,0.]}
            return mp.distribution(OPENING["pressure"],"pressure",stats,named=True,grouped=True)[0]["attack"]
        # One poor outcome can transfer at most one third of the available mass.
        initial = OPENING["pressure"]["attack"] * (1.-mp.PROBE["pressure"])
        self.assertAlmostEqual(attack(1), initial - (initial-.015)/3.)
        self.assertLess(attack(4),attack(1))
        self.assertGreater(attack(20),.01)

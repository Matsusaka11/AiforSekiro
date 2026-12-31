"""Migration runs on temporary, generated WGC-shaped inputs only."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import encounters, exploration_memory, prepare_r3
from .guard_control import MS
from .action_store import verify
from .recording_features import digest
from .test_monk_transfer import synthetic_capture


class RebuildTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()/"outputs"
        self.enterContext(patch.object(encounters,"ROOT",self.root))
        self.old = self.root/"teacher-memory"
        self.new = encounters.bank(encounters.DEFAULT)
        self.old.mkdir(parents=True)
        self.run,_,_,_ = synthetic_capture(self.root,"run-generated",encounters.GENICHIRO,stable_lock=True)
        with closing(sqlite3.connect(self.old/"motions.actions.sqlite3")) as db,db:
            db.execute("CREATE TABLE sessions(uid,source,mode)")
            db.execute("INSERT INTO sessions VALUES (?,?,?)",(self.run.name,str(self.run),"observations"))
        with closing(sqlite3.connect(self.old/"motions.sqlite3")) as db,db:
            db.execute("CREATE TABLE runs(run_id)")
            db.execute("INSERT INTO runs VALUES (?)",(self.run.name,))

    def test_one_fight_does_not_publish_its_own_learner_or_change_original(self):
        original = {p:digest(p) for p in self.old.iterdir()}
        out = prepare_r3.rebuild()
        self.assertEqual(out["banks"][0]["runs"],1)
        self.assertFalse(out["banks"][0]["trained"])
        self.assertEqual(verify(self.new/"motions.sqlite3")["runs"],1)
        self.assertFalse((self.new/"exploration.sqlite3").exists())
        self.assertEqual(original,{p:digest(p) for p in self.old.iterdir()})
        with self.assertRaises(FileExistsError):
            prepare_r3.rebuild()
        with self.assertRaises(ValueError):
            encounters.check_destination("genichiro",self.old/"scores.sqlite3")
        self.assertFalse(list(self.root.glob(".r3-*")))

    def test_even_a_cold_opponent_refuses_an_old_catalog_before_play(self):
        from .encounter_training import inspect
        prepare_r3.rebuild()
        with closing(sqlite3.connect(self.new/"motions.actions.sqlite3")) as db,db:
            db.execute("PRAGMA user_version=1")
        with self.assertRaisesRegex(ValueError,"版本"):
            inspect(encounters.DEFAULT)

    def test_mismatched_source_or_failure_does_not_leave_a_partial_bank(self):
        with patch.object(prepare_r3,"training_mask",side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                prepare_r3.rebuild()
        self.assertFalse(self.new.exists())
        self.assertFalse(list(self.root.glob(".r3-*")))
        with closing(sqlite3.connect(self.old/"motions.actions.sqlite3")) as db,db:
            db.execute("UPDATE sessions SET mode='replay'")
        with self.assertRaises(ValueError):
            prepare_r3.rebuild()
        self.assertFalse(self.new.exists())

    def test_migration_and_coach_use_only_confirmed_positions_for_overlap(self):
        bank = self.root/"verified.sqlite3"
        track = dict(run_id="game",episode=3,segment=4,target_id=encounters.GENICHIRO,track_start_ns=0)
        frames = [dict(track,frame=n) for n in (1,2)]
        entry = dict(track,context="pressure",action="attack",pressure_anchor=1,frame=2,
                     start_ns=900*MS,observed_until_ns=1500*MS,reward=.2,exclusion=None)
        exploration_memory._commit(bank,[entry],"verified_live")
        log = [dict(kind="key",frame=1,action="thrust",down=True,result="sent",end_ns=180*MS),
               dict(kind="plan",frame=2,choice="attack",context="pressure",
                    pressure=dict(anchor=1,receipt_ns=180*MS)),
               dict(kind="key",frame=2,action="attack",down=True,result="sent",end_ns=900*MS)]
        states = [dict(track,sample_ns=t*MS,coordinate_status=status,enemy_hp=1000,enemy_posture=value)
                  for t,status,value in [(891,"valid",500),(899,"pending",400),(908,"valid",480)]]
        def review(data):
            with patch.object(prepare_r3,"lines",return_value=log):
                return prepare_r3._prior_impacts(bank,"game",self.run,frames,data)
        self.assertEqual(review(states[:2]+[dict(states[2],segment=7)]),0)
        self.assertEqual(review([dict(states[0],sample_ns=880*MS),*states[1:]]),0)
        self.assertEqual(exploration_memory.load(bank)["pressure"]["attack"],[1,.2])
        self.assertEqual(review(states),1)
        self.assertEqual(exploration_memory.load(bank)["pressure"]["attack"],[0,0.])
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("ATTACH DATABASE ? AS experience",(str(bank),))
            self.assertEqual(exploration_memory._totals(db)["pressure"]["attack"],[0,0.])
            self.assertEqual(db.execute("SELECT count(*) FROM attempts").fetchone(),(1,))
            proof = json.loads(db.execute("SELECT proof FROM r3_overlaps").fetchone()[0])
            self.assertEqual(proof["overlap_posture"],20)
        log[0]["end_ns"] += MS
        with self.assertRaises(ValueError):
            review(states)

    def test_copy_preserves_physical_rows_and_marks_their_source(self):
        path = self.old/"exploration.sqlite3"
        with closing(sqlite3.connect(path)) as db,db:
            db.execute("CREATE TABLE attempts(run_id,score)")
            db.executemany("INSERT INTO attempts VALUES (?,?)",[("a",.1),("a",.5),("b",-.5)])
        before = digest(path)
        dest = self.root/"copy.sqlite3"
        self.assertEqual(prepare_r3._copy_scores(path,dest),3)
        with closing(sqlite3.connect(dest)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM attempts").fetchone(),(3,))
            self.assertEqual(db.execute("SELECT uid FROM r3_imports ORDER BY uid").fetchall(),[("a",),("b",)])
        self.assertEqual(digest(path),before)
        with self.assertRaises(FileExistsError):
            prepare_r3._copy_scores(path,dest)

"""Offline R3 layer tests, always using a fresh temporary player profile."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import (action_store, action_validation, credit_timing, encounter_training, encounters,
               exploration_memory as ledger, group_credit, motion_memory, motion_policy as policy,
               release_memory as release, specialist_control, specialist_guard, test_action_groups as parts)
from .exploration_learning import empty_totals, probabilities
from .test_peril_memory import trial
from .test_recording import shot
from .test_specialist_guard import package


class SourceSpecialists(unittest.TestCase):
    def setUp(self):
        self.outputs = Path(self.enterContext(TemporaryDirectory())).resolve() / "outputs"
        self.enterContext(patch.object(encounters, "ROOT", self.outputs))
        self.enterContext(patch.object(release, "BASE", None))
        self.metrics = dict(references=20, matched=12, unmatched_per_min=4.)
        self.sealed = package(metrics=self.metrics, cutoff=.69)
        self.enterContext(patch.object(release, "EMMA_SHA", sha256(self.sealed).hexdigest()))
        self.args = ("emma", "front", None)

    def current(self):
        return specialist_control.select(*self.args)

    def exercise(self, base):
        base.parent.mkdir(parents=True)
        base.write_bytes(self.sealed)
        target = specialist_guard.location(*self.args)
        self.assertNotEqual(base, target)
        self.assertIn("已校准", specialist_guard.readiness(*self.args))
        self.assertEqual(self.current()["model"], release.EMMA_SHA)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(package(calibrated=False))
        self.assertEqual(self.current()["model"], release.EMMA_SHA)
        self.assertIn("只评分", specialist_guard.readiness(*self.args))
        self.assertEqual(specialist_guard.location(*self.args), target)
        target.write_bytes(package(metrics=self.metrics, cutoff=.74))
        self.assertEqual(self.current()["cutoff"], .74)
        self.assertEqual(base.read_bytes(), self.sealed)
        for args in [("emma","front",1.), ("emma","unknown",None), ("monk","front",None)]:
            self.assertIsNone(specialist_control.choose(*args, "specialist")[0])

    def test_source_copy_is_never_a_training_destination(self):
        base = self.outputs / release.SOURCE_EMMA
        self.exercise(base)
        with self.assertRaises(ValueError):
            encounters.check_destination("emma", base)
        specialist_guard.location(*self.args).write_bytes(package(calibrated=False))
        base.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "损坏"):
            self.current()

    def test_upgrading_v1_does_not_replace_original_or_misidentify_a_personal_model(self):
        old = self.outputs.parent / release.EMMA_ARCHIVE
        self.exercise(old)
        self.assertEqual(old.read_bytes(), self.sealed)
        # If only the user's old personal model exists, it stays at the old path.
        specialist_guard.location(*self.args).unlink()
        old.write_bytes(package(metrics=self.metrics, cutoff=.73))
        self.assertEqual(specialist_guard.location(*self.args), old)
        self.assertEqual(self.current()["cutoff"], .73)
        self.assertIsNone(release.expert(*self.args))


class Layers(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(encounters, "ROOT", self.scratch / "player"))
        self.enterContext(patch.object(release, "BASE", self.scratch / "frozen"))

    def test_separate_data_root_and_paths(self):
        self.assertIsNone(release.source(self.scratch / "exploration.sqlite3"))
        for boss in release.SEEDED:
            self.assertEqual(release.source(encounters.bank(boss) / "exploration.sqlite3"), boss)
        self.assertIsNone(release.source(encounters.bank("owl") / "exploration.sqlite3"))
        with patch.dict(os.environ, AIFORSEKIRO_DATA=str(self.scratch / "中文 玩家")):
            self.assertEqual(release.data_root(), self.scratch / "中文 玩家")
        for path in ("relative", str(release.BASE / "my-data"), str(release.APP / "user")):
            with self.subTest(path=path), patch.dict(os.environ, AIFORSEKIRO_DATA=path), self.assertRaises(ValueError):
                release.data_root()
        with self.assertRaises(ValueError):
            ledger._commit(release.BASE / "exploration.sqlite3", [], "verified_live")
        self.assertFalse(release.BASE.exists())

    def test_reject_corrupt_manifest_or_models(self):
        (release.BASE / "experience").mkdir(parents=True)
        (release.BASE / "experience/manifest.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            release.summary("emma")
        self.assertIsNone(release.summary("owl"))
        with self.assertRaises(FileNotFoundError):
            release.expert("emma", "front", None)
        for boss, marker, speed in (("emma", "front", 1.), ("monk", "front", None), ("emma", "unknown", None)):
            self.assertIsNone(release.expert(boss, marker, speed))

    def test_merge_sufficient_statistics_once_and_keep_selection_order(self):
        a, b = empty_totals(), empty_totals()
        a["near"]["attack"] = [100, 30.]
        a["near"]["wait"] = [13, -1.]
        b["near"]["attack"] = [1, -1.]
        c = release.add_pools(deepcopy(a), b)
        self.assertEqual(c["near"]["attack"], [101, 29.])
        self.assertEqual(c["near"]["wait"], [13, -1.])
        self.assertEqual(list(c["near"]), list(a["near"]))
        self.assertLess(probabilities(c)["near"]["attack"], probabilities(a)["near"]["attack"])
        b["near"]["wait"] = [-1, 0.]
        with self.assertRaises(ValueError):
            release.add_pools(a, b)

    def test_peril_base_is_applied_once_and_mismatches_rollback(self):
        path = encounters.bank("genichiro") / "exploration.sqlite3"
        seed = trial().perils
        now = trial("jump", injury=False)
        now.finish()
        new = deepcopy(now.rows)
        new[0]["run_id"] = "personal"
        with patch.object(release, "perils", side_effect=lambda b: deepcopy(dict(seed))), \
                patch.object(release, "manifest", return_value={"files": {"genichiro/perils.json": "fixed"}}), \
                patch.object(release, "check_new_runs"):
            self.assertEqual(ledger.load_perils(path), seed)
            self.assertEqual(ledger._commit(path, new, "verified_live")["added"], 1)
            self.assertEqual(ledger._commit(path, new, "verified_live")["added"], 0)
            scores = ledger.load_perils(path)["P001"]["scores"]
            self.assertEqual((scores["step"]["count"], scores["jump"]["count"]), (1, 1))
            self.assertEqual(seed["P001"]["scores"]["jump"]["count"], 0)
            wrong = dict(new[0], frame=130, move_id="P999")
            with self.assertRaises(ValueError):
                ledger._commit(path, [wrong], "verified_live")
            self.assertEqual(ledger.load_perils(path)["P001"]["scores"], scores)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE r3_base SET perils='different'")
            with self.assertRaises(ValueError):
                ledger.load_perils(path)

    def test_personal_specialist_must_be_calibrated_before_replacing_r3(self):
        loc = specialist_guard.location("emma", "front", None)
        loc.parent.mkdir(parents=True)
        metrics = dict(references=20, matched=12, unmatched_per_min=4.)
        sealed = package(metrics=metrics, cutoff=.69)
        with patch.object(release, "expert", return_value=sealed):
            def current():
                return specialist_control.choose("emma", "front", None, "specialist")[0]
            self.assertEqual(current()["cutoff"], .69)
            loc.write_bytes(package(calibrated=False))
            self.assertEqual(current()["cutoff"], .69)
            loc.write_bytes(package(metrics=metrics))
            self.assertEqual(current()["cutoff"], .7)
            self.assertIsNone(specialist_control.choose("emma", "front", None, "shared")[0])
            loc.write_bytes(b"bad")
            with self.assertRaises(specialist_guard.LOAD_ERRORS):
                current()

    def test_secondary_recognition_uses_same_windows_only_on_abstention(self):
        a = policy.MotionCue(None)
        b = a.foundation = policy.MotionCue(None)
        a.recent.extend([(k, k, np.array([k]), True) for k in (1, 2)])
        with patch.object(a, "_recognize", side_effect=[{"label": "A001"}, None]) as first, \
                patch.object(b, "_recognize", return_value={"label": "B001"}) as other:
            self.assertEqual(a.recognize()["label"], "A001")
            other.assert_not_called()
            self.assertEqual(a.recognize()["label"], "B001")
            self.assertIs(first.call_args.args[0], other.call_args.args[0])
            self.assertIs(a.recent, b.recent)
        a.reset()
        self.assertIsNone(a.recognize())

    def test_cross_layer_source_collision_and_future_sources_rejected(self):
        def ref(uid, label):
            return dict(run_id=uid, frame=2, label=label, phase=1, context="near", action="attack", reward=.5)
        snap = dict(pooled=empty_totals(), runs=["local"], labels={"001": "A001"},
                    references=[ref("local", "A001")], stages=dict(labels={"001": "A001"}, foundation=dict(
                        labels={"001": "B001"}, stages=dict(labels={"001": "B001"}))),
                    foundation=dict(runs=["sealed"], references=[ref("sealed", "B001")]))
        verified = group_credit.restore_books(deepcopy(snap), "fresh")
        self.assertEqual(set(verified["totals"]["near"]), {"A001", "B001"})
        with self.assertRaises(ValueError):
            group_credit.restore_books(deepcopy(snap), "sealed")
        snap["foundation"]["references"].append(ref("local", "B001"))
        with self.assertRaises(ValueError):
            group_credit.restore_books(deepcopy(snap), "fresh")


@unittest.skipUnless(os.environ.get("AIFORSEKIRO_TEST_BASE"), "requires the R3 numeric release")
class SealedIntegration(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(self.enterContext(TemporaryDirectory(prefix="R3 玩家 "))).resolve()
        self.enterContext(patch.object(encounters, "ROOT", self.scratch / "one"))
        self.enterContext(patch.object(release, "BASE", Path(os.environ["AIFORSEKIRO_TEST_BASE"]).resolve()))
        self.boss = "emma"
        self.target = encounters.PRIMARY[self.boss]
        self.folder = encounters.bank(self.boss)
        self.catalog = self.folder / "motions.sqlite3"
        self.scores = self.folder / "exploration.sqlite3"

    def view(self):
        return ledger.motion_snapshot(self.scores, self.catalog, target=self.target)

    def test_every_policy_is_reproduced_without_installing_original_sqlite(self):
        for boss in release.SEEDED:
            folder = encounters.bank(boss)
            self.assertEqual(encounter_training.inspect(boss, verify_model=True), (0, True))
            snap = ledger.motion_snapshot(folder / "exploration.sqlite3", folder / "motions.sqlite3",
                                          target=encounters.PRIMARY[boss])
            stats = release.summary(boss)
            self.assertEqual(probabilities(snap["pooled"])["near"]["attack"], stats["near_attack_probability"])
            self.assertEqual(snap["references"], stats["references"])
            self.assertTrue(all(v.startswith("B") for v in snap["labels"].values()))
        self.assertEqual(encounter_training.inspect("owl"), (0, False))
        self.assertFalse(encounters.ROOT.exists())

    def test_replay_two_distinct_players_and_duplicate_rows(self):
        first = self.view()
        original = json.loads(first["snapshot"])
        row = dict(run_id="player-first", frame=10, episode=1, segment=1, context="near",
                   action="attack", reward=-1., exclusion=None, target_id=self.target)
        with self.assertRaises(ValueError):
            ledger._commit(self.scores, [dict(row, run_id=original["runs"][0])], "verified_live")
        self.assertFalse(self.folder.exists())
        with self.assertRaises(ValueError):
            ledger.motion_snapshot(self.scores, self.catalog, target=encounters.MONK)
        self.assertEqual(ledger._commit(self.scores, [row], "verified_live")["added"], 1)
        self.assertEqual(ledger._commit(self.scores, [row], "verified_live")["added"], 0)
        later = self.view()
        n, total = first["pooled"]["near"]["attack"]
        self.assertEqual(later["pooled"]["near"]["attack"], [n + 1, round(total - 1., 6)])
        with patch.object(encounters, "ROOT", self.scratch / "two"):
            self.assertEqual(encounter_training.inspect("emma"), (0, True))
            fresh = encounters.bank("emma")
            other = ledger.motion_snapshot(fresh / self.scores.name, fresh / self.catalog.name, target=self.target)
            self.assertEqual(other["snapshot"], first["snapshot"])
            self.assertFalse(fresh.exists())
        self.assertEqual(self.view()["snapshot"], later["snapshot"])

    def test_both_teachers_personal_refit_and_archived_opening(self):
        # Use a numerical seed to exercise the real matcher. All player trials here are synthetic.
        before = self.view()
        teacher = release.teachers("emma")[self.target]
        window = teacher[1][0]
        phase = 1
        label = before["stages"]["labels"]["001"]
        prepared = {}
        for uid in ("player-one", "player-two"):
            root = self.scratch / uid
            (root / "teacher").mkdir(parents=True)
            intervals = [parts.item(uid, k, target=self.target) for k in (0, 1)]
            for fragment in intervals:
                fragment.window = window
            motion_memory.remember(self.catalog, uid, parts.raw(intervals), source=root,
                                   context={"mode": "recorded"}, grouping=(action_store.companion(self.catalog), intervals))
            frames = [dict(shot(k, k*20), run_id=uid, target_id=self.target) for k in range(60)]
            (root / "teacher/frames.jsonl").write_text("".join(json.dumps(v) + "\n" for v in frames), encoding="utf8")
            prepared[uid] = root / "student.npz"
            from .motion_student import CHANNELS
            x = np.zeros((60, CHANNELS), np.float32)
            x[:20, 2] = x[30:50, 2] = 1.
            np.savez(prepared[uid], uid=uid, indices=np.arange(60), rows=x, valid=np.ones(60, bool),
                     resets=np.zeros(60, bool))
            row = dict(run_id=uid, frame=8, episode=1, segment=1, context="near", action="attack", reward=.5,
                       target_id=self.target, exclusion=None, attribution=credit_timing.VERSION,
                       strategy=dict(model=before["model"], cue=dict(label=label, phase=phase)))
            conflict = dict(row, frame=9, strategy=dict(model=before["model"], cue=dict(label=label, phase=999)))
            ledger._commit(self.scores, [row, conflict], "verified_live")
        self.assertEqual(self.view()["references"], before["references"] + 2)
        location = self.catalog.with_suffix(".action-check-00000002")
        action_validation.build(self.catalog, location, workers=1, prepared=prepared)
        self.assertEqual(encounter_training.inspect("emma", verify_model=True), (2, True))
        snap = self.view()
        self.assertEqual(snap["references"], before["references"] + 2)
        self.assertEqual(snap["pooled"], before["pooled"])
        self.assertEqual(snap["labels"]["001"], "A001")
        self.assertEqual(snap["stages"]["foundation"]["labels"]["001"], "B001")
        recorded = self.scratch / "recorded"
        recorded.mkdir()
        for file, name in ((policy.MODEL_FILE, "data"), (policy.PHASE_FILE, "phase_data"),
                           (policy.BASE_MODEL_FILE, "base_data"), (policy.BASE_PHASE_FILE, "base_phases"),
                           (policy.SNAPSHOT_FILE, "snapshot")):
            (recorded / file).write_bytes(snap[name])
        checksum = sha256(snap["snapshot"]).hexdigest()
        with patch.object(release, "BASE", None):
            saved = group_credit.restore(recorded, checksum, snap["model"], "new")
            for key in ("totals", "phase_scores", "pooled"):
                self.assertEqual(saved[key], snap[key])
            cue = policy.open_model(recorded / policy.MODEL_FILE, saved["model"], "new", labels=saved["labels"],
                                    target=self.target, stages=saved["stages"])
            self.assertIsNotNone(cue.foundation)
            (recorded / policy.BASE_MODEL_FILE).write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                policy.open_model(recorded / policy.MODEL_FILE, saved["model"], "new", labels=saved["labels"],
                                  target=self.target, stages=saved["stages"])

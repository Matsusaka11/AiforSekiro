"""Cross-encounter motion learning without game input or human action labels."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import encounters
from .action_group_features import EXTRA, Fragment, SHAPE, fragments, observe
from .action_groups import combine, distances, intervals, learn, recognize, reverse
from .action_review import inventory
from .action_store import attach, companion, process
from .motion_discovery import Motion, PHASES, discover
from .motion_features import WIDTH
from .motion_memory import remember
from .test_motion_discovery import movements
from .test_recording import shot, state
from .weapon_geometry import Geometry
from .recording import online_pairs


def signal(channel=0):
    x = np.zeros(SHAPE, np.float32)
    t = np.linspace(-1., 1., len(x))
    x[:, channel] = np.tanh(6*t)
    x[:, 2] = np.sin(4*t)
    return x


def item(run, i, *, episode=1, target=1, channel=0, stride=1500):
    t = i*stride
    row = dict(run_id=run, episode=episode, segment=1, block=1, target_id=target,
               start=30*i, peak=30*i+10, end=30*i+20,
               start_ns=t*10**6, peak_ns=(t+150)*10**6, end_ns=(t+300)*10**6)
    return Fragment(row, signal(channel))


def raw(parts):
    return [Motion(dict(x.info, usable=x.window is not None),
                   np.ones((PHASES, WIDTH), dtype=np.float32)) for x in parts]


class ObservationTests(unittest.TestCase):
    def test_marker_shape_and_velocity_have_no_access_to_future_or_feedback(self):
        f = shot(1, 32)
        states = [state(1, 10, 3.2), state(2, 30, 3), state(3, 50, 1)]
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[120:280, 455:460] = (180, 10, 240)

        def analyze(samples):
            _, recent = next(online_pairs([f], samples))
            row = Geometry().observe(f, frame, recent)
            row["visual"] = {"lock": (480, 210)}
            out = np.full(EXTRA, np.nan, np.float32)
            observe(out, f, frame, row, recent)
            return out
        other = [dict(s, wolf_hp=0, enemy_hp=0, enemy_posture=None,
                      enemy_velocity=[999]*3) for s in states[:2]]
        x = analyze(states)
        np.testing.assert_equal(x, analyze(other))
        self.assertAlmostEqual(x[0], 10.)
        self.assertEqual(x[3], 210.)
        self.assertGreater(x[4], 0.)
        self.assertAlmostEqual(float(x[5:] @ x[5:]), 1., places=5)

    def test_context_stops_at_break_even_when_blending(self):
        for reason in ("episode", "target_id", "segment", "track_start_ns", "gap", "invalid"):
            f, x, ok = movements()
            m = list(discover(f, x, ok))[0]
            # The R3 template ends at the recovery, not peak + 520 ms.
            cut = m.info["end"]-4
            self.assertGreater(cut,m.info["peak"])
            if reason == "invalid":
                ok[cut] = False
            else:
                for stamp in f[cut:]:
                    if reason == "gap":
                        stamp["source_ns"] += 100_000_000
                    else:
                        stamp[reason] += 1
            e = np.zeros((len(x), EXTRA), np.float32)
            a, = fragments(f, x, ok, e, [m])
            x[cut:] = 77.
            e[cut:] = -100.
            b, = fragments(f, x, ok, e, [m])
            self.assertIsNotNone(a.window, reason)
            np.testing.assert_equal(a.window, b.window, err_msg=reason)
            self.assertFalse(a.window[-1].any())

    def test_no_visible_weapon_or_body_means_no_template(self):
        f, x, ok = movements()
        m = list(discover(f, x, ok))[0]
        e = np.zeros((len(x), EXTRA), np.float32)
        for column in (0, 10):
            missing = x.copy()
            missing[:, column] = np.nan
            self.assertIsNone(fragments(f, missing, ok, e, [m])[0].window)
        with self.assertRaises(ValueError):
            fragments(f, x, ok, e[:-1], [m])


class GroupTests(unittest.TestCase):
    def test_direction_jitter_ambiguity_and_symmetric_distance(self):
        x, y = signal(0), signal(1)
        v = np.stack([x, np.roll(x, 3, axis=0), y])
        v[:, :, 5] = .12
        bank = {8:np.stack([x]*4), 9:np.stack([y]*4)}
        normal, opposite, _ = recognize(v, bank)
        self.assertEqual(normal.tolist(), [8, 8, 9])
        self.assertFalse(opposite.any())
        self.assertFalse(recognize(v[:1], {8:bank[8], 9:bank[8]})[0].any())
        d = distances(v, v)
        np.testing.assert_allclose(d, d.T, atol=.001)
        np.testing.assert_allclose(d, distances(reverse(v), reverse(v)), atol=.001)
        np.testing.assert_equal(reverse(reverse(v)), v)

    def test_one_repeated_view_or_one_round_cannot_create_a_group(self):
        def create(parts):
            return learn(np.stack([x.window for x in parts]), [x.info for x in parts], {}, 1)
        self.assertFalse(create([item("one", i) for i in range(8)]).seeds)
        self.assertFalse(create([item(str(i%2), i, stride=100) for i in range(8)]).seeds)
        parts = [item("one", i, episode=1+i//2) for i in range(4)]
        self.assertFalse(create(parts[:3]).seeds)
        self.assertEqual(create(parts).labels.tolist(), [1]*4)
        parts[-1].info["target_id"] += 1
        with self.assertRaises(ValueError):
            create(parts)

    def test_complete_linkage_order_and_breaks(self):
        def pair(run, a, b, gap=500, break_track=False):
            x, y = item(run, 0), item(run, 1, stride=gap)
            if break_track:
                y.info["block"] += 1
            return [(x.info, a), (y.info, b)]
        pairs = sum((pair(str(i), 1, 2) for i in range(4)), [])
        mapping, aliases, links = combine(pairs, {1:3, 2:7}, 10)
        self.assertEqual(mapping, {1:3, 2:3})
        self.assertEqual(aliases, {7:3})
        self.assertEqual(links[0]["delay_ms"], 500)
        other = sum((pair("B"+str(i), 2, 3) for i in range(4)), [])
        mapping, _, links = combine(pairs+other, {1:None, 2:None, 3:None}, 1)
        self.assertEqual(len(links), 2)
        self.assertNotEqual(mapping[1], mapping[3])
        for blocked in (sum((pair(str(i), 1, 2, break_track=True) for i in range(5)), []),
                        sum((pair(str(i), 1, 2, 500+700*i) for i in range(5)), []),
                        sum((pair(str(i), 1+i%2, 2-i%2) for i in range(6)), [])):
            mapping, _, _ = combine(blocked, {1:None, 2:None}, 1)
            self.assertNotEqual(mapping[1], mapping[2])

    def test_intervals_preserve_parts_without_filling_unknowns(self):
        def entry(i, phase):
            x = item("run", i, stride=500)
            x.info["action"] = dict(phase_after=phase, action_after="A001" if phase else None,
                                    action_before=None, block=1)
            return x.info
        rows = [entry(i, p) for i, p in enumerate([1, 2, 1, 2, None, 1, 2, 1, 2])]
        links = [dict(left=1, right=2, delay_ms=500)]
        rows[6]["action"]["block"] = 2
        rows[8]["peak_ns"] += 300_000_000
        spans = intervals(rows, links)
        self.assertEqual([len(s["parts"]) for s in spans], [2, 2, 1, 1, 1, 1])
        self.assertEqual((spans[0]["start"], spans[0]["end"]), (0, 50))
        self.assertTrue(all(s["start"] != rows[4]["start"] for s in spans))

    def test_no_limit_of_thirty(self):
        mapping, _, _ = combine([], {i:None for i in range(1, 42)}, 1)
        self.assertEqual(len(set(mapping.values())), 41)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.home/"motions.sqlite3"
        self.group = companion(self.path)

    def save(self, uid, parts, **opts):
        return remember(self.path, uid, raw(parts), source=self.home/uid, context={},
                        controls=True, grouping=(self.group, parts), **opts)

    def test_forward_only_history_frozen_and_target_isolation(self):
        first = [item("one", i) for i in range(2)]
        self.save("one", first)
        second = [item("two", i) for i in range(2)]
        created, s = self.save("two", second, evidence={0:{"score":-90}})
        self.assertEqual(s["action_groups"]["new_ids"], ["A001"])
        self.assertEqual(s["new_ids"], [])
        self.assertTrue(all(not x["action"]["action_before"] for x in created))
        self.assertTrue(all(x["action"]["action_after"] == "A001" for x in created))
        third = [item("three", 0), item("three", 1, target=2), item("three", 2)]
        third[-1].window = None
        snapshot = [p.read_bytes() for p in (self.path, self.group)]
        fixed, fs = self.save("three", third, frozen=True)
        self.assertEqual(snapshot, [p.read_bytes() for p in (self.path, self.group)])
        self.assertEqual([x["action"]["action_before"] for x in fixed], ["A001", None, None])
        self.assertEqual(fs["action_groups"]["reversed_matches"], 0)
        saved, _ = self.save("three", third)
        self.assertEqual([x["action"] for x in fixed], [x["action"] for x in saved])
        with closing(sqlite3.connect(self.group)) as db:
            rows = list(db.execute("SELECT phase,founder,decision FROM samples WHERE uid='one'"))
            self.assertTrue(all(p == 1 and f == 1 and '"action_before":null' in d for p,f,d in rows))
            self.assertEqual(db.execute("SELECT sum(founder) FROM samples").fetchone()[0], 4)
        with self.assertRaisesRegex(ValueError, "已入库"):
            self.save("three", third, frozen=True)

    def test_legacy_templates_unchanged_and_failure_rolls_back_both_stores(self):
        obs = [item("old", i) for i in range(2)]
        remember(self.path, "old", raw(obs), source=self.home, context={})
        self.save("fresh", [item("fresh", i) for i in range(2)])
        with closing(sqlite3.connect(self.path)) as db:
            seeds = list(db.execute("SELECT run_id,start,label,trace FROM motions WHERE seed=1"))
        self.assertEqual(len(seeds), 2)
        new = [item("bad", i) for i in range(2)]
        parsed = raw(new)
        parsed[-1].trace = parsed[-1].trace[:-1]
        with self.assertRaisesRegex(ValueError, "候选片段"):
            remember(self.path, "bad", parsed, source=self.home, context={}, grouping=(self.group, new))
        with closing(sqlite3.connect(self.group)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM sessions").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT count(*) FROM phases").fetchone()[0], 0)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertFalse(db.execute("SELECT 1 FROM runs WHERE run_id='bad'").fetchall())
            self.assertEqual(seeds, list(db.execute("SELECT run_id,start,label,trace FROM motions WHERE seed=1")))
        good, stats = self.save("bad", new)
        self.assertEqual(stats["classes_before"], stats["classes_after"])
        self.assertEqual(good[0]["action"]["action_after"], "A001")

    def test_incompatible_snapshots_and_duplicate_runs_block_updates(self):
        self.save("base", [item("base", 0)])
        with closing(sqlite3.connect(":memory:", uri=True)) as db:
            db.execute("BEGIN")
            attach(db, self.group, frozen=True)
            for uid, mode in [("base", "recorded"), ("other", "replay")]:
                with self.assertRaises(ValueError):
                    process(db, uid, [], source=self.home, mode=mode, frozen=True)
        with self.assertRaisesRegex(ValueError, "路径冲突"):
            remember(self.path, "x", [], source=self.home, context={}, grouping=(self.path, []))
        with closing(sqlite3.connect(self.group)) as db:
            db.execute("PRAGMA user_version=9999")
        with self.assertRaisesRegex(ValueError, "版本不兼容"):
            self.save("new", [])

    def test_read_only_check_rejects_missing_or_wrong_samples(self):
        from .action_store import verify
        self.save("a", [item("a", i) for i in range(2)])
        self.save("b", [item("b", i) for i in range(2)])
        snap = [p.read_bytes() for p in (self.path, self.group)]
        self.assertEqual(verify(self.path), {"runs":2, "phases":1, "groups":1})
        self.assertEqual(snap, [p.read_bytes() for p in (self.path, self.group)])
        with closing(sqlite3.connect(self.group)) as db:
            db.execute("UPDATE samples SET target=999 WHERE serial=1")
            db.commit()
        with self.assertRaisesRegex(ValueError, "对象不一致"):
            verify(self.path)

    def test_posthoc_inventory_uses_distinct_rounds_without_changing_groups(self):
        self.save("a", [item("a", i) for i in range(2)],
                  evidence={0:{"changes":[{}, {}]}, 30:{"changes":[{}]}})
        _, formed = self.save("b", [item("b", i) for i in range(2)])
        info = formed["action_groups"]["inventory"]
        self.assertEqual((info["once"], info["repeated"]), (1, 0))
        self.assertEqual(info["profiles"]["A001"]["changes"], 3)
        self.assertEqual(info["profiles"]["A001"]["runs"], 2)
        third = [item("c", 0)]
        events = {0:{"changes":[{}]}}
        fixed, before = self.save("c", third, frozen=True, evidence=events)
        trained, after = self.save("c", third, evidence=events)
        self.assertEqual(fixed[0]["action"], trained[0]["action"])
        self.assertEqual(before["action_groups"]["inventory"]["repeated"], 0)
        self.assertEqual(after["action_groups"]["inventory"]["repeated"], 1)

    def test_candidate_identity_and_training_reuse(self):
        import json
        from hashlib import sha256
        from unittest.mock import patch
        from types import SimpleNamespace
        from .action_validation import _fingerprint, _weights, load_check
        self.save("a", [item("a", i) for i in range(2)])
        self.save("b", [item("b", i) for i in range(2)])
        with closing(sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            attach(db,self.group,frozen=True)
            signature = _fingerprint(db,1)
        meta = dict(runs=["a","b"],identity=signature,mapping={"1":1})
        models = {}
        for kind in ("phases","groups"):
            buf = kind.encode()
            (self.home/(kind+".npz")).write_bytes(buf)
            meta[kind+"_sha256"] = sha256(buf).hexdigest()
            models[kind] = SimpleNamespace(classes=[0,1],
                meta={"catalog":_weights(kind,meta), "runs":meta["runs"]})
        (self.home/"manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        with patch("enemy_vision.action_validation.MotionStudent",side_effect=lambda p:models[p.stem]):
            with self.assertRaisesRegex(ValueError,"参与"):
                load_check(self.path,self.home,"a")
            _, mapped, _ = load_check(self.path,self.home,"unseen")
            self.assertEqual(mapped["phases"],{"001":"001"})
            self.save("c",[item("c",0)])
            load_check(self.path,self.home,"unseen")
            (self.home/"groups.npz").write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError,"权重"):
                load_check(self.path,self.home,"unseen")

    def test_choice_agreement_requires_right_phase_and_opening_id(self):
        from .action_validation import _cue_results
        labels = {"groups":{"004":"002"},"phases":{"001":"002","002":"002"}}
        rows = [dict(start=100,end=120,action=dict(action_before="A002",phase_before=2,
                      action_after="A003",phase_after=1))]
        points = [dict(frame=i,answers=dict(groups={"label":"004"},
                      phases=dict(label=p,frame=i,first_frame=i-1,source_ns=i,score=.8,margin=.6)))
                  for i,p in [(100,"001"),(119,"002"),(120,"002")]]
        points.append(dict(frame=121,answers=dict(groups=None,phases=None)))
        totals, result = _cue_results(points,rows,labels)
        self.assertEqual(totals["phases"],dict(identified=3,agree=2,phase_agree=1,
                                               disagree=0,unknown=1,silent=1))
        self.assertEqual(result[0]["teacher"],"A002")
        self.assertIsNone(result[2]["teacher"])
        self.assertEqual(totals["groups"]["agree"],2)
        self.assertEqual(totals["combined"]["agree"],2)
        self.assertEqual(totals["combined"]["phase_agree"],1)
        points[0]["recorded"] = None
        points[1]["answers"]["groups"] = None
        points[2]["answers"]["groups"] = {"label":"005"}
        labels["groups"]["005"] = "003"
        totals, result = _cue_results(points,rows,labels)
        self.assertEqual(totals["combined"]["mismatches"],1)
        self.assertEqual(result[1]["combined"],"A002")
        self.assertIsNone(result[2]["combined"])

    def test_choice_replay_uses_the_confirmed_opponent_for_every_model(self):
        from .action_validation import ChoiceReplay
        models = {"groups":object(), "phases":object()}
        for boss, target in encounters.PRIMARY.items():
            with self.subTest(boss=boss):
                replay = ChoiceReplay(models, [], [], target=target)
                self.assertEqual({cue.target for cue in replay.cues.values()}, {target})
        with self.assertRaises(TypeError):
            ChoiceReplay(models, [], [])

    def test_only_ordinary_strategic_choices_are_scored(self):
        from .action_validation import ChoiceReplay
        plans = [dict(kind="plan",frame=i,context=c,choice="wait",strategy={})
                 for i,c in enumerate(("approach","escape","peril_far","peril_close",
                                        "near","pressure","after_deflect","after_mikiri"))]
        plans.extend([dict(kind="plan",frame=9,context="near",choice="attack"),
                      dict(kind="plan",frame=10,context="near",choice=None,strategy={})])
        self.assertEqual(set(ChoiceReplay({}, [], plans, target=encounters.GENICHIRO).plan), {4,5,6,7})

    def test_skipped_candidate_does_not_hide_teacher_gallery(self):
        from .action_gallery import _students
        from .action_validation import ChoiceReplay
        self.assertEqual(_students(None),"")
        self.assertIn("&lt;bad&gt;",_students(dict(skipped="<bad>")))
        replay = ChoiceReplay({},[],[dict(kind="plan",choice="wait",frame=1,
                                         context="near",strategy={})], target=encounters.GENICHIRO)
        replay.observe({"frame":1},None,[])
        self.assertIsNotNone(replay.error)
        self.assertEqual(replay.samples,[])

    def test_inventory_flags_weakened_links_without_renumbering(self):
        samples = [("A001", 1, "a", 1, 0), ("A001", 2, "a", 2, 0), ("A002", 3, "b", 1, 1)]
        self.assertEqual(inventory(samples, [])["review"], ["A001"])
        self.assertEqual(inventory(samples, [{"left":1, "right":2}])["review"], [])
        self.assertEqual(inventory(samples)["no_change"], 1)
        self.assertIsNone(inventory(samples)["profiles"]["A001"]["pair_support"])


if __name__ == "__main__":
    unittest.main()

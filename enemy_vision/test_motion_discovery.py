"""Motion discovery tests without game files, labels, key presses or outcome data."""

from copy import deepcopy
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .motion_discovery import discover, distances
from .motion_features import WIDTH
from .motion_memory import MATCH, remember
from .motion_sequences import sequences, snapshot
from .test_recording import shot


def movements(run="demo"):
    """Two alternating paths with identical rotation and slightly shifted peaks."""
    count = 250
    x = np.zeros((count, WIDTH), dtype=np.float32)
    x[:, [2, 4, 5, 10]] = 1.
    time = np.arange(count)*20.
    for k, middle in enumerate((800, 2050, 3300, 4450)):
        phase = (np.pi*np.clip((time-(middle-180))/360, 0, 1)).astype(np.float32)
        x[:, k % 2] += np.sin(phase)*1.5
        x[:, 2] -= np.sin(phase)**2*1.6
        x[:, 3] += np.sin(2*phase)
    frames = [dict(shot(i, 30+20*i), run_id=run) for i in range(count)]
    return frames, x, np.ones(count, bool)


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.db = self.root/"motion.sqlite3"

    def save(self, run_id, items, **options):
        return remember(self.db, run_id, items, source=self.root/run_id, context={}, **options)

    def test_find_horizontal_and_vertical_despite_same_angle_and_timing_jitter(self):
        motions = list(discover(*movements()))
        self.assertEqual(len(motions), 4)
        for m, center in zip(motions, (40, 102, 165, 222), strict=True):
            self.assertLess(m.info["start"], center)
            self.assertLess(center, m.info["end"])
            self.assertTrue(m.info["usable"])
        for i, m in enumerate(motions):
            same, other = distances(m, [motions[(i+2)%4], motions[i^1]])
            self.assertLess(same, MATCH)
            self.assertGreater(other, MATCH)
        self.assertTrue(all(a.info["end"] <= b.info["start"] for a,b in zip(motions, motions[1:])))

    def test_silence_and_breaks_do_not_create_fake_motion(self):
        frames, x, valid = movements()
        self.assertEqual(list(discover(frames, np.zeros_like(x), valid)), [])
        valid[42] = False
        for f in frames[103:]:
            f["segment"] = 2
        for f in frames[165:]:
            f["source_ns"] += 500_000_000
        pieces = list(discover(frames, x, valid))
        self.assertTrue(pieces)
        for item in pieces:
            for cut in (42, 103, 165):
                self.assertFalse(item.info["start"] < cut < item.info["end"])
        with self.assertRaises(ValueError):
            list(discover(frames[::-1], x, valid))

    def test_recognize_before_update_promote_later_and_keep_old_unknowns(self):
        first = list(discover(*movements("one")))
        rows, stats = self.save("one", first)
        self.assertEqual([r["known_before"] for r in rows], [None]*4)
        self.assertEqual([r["new_id"] for r in rows], [None, None, "001", "002"])
        self.assertEqual([r["group_after_session"] for r in rows], ["001", "002"]*2)
        self.assertEqual(stats["classes_after"], 2)
        second = list(discover(*movements("two")))
        snapshot = self.db.read_bytes()
        test, fixed = self.save("two", second, frozen=True, controls=True)
        self.assertEqual(snapshot, self.db.read_bytes())
        self.assertEqual([r["known_before"] for r in test], ["001","002"]*2)
        self.assertEqual(fixed["from_previous_runs"], 4)
        self.assertEqual(fixed["frozen_control"]["matches"], 4)
        learned, summary = self.save("two", second, evidence={second[0].info["start"]:{"score":99}})
        self.assertEqual([r["known_before"] for r in learned], [r["known_before"] for r in test])
        self.assertEqual(summary["classes_after"], 2)
        for frozen in [True,False]:
            with self.assertRaisesRegex(ValueError, "已入库"):
                self.save("one", first, frozen=frozen)
        with self.assertRaisesRegex(ValueError, "不同的动作库"):
            remember(self.db, "replayed", [], source="virtual", context={"mode":"replay"})

    def test_cross_run_promotion_and_missing_or_other_enemies_stay_unknown(self):
        first = list(discover(*movements("first")))
        self.save("first", first[:1])
        new = list(discover(*movements("second")))
        new[1].info["usable"] = False
        new[2].info["target_id"] += 1
        before, _ = self.save("second", new, frozen=True)
        self.assertTrue(all(row["known_before"] is None for row in before))
        after, _ = self.save("second", new)
        self.assertEqual([r["status"] for r in after], ["promoted", "low_visibility", "pending", "pending"])
        self.assertEqual(after[0]["nearest"]["run_id"], "first")
        with sqlite3.connect(self.db) as db:
            record = db.execute("SELECT label,status FROM motions WHERE run_id='first'").fetchone()
        db.close()
        self.assertEqual(record, (1, "pending"))

    def test_no_partial_run_after_failure(self):
        self.save("base", [])
        ms = list(discover(*movements("bad")))
        broken = deepcopy(ms[0])
        with self.assertRaises(ValueError):
            self.save("bad", [ms[0], broken])
        ok, _ = self.save("bad", ms)
        self.assertEqual(ok[0]["status"], "pending")

    def test_weak_matching_rejects_ambiguous_classes(self):
        from .motion_memory import _decide
        a = list(discover(*movements()))[0]
        item = deepcopy(a)
        item.info["run_id"] = "other"
        status, label, _, _ = _decide(item, {1:[a,a], 2:[a,a]}, [], False)
        self.assertEqual(status, "ambiguous")
        self.assertIsNone(label)

    def test_sequences_stop_on_new_track_unknown_or_pause(self):
        rows = [dict(run_id="x", segment=1, episode=1, target_id=9, label=label, start=i*10,
                     end=i*10+9, start_ns=i*250_000_000, end_ns=i*250_000_000+200_000_000)
                for i,label in enumerate(["001","002","003",None,"001","002","004"])]
        hits = sequences(rows)
        self.assertEqual([h["following"] for h in hits[("001","002")]], ["003","004"])
        self.assertNotIn(("003","001"), hits)
        rows[1]["segment"] = 2
        rows[5]["start_ns"] += 150_000_000
        self.assertNotIn(("001","002"), sequences(rows))

    def test_retroactive_promotion_cannot_enter_frozen_sequences(self):
        first, second = (list(discover(*movements(key))) for key in ("a","b"))
        self.save("a",first[:2])
        results, stats = self.save("b",second,controls=True)
        data, archive, _ = snapshot(self.db,dict(run_id="b",source="b",learning=stats),results)
        self.assertEqual(stats["classes_before"], 0)
        self.assertEqual(stats["classes_after"], 2)
        self.assertEqual(len(archive),6)
        self.assertEqual(data["historical_patterns"],0)
        self.assertFalse(any(r["frozen_id"] for r in results))


if __name__ == "__main__":
    unittest.main()

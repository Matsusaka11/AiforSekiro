"""Replay a deliberately out-of-sync 240 Hz recorder without a game process."""

import unittest

from .position_pairs import past_sample
from enemy_vision.state_features import MOTION_FIELDS, StateQuality, motion_samples
from enemy_vision.teacher_stream import _Track


MS = 1_000_000
TRACK = dict(run_id="run", segment=1, episode=1, target_id=1110800, track_start_ns=0)


def state(ms, tick, wolf=0, enemy=10, **fields):
    base = dict(TRACK, state_tick=tick, sample_ns=ms * MS, sample_end_ns=ms * MS,
                sample_start_ns=ms * MS - 100, wolf_xyz=[wolf, 0, 0], enemy_xyz=[enemy, 0, 0],
                wolf_hp=100, wolf_max_hp=100, enemy_hp=100, enemy_max_hp=100)
    return {**base, **fields}


def frame(ms, n=0, **fields):
    return dict({**TRACK, **fields}, frame=n, capture_start_ns=ms * MS, backend="wgc",
                capture_end_ns=ms * MS + 100, source_ns=ms * MS)


def join(frames, states, *, quality=None):
    rows = list(motion_samples(states))
    if quality:
        for row in rows:
            quality.observe(row)
    used, labels = None, []
    for frame in frames:
        status, row = past_sample(frame, rows, used)
        if row:
            used = (row["run_id"], row["episode"], row["state_tick"])
        labels.append(dict(row or {}, status=status))
    return labels


class MotionTests(unittest.TestCase):
    def test_same_tick_does_not_change_velocity_or_shift_anchor(self):
        raw = [state(10, 0), state(22, 0), state(26, 1, 1, 9),
               state(30, 1, 1, 9), state(42, 2, 2, 8), state(46, 2, 2, 8)]
        rows = list(motion_samples(raw))
        self.assertTrue(all(rows[0][k] is None for k in MOTION_FIELDS))
        for row in rows[2:]:
            self.assertEqual(row["wolf_velocity"], [62.5, 0, 0])
            self.assertEqual(row["enemy_velocity"], [-62.5, 0, 0])
            self.assertEqual(row["relative_velocity"], [-125, 0, 0])
            self.assertEqual(row["closing_speed"], 125)
        self.assertEqual([r["velocity_window_ns"] for r in rows],
                         [None, None, 16 * MS, 16 * MS, 32 * MS, 32 * MS])
        self.assertNotIn("coordinate_status", raw[0])
        self.assertEqual(list(motion_samples(rows)), rows)

    def test_closing_speed_uses_full_3d_separation_and_real_time(self):
        rows = list(motion_samples([state(10, 1, enemy=0),
                                    state(30, 2, enemy_xyz=[0, 3, 4])]))
        self.assertEqual(rows[-1]["closing_speed"], -250)
        self.assertEqual(rows[-1]["enemy_velocity"], [0, 150, 200])

    def test_wait_for_a_second_stationary_read_without_backfilling(self):
        raw = [state(10, 1), state(22, 1), state(26, 2), state(30, 2)]
        rows = list(motion_samples(raw))
        self.assertEqual([r["coordinate_status"] for r in rows], ["valid", "valid", "pending", "valid"])
        self.assertIsNone(rows[2]["closing_speed"])
        self.assertEqual(rows[-1]["closing_speed"], 0)
        self.assertEqual(rows[-1]["velocity_window_ns"], 20 * MS)
        self.assertEqual(rows[:-1], list(motion_samples(raw[:-1])))
        quality = StateQuality()
        labels = join([frame(27), frame(31, 1)], raw, quality=quality)
        self.assertEqual([r["state_tick"] for r in labels], [1, 2])
        self.assertEqual(quality.counts["pending_unchanged"], 1)

    def test_confirmed_motion_can_only_label_a_later_image(self):
        raw = [state(10, 696), state(22, 696, enemy_posture=80, enemy_max_posture=90,
                                   wolf_rotation=0.0, enemy_rotation=None),
               state(26, 697, enemy_posture=60, enemy_max_posture=90),
               state(30, 697, 1, 9, enemy_posture=50, enemy_max_posture=90)]
        a = join([frame(28)], raw[:-1])
        quality = StateQuality()
        first, second = join([frame(28), frame(32, 1)], raw, quality=quality)
        self.assertEqual([first], a)
        self.assertEqual((first["state_tick"],first["enemy_posture"]), (696,80))
        self.assertEqual(first["wolf_rotation"], 0)
        self.assertIsNone(first["enemy_rotation"])
        self.assertEqual(second["enemy_posture"], 50)
        self.assertEqual(second["closing_speed"], 100)
        self.assertEqual(quality.counts["pending_changed"], 1)
        self.assertEqual(quality.counts["enemy_posture"], 2)
        self.assertEqual(quality.counts["enemy_posture_changes"], 1)
        self.assertEqual(quality.counts["wolf_rotation"], 1)
        self.assertEqual(join([frame(28)], [dict(r, closing_speed=999,
                         coordinate_status="valid") for r in raw]), a)

    def test_skip_does_not_bypass_age_repeat_or_track_guards(self):
        raw = [state(10, 1), state(14, 2)]
        rows = join([frame(12), frame(16, 1), frame(19, 2), frame(20, 3, segment=2)], raw)
        self.assertEqual([r["status"] for r in rows], ["ok", "repeated_tick", "stale", "different_track"])
        self.assertTrue(all("distance" not in r for r in rows[1:]))
        rows = join([frame(16)], [*raw, state(15, 2, enemy_xyz=None)])
        self.assertEqual(rows[0]["status"], "invalid_state")

    def test_velocity_cannot_reach_before_the_frame_track(self):
        raw = [state(10, 1), state(26, 2, 1, 9)]
        frames = [frame(27, track_start_ns=20 * MS)]
        self.assertEqual(join(frames, raw)[0]["status"], "different_track")

    def test_velocity_breaks_at_discontinuities_and_read_errors(self):
        for changed in (dict(segment=2), dict(episode=2), dict(target_id=1110801),
                        dict(run_id="other"), dict(track_start_ns=20 * MS)):
            with self.subTest(changed=changed):
                rows = list(motion_samples([state(10, 1), state(26, 2, 1, **changed)]))
                self.assertIsNone(rows[-1]["wolf_velocity"])
        for tail in ([state(44, 2, 1)], [state(26, 3, 1)], [state(26, 0, 1)],
                     [state(10, 2, 1)], [state(14, 2, 1)], [state(26, 1, 1)],
                     [state(14, 1, wolf_xyz=None), state(26, 2, 1)],
                     [state(26, 2, 1, sample_start_ns=15 * MS), state(42, 3, 2)]):
            with self.subTest(tail=tail):
                rows = list(motion_samples([state(10, 1), *tail]))
                self.assertIsNone(rows[-1]["wolf_velocity"])

    def test_unexpected_correction_starts_a_new_window_and_is_reported(self):
        quality = StateQuality()
        raw = [state(10, 1), state(26, 2, 1), state(30, 2, 2)]
        result, = join([frame(27)], raw, quality=quality)
        self.assertEqual((result["wolf_xyz"][0],result["enemy_xyz"][0]),(1,10))
        self.assertEqual(quality.counts["later_changes"], 1)
        self.assertIsNone(list(motion_samples(raw))[-1]["velocity_window_ns"])

    def test_load_scaling_does_not_count_as_two_practice_resets(self):
        track = _Track()
        rows = [track.update(state(10 + n * 16, n, n, enemy_hp=hp, enemy_max_hp=hp))
                for n, hp in enumerate((11122, 11151, 13183))]
        self.assertEqual([r["episode"] for r in rows], [1, 1, 1])
        self.assertEqual(list(motion_samples(rows)), rows)
        track.update(state(58, 3, 3, enemy_max_hp=13183, enemy_hp=1))
        healed = track.update(state(74, 4, 4, enemy_max_hp=13183, enemy_hp=13183))
        self.assertEqual(healed["episode"], 2)
        self.assertIsNone(healed["closing_speed"])


if __name__ == "__main__":
    unittest.main()

"""Shared synthetic WGC timeline and retrospective label tests."""
import unittest

from .recording import MS, references


TRACK = dict(run_id="demo", segment=1, episode=1, target_id=1110800, track_start_ns=0)


def shot(i, t):
    return dict(TRACK, frame=i, source_ns=t*MS, capture_start_ns=t*MS,
                capture_end_ns=(t+1)*MS, backend="wgc", duplicate_image=False)


def state(i, t, x):
    return dict(TRACK, state_tick=i, sample_ns=t*MS, sample_start_ns=t*MS-100,
                sample_end_ns=t*MS, wolf_xyz=[0, 0, 0], enemy_xyz=[x, 0, 0],
                wolf_hp=100, enemy_hp=100, wolf_posture=100, enemy_posture=100,
                wolf_max_hp=100, enemy_max_hp=100, wolf_max_posture=100, enemy_max_posture=100)


class ReferenceTests(unittest.TestCase):
    def test_event_exclusions_and_posture_is_not_a_damage_label(self):
        a = state(1, 100, 3)
        b = dict(state(1, 104, 3), wolf_posture=60)
        self.assertEqual([r["kind"] for r in references([a, b])], ["posture_only"])
        self.assertFalse(list(references([a, dict(b, segment=2)])))
        self.assertFalse(list(references([a, dict(b, wolf_max_hp=110)])))
        self.assertFalse(list(references([a, b, dict(state(2, 120, 3), enemy_hp=50)])))

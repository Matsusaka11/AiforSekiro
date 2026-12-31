"""Synthetic kinematic invariants. No labelled combat footage is used."""
import unittest

import numpy as np

from . import swing_cycle as sc
from .action_group_features import EXTRA, fragments
from .combat_review import associate
from .guard_control import MS
from .motion_discovery import discover
from .recording import identity
from .test_motion_discovery import movements


class SwingTests(unittest.TestCase):
    def setUp(self):
        # A forward stroke and a return can produce two activity peaks.
        self.energy = np.array([0,0,.2,.5,.8,1.2,.9,.6,.25,.2,.4,.8,1.,.78,.5,.2,0,0,0])
        self.seen = np.ones(len(self.energy),bool)

    def passes(self, *centres):
        gap = np.min([np.abs(np.arange(len(self.energy))-n)*.42-.3 for n in centres],axis=0)
        return list(sc.cycles(self.energy, gap, self.seen))

    def test_pause_near_body_then_return_is_one_cycle(self):
        s, = self.passes(8)
        self.assertEqual((s.peak,s.passage,s.route),(5,8,"projected_pass"))
        self.assertTrue(s.start < 5 and s.end > 12 and s.complete)

    def test_two_passes_and_a_retreat_preserve_both_attacks(self):
        a,b = self.passes(5,12)
        self.assertEqual((a.passage,b.passage),(5,12))
        self.assertTrue(a.complete and b.complete and a.end <= b.start)

    def test_moving_trough_needs_time_and_must_not_be_a_pause_on_target(self):
        energy = np.array([1.25, 1.1, 1., .9, .68, .8, .9, 1.15, 1.2])
        gap = np.ones(9)
        self.assertEqual(sc._separate(energy, gap, 0, 8), 4)
        self.assertIsNone(sc._separate(energy, gap, 0, 7))
        gap[4] = -.2
        self.assertIsNone(sc._separate(energy, gap, 0, 8))
        gap[4] = 1.
        energy[4] = .79
        self.assertIsNone(sc._separate(energy, gap, 0, 8))

    def test_recovery_requires_observed_motion_after_passage(self):
        self.seen[9:] = False
        s, = self.passes(8)
        self.assertFalse(s.complete)
        f,x,valid = movements()
        proposal = next(discover(f,x,valid))
        proposal.info["swing"]["complete"] = False
        part, = fragments(f,x,valid,np.zeros((len(f),EXTRA),np.float32),[proposal])
        self.assertIsNone(part.window)

    def test_real_tempo_in_the_middle_and_both_edges_even_for_long_swings(self):
        from .action_group_features import _cycle_grid, RADIUS
        times = np.arange(150,dtype=np.int64)*20*MS
        starts = times[[0,12,51]]
        peaks = times[[33,22,60]]
        stops = times[[100,29,80]]
        grid = _cycle_grid(times,starts,peaks,stops)
        np.testing.assert_array_equal(grid[:,0],starts)
        np.testing.assert_array_equal(grid[:,-1],stops-20*MS)
        np.testing.assert_array_equal(grid[:,RADIUS],peaks)
        np.testing.assert_array_equal(np.diff(grid[0,RADIUS-6:RADIUS+7]),40*MS)
        self.assertTrue((np.diff(grid,axis=1)>=0).all())
        self.assertTrue(((grid>=starts[:,None]) & (grid<stops[:,None])).all())

    def test_missing_projection_cannot_be_a_hit(self):
        gap = np.full(len(self.energy), np.nan)
        self.assertTrue(all(s.route=="unresolved" for s in sc.cycles(self.energy,gap,self.seen)))
        gap.fill(.9)
        self.assertTrue(all(s.route=="outside_projection" for s in sc.cycles(self.energy,gap,self.seen)))

    def test_bridge_never_writes_the_appearance_or_spans_a_long_dropout(self):
        _,x,_ = movements()
        x[1:3,:5] = np.nan
        x[5:8,:5] = np.nan
        times = np.arange(len(x))*40*MS
        out = sc.bridge_for_energy(x,times)
        self.assertTrue(np.isfinite(out[1:3,:5]).all())
        self.assertTrue(np.isnan(out[5:8,:5]).all() and np.isnan(x[1:3,:5]).all())
        self.assertTrue(np.isnan(sc.bridge_for_energy(x,times*2)[1:3,:5]).all())

    def test_no_neighbor_pixels_or_outcomes_in_template(self):
        f,x,valid = movements()
        aux = np.zeros((len(x),EXTRA),np.float32)
        proposal = next(discover(f,x,valid))
        s = proposal.info
        def template():
            return fragments(f,x,valid,aux,[proposal])[0].window
        expected = template()
        outside = (np.arange(len(x)) < s["start"]) | (np.arange(len(x)) >= s["end"])
        x[outside] = -25
        aux[outside] = -75
        for q in f:
            q.update(wolf_hp=1,enemy_hp=2,score=1.,suggest=True)
        np.testing.assert_array_equal(template(),expected)
        t = s["swing"]["passage_ns"]
        event = dict(event=1,kind="hp_drop",track=identity(f[0]),start_ns=t-MS,end_ns=t,trial_seq=2)
        def check(events):
            return associate([proposal],[],events)[s["start"]]["passage_check"]
        foreign = dict(event,track=identity(dict(f[0],episode=2)))
        self.assertEqual(check([foreign])["observation"],"no_observed_change")
        self.assertEqual(check([event])["delta_ms"],0.)
        self.assertEqual(check([event,dict(event,end_ns=t+30*MS)])["count"],1)
        self.assertEqual(check([event,dict(event,end_ns=t+100*MS)])["observation"],"multiple")
        np.testing.assert_array_equal(template(),expected)

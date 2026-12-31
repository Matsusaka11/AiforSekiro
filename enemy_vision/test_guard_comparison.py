"""Offline comparisons must not change thresholds or use a future outcome as input."""
import unittest
from unittest.mock import patch

import numpy as np

from . import guard_comparison as check, specialist_review as review, specialist_samples as samples
from . import specialist_guard as guard
from .test_specialist_guard import package, sample_run


def examples(uid):
    data, actions, x = sample_run(uid=uid)
    data["observed_seconds"] = 60.
    return samples.from_verified(uid, data, actions, x)


class GuardComparisonTests(unittest.TestCase):
    def test_post_battle_default_accepts_already_loaded_review(self):
        run = examples("validation")
        scores = np.ones(len(run.x))
        expected = check.calibrate(run, scores)
        current = review.suggestions

        def loaded_before_comparison(examples, scores, cutoff, *, ready=None):
            return current(examples, scores, cutoff, ready=ready)

        with patch.object(review, "suggestions", loaded_before_comparison):
            self.assertEqual(check.calibrate(run, scores), expected)

    def test_identical_scores_distinguish_crossing_and_confirmation(self):
        run = examples("test")
        high = np.ones(len(run.x))
        self.assertEqual(np.flatnonzero(review.suggestions(run, high, .7)).tolist(), [0])
        self.assertEqual(np.flatnonzero(review.suggestions(run, high, .7, consecutive=True)).tolist(), [1])
        run.active[1] = False
        self.assertEqual(np.flatnonzero(review.suggestions(run, high, .7, consecutive=True)).tolist(), [3])
        run.pulse_linked[3] = False
        self.assertEqual(np.flatnonzero(review.suggestions(run, high, .7, consecutive=True)).tolist(), [4])

    def test_pairing_counts_each_reference_once_and_keeps_rounds_intact(self):
        out = check.paired([1, 1, 2, 2], np.array([True, True, True, False]),
                           np.array([True, False, False, False]))
        self.assertEqual((out["both"], out["only_a"], out["only_b"], out["neither"]), (1, 2, 0, 1))
        self.assertEqual(out["delta_pp"], 50.)
        self.assertEqual(out["round_resample_95_pp"], [50., 50.])

    def test_training_validation_and_test_must_be_chronological(self):
        sources = [(u, u) for u in ("train","cal","old","opening","later")]
        info = dict(train=["train"],calibration="cal")
        self.assertEqual(check.sources_for(sources,info,"opening"), (sources[1],sources[2:4]))
        for invalid in (sources[1:], sources[::-1], sources + sources[:1]):
            with self.assertRaises(ValueError):
                check.sources_for(invalid,info,"opening")
        for uid in ("train","cal","missing"):
            with self.assertRaises(ValueError):
                check.sources_for(sources,info,uid)

    def test_cutoffs_are_fixed_before_grading_a_different_run(self):
        net = guard.Network.load(package(),"emma","front",None)
        valid = examples("validation")
        outputs = check.scores_for(valid,net)
        # A constant scalar below 0.01 cannot be calibrated, so give it a valid prior.
        raw = [(w.copy(),b.copy()) for w,b in net.layers]
        raw[-2][1][0] = 0.
        net = guard.Network(net.info,tuple(raw),net.digest)
        net.info["cutoff"],net.info["metrics"] = check.calibrate(valid,outputs["timed"])
        rules = check.fit_rules(valid,net)
        self.assertEqual({r["cutoff"] for k,r in rules.items() if k.startswith("scalar")},{.5})
        test = examples("test")
        metrics = check.compare(test,net,rules)
        self.assertEqual(metrics["results"]["timed_one"]["hp"],1)
        self.assertEqual(metrics["results"]["timed_two_fixed"]["cutoff"],net.info["cutoff"])
        self.assertEqual(metrics["results"]["scalar_two"]["hp"],1)
        for uid in ("validation","earlier"):
            with self.assertRaises(ValueError):
                check.compare(examples(uid),net,rules)
        with self.assertRaises(ValueError):
            check.fit_rules(test,net)
        net.info["cutoff"] = .1
        with self.assertRaisesRegex(ValueError,"复现"):
            check.fit_rules(valid,net)

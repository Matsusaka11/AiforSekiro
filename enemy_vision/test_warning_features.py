"""The Core signal must work without templates. Migration must preserve the Local path."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from portable.prepare import installed
from . import release_memory as release, warning_features as features
from .exploration import Warning


class WarningSignal(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(release, "BASE", self.root / "baseline"))
        self.enterContext(patch.object(release, "edition", return_value="Core"))
        self.enterContext(patch.object(release, "data_root", return_value=self.root / "player"))
        self.cache = installed(self.root / "player")

    def test_core_needs_no_screenshot_and_ignores_program_side_templates(self):
        release.BASE.mkdir()
        (release.BASE / "warning.bin").write_bytes(b"foreign")
        detector = Warning()
        self.assertFalse(detector.patterns)
        for bgr in [(0, 0, 0), (0, 0, 255), (255, 0, 255), (255, 255, 255), (10, 160, 255)]:
            image = np.full((540, 960, 3), bgr, dtype=np.uint8)
            self.assertEqual(detector(image, None), 0)
        self.assertFalse(self.cache.exists())

    def test_read_verified_migrated_reference_and_reject_damage(self):
        self.cache.mkdir(parents=True)
        file = self.cache / "warning.bin"
        data = np.arange(2 * 28 * 28, dtype=np.int32).astype(np.uint8).tobytes()
        file.write_bytes(data)
        with patch.object(release, "GLYPH_SHA", sha256(data).hexdigest()):
            detector = Warning()
            self.assertIsNone(detector.signal)
            self.assertEqual(b"".join(p.tobytes() for p, _ in detector.patterns), data)
            file.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "warning.bin"):
                Warning()

    def test_source_and_local_need_no_implicit_jpg_or_cache(self):
        for edition in (None, "Local"):
            with self.subTest(edition=edition), patch.object(release, "edition", return_value=edition):
                detector = Warning()
                self.assertIsInstance(detector.signal, features.NumericSignal)
                self.assertFalse(detector.patterns)
                self.assertEqual(detector(np.zeros((540, 960, 3), np.uint8), None), 0.)
                self.assertFalse(self.cache.exists())
        with self.assertRaises(FileNotFoundError):
            Warning(self.root / "explicitly-requested")
        with self.assertRaises(ValueError):
            Warning(self.root, numeric=True)

    def test_replay_keeps_the_original_detector_when_local_inputs_change(self):
        digest = Warning().model_digest
        self.assertEqual(digest, features.MODEL_SHA)
        self.cache.mkdir(parents=True)
        data = bytes(1568)
        (self.cache / "warning.bin").write_bytes(data)
        with patch.object(release, "GLYPH_SHA", sha256(data).hexdigest()):
            self.assertEqual(Warning().model_digest, release.GLYPH_SHA)
            self.assertEqual(Warning(expected=digest).model_digest, features.MODEL_SHA)
            self.assertEqual(Warning(expected=release.GLYPH_SHA).model_digest, release.GLYPH_SHA)
            (self.cache / "warning.bin").unlink()
            with self.assertRaisesRegex(ValueError, "Local"):
                Warning(expected=release.GLYPH_SHA)
        with self.assertRaisesRegex(ValueError, "危字识别模型"):
            Warning(expected="unknown")

    def test_model_integrity_and_finite_weights(self):
        with patch.object(features, "MODEL_SHA", "0" * 64), self.assertRaises(ValueError):
            Warning()
        import json
        payload = json.loads(features.MODEL.read_bytes())
        payload["weights"][1][0][0][0] = float("nan")
        for bad in (payload, dict(payload, weights=[]), dict(payload, version="old")):
            with patch.object(release, "checked", return_value=json.dumps(bad)), self.assertRaises(ValueError):
                Warning()

    def test_fast_convolution_matches_explicit_window_features(self):
        import json
        raw = json.loads(features.MODEL.read_bytes())
        signal = features.NumericSignal()
        pixels = np.random.default_rng(2026).integers(0, 256, size=(38, 41), dtype=np.uint8)
        basis = features.basis()
        for j, (channel, filters) in enumerate(((pixels, signal.color), (features._strokes(pixels), signal.stroke))):
            windows = np.lib.stride_tricks.sliding_window_view(channel, (28, 28)).astype(np.float32)
            windows -= windows.mean((-2, -1), keepdims=True)
            windows /= np.maximum(.4, windows.std((-2, -1), keepdims=True))
            expected = np.einsum("ijxy,kxy->kij", basis @ windows @ basis.T, raw["weights"][j])
            actual = features._responses(channel, filters)
            np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_opencv_candidate_and_thresholds(self):
        image = np.zeros((540, 960, 3), np.uint8)
        cv2.circle(image, (490, 220), 32, (0, 0, 255), -1)
        pair = features.candidate(image)
        self.assertIsNotNone(pair)
        detector = Warning(numeric=True)
        for color, stroke, expected in [(.44, .1, .44), (.55, .0, .55), (.70, .1, 0.),
                                         (.73, .2, 0.), (.75, .3, .75), (1.1, .5, 1.)]:
            with patch.object(features, "_responses", side_effect=[np.array([color]), np.array([stroke])]):
                self.assertAlmostEqual(detector(image, None), expected)
        for ink, expected in [([.1, .3], 0.), ([.3, .1], 1.)]:
            with patch.object(features, "_responses", side_effect=[np.array([.9, .7]), np.array(ink)]):
                self.assertEqual(detector.signal.score(*pair, overlap=True), expected)

    def test_timing_requires_two_hits_and_one_match_in_the_same_segment(self):
        from tools.check_peril_signal import metrics
        rows = [(1, 0, 1., 0.), (1, 20_000_000, 1., 1.), (1, 40_000_000, 1., 1.),
                (2, 50_000_000, 1., 0.), (2, 60_000_000, 1., 0.),
                (3, 70_000_000, 0., 1.), (3, 80_000_000, 0., 1.)]
        result = metrics(rows)
        self.assertEqual((result["old_onsets"], result["new_onsets"], result["paired_150ms"]), (2, 2, 1))
        self.assertEqual((result["unpaired_old"], result["unpaired_new"], result["same_tick"]), (1, 1, 0))
        self.assertEqual(result["max_delta_ms"], 20.)
        for invalid in ([], [(0, 12, 0., float("nan"))]):
            with self.assertRaises(ValueError):
                metrics(invalid)

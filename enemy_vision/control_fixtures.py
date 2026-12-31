"""Test-only inputs for controller tests that do not assess recognition quality."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import reflection_guard


def _fake_guard(path):
    """A constant low score, with the same shapes as the real shared student."""
    guard = reflection_guard
    meta = dict(scope=guard.scope(), role=guard.ROLE, version=guard.PACKAGE,
                shadow_only=False, cutoff=guard.CUTOFF, observation="lock-body-1",
                calibration_boss=guard.encounters.MIBU, excluded_runs=[],
                verified_export=dict(lags_ms=guard.LAGS_MS))
    arrays = {}
    for i, (width, out) in enumerate(guard.SHAPES):
        arrays[f"w{i}"] = np.zeros((1, width, out), np.float32)
        arrays[f"b{i}"] = np.zeros((1, 1, out), np.float32)
    arrays["b4"].fill(-8)
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


class OfflineControlCase(TestCase):
    """Keep the production loaders intact. Never hide a corrupt or partial deployment."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = Path(cls.enterClassContext(TemporaryDirectory()))
        if not reflection_guard.EXPORT.exists():
            fixture = folder / "synthetic-guard.npz"
            _fake_guard(fixture)
            cls.enterClassContext(patch.object(reflection_guard, "EXPORT", fixture))
            cls.enterClassContext(patch.object(reflection_guard, "WEIGHT_SHA256",
                                               sha256(fixture.read_bytes()).hexdigest()))

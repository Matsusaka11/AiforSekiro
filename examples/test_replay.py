"""Run with python -B -m unittest examples.test_replay without a game or ML packages."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from . import guard_chart, install_weights, replay
from enemy_vision import release_memory as release


class ReplayTests(unittest.TestCase):
    def test_chart_tracks_the_public_sample(self):
        self.assertEqual(guard_chart.render(), guard_chart.DEST.read_text(encoding="utf-8"))

    def test_sealed_and_licensed_archives_allow_only_the_same_data(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.zip"
            for notice in (None, replay.license_bytes(), b"other terms"):
                with self.subTest(notice=notice is not None):
                    with ZipFile(path, "w") as z:
                        z.writestr("payload", b"fixture")
                        if notice is not None:
                            z.writestr(replay.DATA_LICENSE, notice)
                    with ZipFile(path) as z:
                        if notice == b"other terms":
                            with self.assertRaisesRegex(ValueError, "license"):
                                replay.check_members(z, ["payload"], "unexpected member")
                        else:
                            replay.check_members(z, ["payload"], "unexpected member")

    def test_log_only(self):
        output = io.StringIO()
        with redirect_stdout(output):
            replay.main([])
        text = output.getvalue()
        self.assertIn("Log replay only", text)
        self.assertIn("shared alerts 3, specialist alerts 5", text)
        self.assertIn("22.83", text)

    def test_same_clip_and_receipts(self):
        rows, inputs = replay.load_excerpt()
        visible = [r for r in rows if int(r["time_ns"]) >= 0]
        self.assertEqual(len(rows) - len(visible), 49)
        self.assertEqual(len(visible), 408)
        self.assertEqual((visible[0]["frame"], visible[-1]["frame"]), ("8700", "9179"))
        for fight, guards, attacks in (("1", 3, 4), ("5", 5, 5)):
            events = [r for r in inputs if r["fight"] == fight]
            presses = [r for r in events if r["action"] == "guard"]
            self.assertEqual(len(presses), guards)
            self.assertEqual(sum(e["action"] == "attack" for e in events), attacks)
            for event in presses:
                self.assertTrue(0 <= int(event["press_ns"]) < int(event["release_ns"]) < 8 * replay.SECOND)
        fifth = [r for r in inputs if r["fight"] == "5" and r["action"] == "guard"]
        alerts = [r for r in visible if int(r["specialist_alert"])]
        self.assertEqual([e["frame"] for e in fifth], [r["frame"] for r in alerts])
        for row, event in zip(alerts, fifth, strict=True):
            self.assertLessEqual(int(row["time_ns"]) + int(row["age_ns"]), int(event["press_ns"]))

    def test_rates_use_active_time(self):
        records = json.loads((replay.HERE / "emma-results.json").read_bytes())
        self.assertEqual([r["fight"] for r in records], [1, 4, 5])
        for record in records:
            self.assertIsNone(record["game_speed"])
            for key, count in record["counts"].items():
                # The report rounds time to 4 decimal places and rates to 3.
                seconds = record["active_seconds"]
                rate = record["per_minute"][key]
                self.assertLessEqual(60 * count / (seconds + 0.00005) - 0.0005, rate)
                self.assertGreaterEqual(60 * count / (seconds - 0.00005) + 0.0005, rate)

    def test_unknown_or_changed_archive_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "untrusted.zip"
            with ZipFile(path, "w") as z:
                z.writestr("../extra", b"x")
            with self.assertRaisesRegex(ValueError, "four files"):
                replay.read_weights(path)
            with ZipFile(path, "w") as z:
                for line in (replay.HERE / "weights.sha256").read_text(encoding="ascii").splitlines():
                    z.writestr(line.split("  ", 1)[1], b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                replay.read_weights(path)

    def test_install_checks_all_destinations_before_writing(self):
        files = {replay.SHARED: b"one", replay.EMMA: b"two"}
        with TemporaryDirectory() as tmp, patch.object(install_weights, "read_weights", return_value=files):
            root = Path(tmp)
            existing = root / "outputs" / release.SOURCE_EMMA
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"other")
            with self.assertRaises(FileExistsError):
                install_weights.install("dummy", root)
            self.assertFalse((root / replay.SHARED).exists())
            self.assertEqual(existing.read_bytes(), b"other")
            clean = root / "clean"
            self.assertEqual(install_weights.install("dummy", clean), 2)
            self.assertEqual((clean / replay.SHARED).read_bytes(), b"one")
            self.assertEqual((clean / "outputs" / release.SOURCE_EMMA).read_bytes(), b"two")
            self.assertFalse((clean / replay.EMMA).exists())
            self.assertEqual(install_weights.install("dummy", clean), 0)

    def test_reinstall_leaves_personal_model_and_portable_layout_intact(self):
        files = {replay.SHARED: b"one", replay.EMMA: b"two"}
        with TemporaryDirectory() as tmp, patch.object(install_weights, "read_weights", return_value=files):
            root = Path(tmp)
            personal = root / replay.EMMA
            personal.parent.mkdir(parents=True)
            personal.write_bytes(b"private")
            shared = root / replay.SHARED
            shared.parent.mkdir(parents=True)
            shared.write_bytes(b"one")
            self.assertEqual(install_weights.install("dummy", root), 1)
            self.assertEqual(personal.read_bytes(), b"private")
            self.assertEqual((root / "outputs" / release.SOURCE_EMMA).read_bytes(), b"two")
            base = root / "app/baseline"
            self.assertEqual(install_weights.install("dummy", base, portable=True), 2)
            for name, data in files.items():
                self.assertEqual((base / name).read_bytes(), data)

"""Checks for the offline release, with tiny fixtures and no game or installed models."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from examples.replay import DATA_LICENSE, license_bytes
from . import archives, release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.core = self.root / release.CORE

    def test_renaming_a_local_build_never_creates_a_public_folder(self):
        with ZipFile(self.core, "w") as z:
            z.writestr(release.APP + "PORTABLE-R3", b"R3-20261231 Local\r\n")
        destination = self.root / "candidate"
        with self.assertRaisesRegex(ValueError, "Core build"):
            release.prepare(destination, self.core, None, None)
        self.assertFalse(destination.exists())

    def test_core_denies_original_assets_footage_databases_and_paths(self):
        for name in ("../outside", "app/baseline/warning.bin", "app/training_mod/loop/a",
                     "app/model.DCX", "app/training_mod/package-monk-front/parts/a",
                     "game.mp4", "app/recordings.db", "app/teacher-live/session.json",
                     "app/oo2core_6_win64.dll", "app/SoulsFormats.dll", "app/Data2.index",
                     "app/PracticeBuild.exe", "app/practice/leftover.txt", "app/solid.dds",
                     "app/sekiro.exe", "app/baseline/x.sqlite3", "app/hidden:stream"):
            with self.subTest(name=name), ZipFile(self.core, "w") as z:
                z.writestr("AiforSekiro/" + name, b"dummy")
                with self.assertRaises(ValueError):
                    release.public_names(z)

    def test_external_zip_using_backslashes_is_rejected(self):
        # ZIP writers normalize backslashes on Windows. Model an external archive on read.
        with ZipFile(self.core, "w") as z:
            z.writestr("AiforSekiro/app/test", b"x")
        with ZipFile(self.core) as z:
            z.infolist()[0].filename = "AiforSekiro/app\\test"
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                release.public_names(z)

    def test_no_case_collisions_in_windows_archive(self):
        with ZipFile(self.core, "w") as z:
            z.writestr("AiforSekiro/test", b"x")
            z.writestr("AiforSekiro/Test", b"y")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                release.public_names(z)

    def test_both_windows_and_unix_line_endings_in_edition_file(self):
        for eol in (b"\n", b"\r\n"):
            with ZipFile(self.core, "w") as z:
                z.writestr(release.APP + "PORTABLE-R3", b"R3-20261231 Core" + eol)
            with ZipFile(self.core) as z:
                release.check_edition(z)

    def test_incomplete_or_mixed_directories_and_corrupt_hashes_fail(self):
        folder = self.root / "v1"
        folder.mkdir()
        for n in release.ASSETS:
            (folder / n).write_bytes(b"data")
        (folder / release.SUMS).write_bytes(release.checksums(folder))
        (folder / release.HISTORY_ARCHIVE).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            release.check_release(folder)
        (folder / "private.txt").touch()
        with self.assertRaisesRegex(ValueError, "only"):
            release.check_release(folder)

    def test_reissue_preserves_every_numeric_byte_and_rejects_extra_data(self):
        payload = b"numeric example"
        manifest = json.dumps({"files": {"em/sample": sha256(payload).hexdigest()}}).encode()
        self.enterContext(patch.object(archives, "HISTORY_SHA", sha256(manifest).hexdigest()))
        old, new = self.root / "legacy.zip", self.root / "new.zip"
        with ZipFile(old, "w") as z:
            z.writestr("manifest.json", manifest)
            z.writestr("em/sample", payload)
        archives.write_history(old, new)
        self.assertEqual(list(archives.experience_files(old)), list(archives.experience_files(new)))
        with ZipFile(new) as z:
            self.assertEqual(z.read(DATA_LICENSE), license_bytes())
        with ZipFile(old, "a") as z:
            z.writestr("raw.jpg", b"unreviewed")
        with self.assertRaisesRegex(ValueError, "Unexpected experience files"):
            list(archives.experience_files(old))

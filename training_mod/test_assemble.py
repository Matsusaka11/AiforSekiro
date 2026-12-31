"""Regression checks for the front marker package and launcher."""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import assemble as build
from . import play


class MonkMarkers(unittest.TestCase):
    def test_only_the_two_monk_archives_differ(self):
        if not all(folder.is_dir() for folder in (build.PACKAGE, build.FRONT_PACKAGE)):
            self.skipTest("Requires both local 1.06 visual packages")
        with redirect_stdout(StringIO()):
            build.assemble(check=True)
        def inventory(root):
            return {p.relative_to(root).as_posix(): build.digest(p) for p in root.rglob("*") if p.is_file()}
        before, after = inventory(build.PACKAGE), inventory(build.FRONT_PACKAGE)
        self.assertEqual(len(before), 90)
        self.assertEqual(before.keys(), after.keys())
        self.assertEqual({k for k in before if before[k] != after[k]},
                         {"chr/c5005.chrbnd.dcx", "chr/c5000.chrbnd.dcx"})

    def test_front_never_uses_a_control_as_fallback(self):
        if not build.MARKERS.is_dir() or not build.WOLF.is_dir():
            self.skipTest("Requires local source archives")
        with TemporaryDirectory() as folder, patch.object(build, "FRONT_PACKAGE", Path(folder)), \
                patch.object(build, "prepare_models") as prepare:
            with self.assertRaisesRegex(ValueError, "Missing or empty archive"):
                build.assemble(check=True)
            prepare.assert_not_called()
            self.assertEqual(list(Path(folder).iterdir()), [])

    @unittest.skipUnless(os.name == "nt", "Windows command files")
    def test_launcher_passes_one_matching_visual_package(self):
        # The shell may pass only one known mode. Never run Python in this test.
        with TemporaryDirectory(prefix="monk launch ") as folder:
            root = Path(folder)
            source = (build.HERE / "Play-Loop.cmd").read_bytes()
            self.assertEqual(source.count(b'python -B -m training_mod.play'), 1)
            (root / "Play-Loop.cmd").write_bytes(source.replace(b"python -B", b"echo MODE"))

            for flags, status in (([], 0), (["--front-only"], 0), (["--front-only", "--check"], 0),
                                  (["--check"], 0), (["--dry-run"], 0), (["--check", "--dry-run"], 2),
                                  (["--blade-only"], 2), (["--loop-only"], 2),
                                  (["--front-only", "--front-only"], 2), (["--check", "--check"], 2)):
                with self.subTest(flags=flags):
                    p = subprocess.run([str(root / "Play-Loop.cmd"), *flags], cwd=root.parent, timeout=10,
                                       env=dict(os.environ, PATH=str(root), PATHEXT=".CMD;.BAT;.EXE"),
                                       capture_output=True, stdin=subprocess.DEVNULL)
                    stdout = p.stdout.decode("mbcs", errors="replace")
                    self.assertEqual(p.returncode, status, p.stdout + p.stderr)
                    if status:
                        self.assertNotIn("training_mod.play", stdout)
                        continue
                    mode = next((flag for flag in flags if flag != "--front-only"), "--launch")
                    self.assertEqual(stdout.strip(), f"MODE -m training_mod.play {mode}")

    def test_source_and_core_use_the_same_offline_arguments(self):
        with TemporaryDirectory(prefix="R3 source ") as folder:
            root = Path(folder).resolve()
            loader = root / "me3.exe"
            loader.touch()
            packages = root / "outputs/practice/test"
            with patch.dict(os.environ, ME3=str(loader)), patch.object(play.player, "find_game", return_value=root), \
                    patch.object(play, "check", return_value=packages) as check, \
                    patch.object(play.subprocess, "call", return_value=0) as start, redirect_stdout(StringIO()):
                self.assertEqual(play.main(["--check"]), 0)
                self.assertEqual(play.main(["--dry-run"]), 0)
                start.assert_not_called()
                self.assertEqual(play.main(["--launch"]), 0)
                self.assertEqual(check.call_count, 3)
                start.assert_called_once_with([str(loader), "--crash-reporting=false", "launch", "-g",
                    "sekiro", "--online=false", "--exe", str(root / "sekiro.exe"),
                    "--package", str(packages / "package-monk-front"), "--package", str(packages / "loop")])
                check.side_effect = ValueError("invalid setup")
                with self.assertRaisesRegex(ValueError, "invalid setup"):
                    play.main(["--launch"])
                self.assertEqual(start.call_count, 1)

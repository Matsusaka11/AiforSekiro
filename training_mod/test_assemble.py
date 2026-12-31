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
        # Run a temporary copy with the ME3 invocation replaced by echo.
        # Stub out both validators, so no Steam, game files or local launcher are needed.
        with TemporaryDirectory(prefix="monk launch ") as folder:
            root = Path(folder)
            source = (build.HERE / "Play-Loop.cmd").read_bytes()
            self.assertEqual(source.count(b'"%ME3%" launch'), 1)
            source = source.replace(b'"%ME3%" launch', b'echo LAUNCH')
            (root / "Play-Loop.cmd").write_bytes(source.replace(b"python -B", b"echo VERIFY -B"))
            (root / "me3.exe").write_bytes(b"")

            for flags, status in (([], 0), (["--front-only"], 0), (["--front-only", "--check"], 0),
                                  (["--check"], 0), (["--blade-only"], 2), (["--loop-only"], 2),
                                  (["--front-only", "--front-only"], 2), (["--check", "--check"], 2)):
                with self.subTest(flags=flags):
                    p = subprocess.run([str(root / "Play-Loop.cmd"), *flags], cwd=root.parent, timeout=10,
                                       env=dict(os.environ, PATH=str(root), PATHEXT=".CMD;.BAT;.EXE"),
                                       capture_output=True, stdin=subprocess.DEVNULL)
                    stdout = p.stdout.decode("mbcs", errors="replace")
                    self.assertEqual(p.returncode, status, p.stdout + p.stderr)
                    if status or "--check" in flags:
                        self.assertNotIn("LAUNCH", stdout)
                        continue
                    expected = [root / "package-monk-front", root / "loop"]
                    launch = "LAUNCH -g sekiro" + "".join(f' --package "{v}"' for v in expected)
                    self.assertIn(launch.casefold(), [line.strip().casefold() for line in stdout.splitlines()])
                    self.assertIn("assemble.py", stdout)
                    self.assertIn("--front-only", stdout)
                    self.assertIn("reflection_loop.py", stdout)

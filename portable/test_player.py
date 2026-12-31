"""Check startup, packaging and failure paths without process control or input."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from training_mod import assemble
from . import build, player, versions


class Routing(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix="R3 空格 "))).resolve()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch.dict(os.environ, {"SEKIRO_GAME_DIR": "", "ME3": "not-the-package.exe"}))
        self.launch = self.enterContext(patch.object(player, "launch"))

    def test_no_implicit_game_or_input_and_no_ambiguous_modes(self):
        with patch.object(player, "run") as command:
            for args in ([], ["--l"], ["--check", "--live"], ["--simulate", "--launch"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    player.main(args)
            command.assert_not_called()

    def test_registry_library_and_file_location(self):
        steam = self.root / "Steam"
        other = self.root / "图书库 2"
        for path in (steam / "steamapps", other / "steamapps/common/Sekiro"):
            path.mkdir(parents=True)
        executable = other / "steamapps/common/Sekiro/sekiro.exe"
        executable.touch()
        escaped = str(other).replace("\\", "\\\\")
        (steam / "steamapps/libraryfolders.vdf").write_text(
            '"libraryfolders"\n{\n\t"1"\n\t{\n\t"path"\t"' + escaped + '"\n\t}\n}\n', encoding="utf8")
        with patch.object(player, "steam_paths", return_value=[steam]):
            self.assertEqual(player.find_game(), executable.parent)
            self.assertEqual(player.find_game(executable), executable.parent)
            self.assertEqual(player.find_game(executable.parent), executable.parent)
            with self.assertRaises(ValueError):
                player.find_game(steam)
            with patch.dict(os.environ, SEKIRO_GAME_DIR=str(executable)):
                self.assertEqual(player.find_game(), executable.parent)
        self.launch.assert_not_called()

    def test_only_the_bundled_loader_and_reviewed_packages_are_selected(self):
        with patch("portable.prepare.active_cache", return_value=None):
            args = player.launch_args(self.root)
        self.assertEqual(Path(args[0]), player.APP / "me3/bin/me3.exe")
        self.assertNotIn(os.environ["ME3"], args)
        self.assertIn("--online=false", args)
        self.assertIn("--crash-reporting=false", args)
        self.assertEqual(args[args.index("--exe")+1], str(self.root / "sekiro.exe"))
        self.assertEqual([Path(args[i+1]) for i, a in enumerate(args) if a == "--package"],
                         [player.VISUAL, player.EVENTS])

    def test_an_offline_replay_never_looks_for_a_game(self):
        with patch.object(player, "replay") as replay, patch.object(player, "find_game") as locate:
            player.run(argparse.Namespace(mode="replay"))
            replay.assert_called_once()
            locate.assert_not_called()
        self.launch.assert_not_called()

    def test_dry_run_and_bad_payload_never_call_the_real_launcher(self):
        player_actions = self.enterContext(patch("enemy_vision.teacher_live.main"))
        with patch.object(player, "find_game", return_value=self.root), patch.object(player, "loader"), \
                patch.object(player, "check_assets") as visuals, patch.object(player, "verify_bank") as memory:
            def run(mode):
                player.run(argparse.Namespace(mode=mode, game=None))
            run("dry-run")
            memory.assert_called_once()
            visuals.assert_called_once_with(game=True)
            for mode in ("launch", "live", "simulate"):
                visuals.side_effect = ValueError("damaged")
                with self.assertRaises(ValueError):
                    run(mode)
                visuals.side_effect = None
                memory.side_effect = ValueError("damaged")
                with self.assertRaises(ValueError):
                    run(mode)
                memory.side_effect = None
            player_actions.assert_not_called()
            self.launch.assert_not_called()
            run("launch")
            self.launch.assert_called_once_with(self.root)
            player_actions.assert_not_called()

    def test_core_cannot_be_used_as_a_complete_practice_environment(self):
        with patch("portable.prepare.active_cache", return_value=None), \
                patch.object(player, "VISUAL", self.root / "missing"), self.assertRaises(ValueError):
            player.check_assets(game=False)

    def test_only_a_valid_directory_of_90_assets_passes_the_compact_check(self):
        folder = self.root / "visual"
        folder.mkdir()
        inventory = sha256()
        for i in range(90):
            name = f"{i:03}.dcx"
            (folder / name).write_bytes(b"fixture")
            inventory.update(name.encode())
            inventory.update(sha256(b"fixture").digest())
        with patch.object(assemble, "FINAL_FRONT", inventory.hexdigest()):
            self.assertEqual(len(assemble.verify_front(folder)), 90)
            (folder / "000.dcx").write_bytes(b"altered")
            with self.assertRaises(ValueError):
                assemble.verify_front(folder)
            (folder / "000.dcx").write_bytes(b"fixture")
            (folder / "unexpected.dll").write_bytes(b"extra")
            with self.assertRaises(ValueError):
                assemble.verify_front(folder)

    def test_wheel_paths_and_extra_scripts_are_not_extracted(self):
        bad = self.root / "bad.whl"
        for n, name in enumerate(("../outside", "C:/windows", "/absolute", "a\\..\\outside")):
            with self.subTest(name=name):
                with ZipFile(bad, "w") as z:
                    z.writestr(name, b"bad")
                with self.assertRaises(ValueError):
                    build.unpack(bad, self.root / str(n))
        self.assertFalse((self.root / "outside").exists())
        with ZipFile(bad, "w") as z:
            for member in ("lib.py", "extra.pth", "scripts/run.exe", "lib.dist-info/licenses/LICENSE"):
                z.writestr(member, b"test")
        dest = self.root / "packages"
        build.unpack(bad, dest)
        self.assertEqual({p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()},
                         {"lib.py", "lib.dist-info/licenses/LICENSE"})

    def test_noncanonical_relative_build_input_keeps_the_same_hash_check(self):
        (self.root / "sub").mkdir()
        p = self.root / "sub/../me3.exe"
        p.write_bytes(b"valid")
        versions.verify(p, sha256(b"valid").hexdigest())
        with self.assertRaises(ValueError):
            versions.verify(p, sha256(b"wrong").hexdigest())

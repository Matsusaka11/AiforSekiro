"""Stock installation and status checks without a game, keyboard or network."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from enemy_vision import release_memory as bank
from training_mod import loop_check, reflections, prepare as source
from . import game_practice as runtime, import_core, native_build, player, practice_tools, prepare


class StockInstall(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix="R3 裸安装 "))).resolve()
        self.root, self.game, self.data = root, root/"Steam"/"Sekiro", root/"user"
        self.game.mkdir(parents=True)
        self.library = root / runtime.MODULE
        self.library.parent.mkdir(parents=True)
        self.library.write_bytes(b"practice")
        (self.game/"sekiro.exe").write_bytes(b"game")
        (self.game/"oo2core_6_win64.dll").write_bytes(b"codec")
        for n in range(1, 6):
            (self.game/f"Data{n}.bhd").write_bytes(b"header")
            (self.game/f"Data{n}.bdt").write_bytes(b"payload")
        self.before = {p.name: p.read_bytes() for p in self.game.iterdir()}
        self.enterContext(patch.object(runtime, "SHA", sha256(b"practice").hexdigest()))
        self.enterContext(patch.object(runtime, "SIZES", ((6, 7),)*5))
        self.enterContext(patch.object(runtime, "APP", root))
        self.enterContext(patch.object(loop_check, "GAME_SHA", sha256(b"game").hexdigest()))
        self.enterContext(patch.object(loop_check, "GAME", self.game))
        self.enterContext(patch.object(practice_tools, "CODEC", sha256(b"codec").hexdigest()))
        self.enterContext(patch.object(bank, "PORTABLE", True))
        self.enterContext(patch.object(bank, "edition", return_value="Core"))
        self.enterContext(patch.object(bank, "data_root", return_value=self.data))
        self.enterContext(patch.dict(os.environ, AIFORSEKIRO_SOURCE=""))
        self.enterContext(patch.object(practice_tools, "urlopen", side_effect=AssertionError))
        self.enterContext(patch.object(practice_tools, "Builder", side_effect=AssertionError))
        self.enterContext(patch.object(player, "launch", side_effect=AssertionError))
        self.enterContext(redirect_stdout(StringIO()))
        self.cache = prepare.installed(self.data)

    def test_only_game_and_bundle_repeated_runs_no_archive_access_or_download(self):
        original = Path.open
        def limited(path, *args, **kwargs):
            if path.parent == self.game and path.suffix in (".bhd", ".bdt"):
                raise AssertionError("Archive contents must be left to the game")
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", limited):
            for _ in range(2):
                self.assertEqual(prepare.prepare(self.game), self.cache)
                self.assertEqual(set(self.cache.iterdir()), {self.cache/runtime.MARKER})
                self.assertEqual(runtime.verify_profile(self.cache, self.game), self.library)
                args = player.launch_args(self.game)
                self.assertEqual(args[args.index("--native")+1], str(self.library))
                self.assertNotIn("--package", args)
                self.assertIn("--online=false", args)
            with patch.object(runtime, "report_running", side_effect=AssertionError):
                self.assertEqual(source.check(self.game), self.cache)
        self.assertEqual({p.name:p.read_bytes() for p in self.game.iterdir()}, self.before)

    def test_reading_a_live_status_page_is_opt_in(self):
        with patch.object(player, "run") as command, patch.object(player, "application_runtime"):
            player.main(["--check"])
            self.assertFalse(command.call_args.args[0].loaded)
            player.main(["--check","--loaded"])
            self.assertTrue(command.call_args.args[0].loaded)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                player.main(["--launch","--loaded"])

    def test_damaged_bundle_and_game_refuse_to_prepare(self):
        self.library.write_bytes(b"untrusted")
        with self.assertRaises(ValueError):
            prepare.prepare(self.game)
        self.library.write_bytes(b"practice")
        (self.game/"Data2.bdt").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Data2"):
            prepare.prepare(self.game)
        self.assertFalse(self.cache.exists())

    def test_explicit_missing_import_is_not_silently_substituted(self):
        with self.assertRaises(prepare.NeedSource):
            prepare.prepare(self.game, source=self.root/"missing")
        self.assertFalse(self.cache.exists())
        prepare.prepare(self.game)
        with self.assertRaises(prepare.NeedSource):
            prepare.prepare(self.game, source=self.root/"missing")
        self.assertEqual(runtime.verify_profile(self.cache, self.game), self.library)

    def test_changed_configuration_or_module_never_passes_launch(self):
        prepare.prepare(self.game)
        extra = self.cache / "other.dll"
        extra.write_bytes(b"surprise")
        with self.assertRaises(ValueError):
            player.launch_args(self.game)
        prepare.prepare(self.game)
        previous, = self.cache.parent.glob("previous-*")
        self.assertEqual((previous/extra.name).read_bytes(), b"surprise")
        self.library.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            player.launch_args(self.game)
        with self.assertRaises(ValueError):
            runtime.verify_profile(self.cache, self.game)

    def test_matching_core_import_rejects_duplicate_or_changed_components(self):
        core = self.root/"Core.zip"
        baseline = self.root/"dev"
        baseline.mkdir()
        name = "portable/native/R3Practice.dll"
        members = {name: ("R3Practice.dll", runtime.SHA)}
        with patch.object(import_core,"components",return_value=members), patch.object(import_core,"install",return_value=0):
            for extra in ("bad", "duplicate", "ok"):
                with ZipFile(core,"w") as z:
                    z.writestr(import_core.PREFIX+"PORTABLE-R3", "R3-20261231 Core\n")
                    z.writestr(import_core.PREFIX+name, b"practice" if extra!="bad" else b"bad")
                    if extra=="duplicate":
                        z.writestr(import_core.PREFIX+name.upper(), b"practice")
                    z.writestr("../unrelated.dll", b"never import")
                if extra!="ok":
                    with self.assertRaises(ValueError):
                        import_core.import_core(core, baseline)
                    self.assertFalse((baseline/".build").exists())
                else:
                    for _ in range(2):
                        self.assertEqual(import_core.import_core(core, baseline), 0)
            self.assertEqual((baseline/".build/native/R3Practice.dll").read_bytes(), b"practice")
            self.assertFalse((self.root/"unrelated.dll").exists())


class Status(unittest.TestCase):
    def status(self, **kwargs):
        values = dict(version=runtime.ABI, ready=1, texture=1, shared=1, maps=(1<<19)-1,
                      wolf=3, weapons_low=0, weapons_high=(1<<23)|(1<<25)|(1<<8)|(1<<9), errors=0)
        return runtime.Progress(**(values|kwargs))

    def test_never_authorize_control_from_startup_only_or_from_a_different_map(self):
        self.status(maps=0, wolf=0).validate()
        for kwargs in (dict(version=1),dict(ready=0),dict(wolf=0),dict(shared=0),dict(texture=0),
                       dict(maps=0),dict(maps=1),dict(weapons_high=0),dict(errors=2)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.status(**kwargs).validate("genichiro")
        for fight in reflections.ALL:
            self.status().validate(fight.key)
        self.assertIn("弦一郎", self.status().describe())

    def test_native_script_set_reuses_the_original_r3_instructions(self):
        records = list(native_build.sequences())
        self.assertEqual(len(records), 78)
        common = [s[2] for s in records if s[2]]
        self.assertEqual(len(set(common)), 56)
        for j, f in enumerate(reflections.ALL):
            self.assertEqual([(eid,r,body) for i,eid,_,r,body in records if i==j],
                             native_build.maps.scripts(f))
        self.assertTrue(native_build.rules().isascii())


if __name__ == "__main__":
    unittest.main()

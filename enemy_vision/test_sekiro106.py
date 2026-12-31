"""Offline checks using synthetic state bytes and mocked Windows calls only."""

import hashlib
from io import BytesIO
from pathlib import Path
import struct
import unittest
from unittest.mock import MagicMock, Mock, patch
import zlib

from enemy_vision import sekiro106 as game


class Scene:
    """A sparse fixture containing two possible enemies and one player."""

    base, flags, menu, world, group, entries, wolf, normal, tomoe = (
        n * 0x10000 for n in range(1, 10)
    )

    def __init__(self):
        self.cells = {}
        self.changes = {}
        self.calls = []
        self.put(self.base + game.FLAGS, "Q", self.flags)
        self.put(self.flags + 0x220, "I", 1)
        self.put(self.base + game.MENU, "Q", self.menu)
        self.gauge(0, 907100)
        self.gauge(1, 907110, -1)
        self.gauge(2, 987654)
        self.put(self.base + game.WORLD, "Q", self.world)
        self.put(self.world + 0x88, "Q", self.wolf)
        self.put(self.world + 0x678, "I", 42)
        self.put(self.world + 0x1C8, "I", 2)
        self.put(self.world + 0x1D0, "Q", 0)
        self.put(self.world + 0x1D0 + 24, "Q", self.group)
        self.put(self.group, "I", 3)
        self.put(self.group + 8, "Q", self.entries)
        for i, character in enumerate((0, self.normal, self.tomoe)):
            self.put(self.entries + 56 * i, "Q", character)
        self.character(self.wolf, 10000, (1, 2, 3), 50, (0, 90), -1.25)
        self.character(self.normal, 1110800, (4, -5, 6), 80, (40, 110), 0.5)
        self.character(self.tomoe, 1110801, (7, 8, -9), 60, (120, 120), 0.0)
        self.reader = game._Reflection(self.read, self.base)

    def put(self, address, fmt, *values):
        self.cells.update(enumerate(struct.pack("<" + fmt, *values), address))

    def gauge(self, slot, name, shown=0):
        self.put(self.menu + 0x2E10 + slot * 0xA8, "ii", name, shown)

    def character(self, ptr, identity, xyz, hp, posture, rotation):
        self.put(ptr + 0x1A24, "I", identity)
        self.put(ptr + 0x1FF8, "Q", ptr + 0x3000)
        self.put(ptr + 0x3018, "Q", ptr + 0x4000)
        self.put(ptr + 0x3068, "Q", ptr + 0x5000)
        self.put(ptr + 0x4130, "ii", hp, 100)
        self.put(ptr + 0x4138, "16s", b"\xa5" * 16)
        self.put(ptr + 0x4148, "ii", *posture)
        self.put(ptr + 0x5074, "f", rotation)
        self.put(ptr + 0x5078, "8s", b"\xa5" * 8)
        self.put(ptr + 0x5080, "3f", *xyz)

    def read(self, address, size):
        self.calls.append((address, size))
        try:
            value = bytes(self.cells[i] for i in range(address, address + size))
        except KeyError:
            raise game.NoState("read_failed") from None
        for changed in tuple(self.changes):
            if address <= changed < address + size:
                self.cells.update(enumerate(self.changes.pop(changed), changed))
        return value


class ReflectionTests(unittest.TestCase):
    def test_two_forms_and_optional_empty_slots(self):
        scene = Scene()
        self.assertEqual(scene.reader.sample(), dict(
            state_tick=42, target_id=1110800, wolf_xyz=(1, 2, 3), enemy_xyz=(4, -5, 6),
            wolf_hp=50, wolf_max_hp=100, enemy_hp=80, enemy_max_hp=100,
            wolf_posture=0, wolf_max_posture=90, wolf_rotation=-1.25,
            enemy_posture=40, enemy_max_posture=110, enemy_rotation=0.5))
        scene.gauge(0, 907100, -1)
        scene.gauge(1, 907110)
        second = scene.reader.sample()
        self.assertEqual((second["target_id"], second["enemy_xyz"], second["enemy_hp"]),
                         (1110801, (7, 8, -9), 60))
        self.assertEqual((second["enemy_posture"], second["enemy_max_posture"],
                          second["enemy_rotation"]), (120, 120, 0.0))

    def test_extended_fields_do_not_add_normal_read_calls(self):
        scene = Scene()
        scene.reader.sample()
        for chr_ptr in (scene.wolf, scene.normal):
            blocks = [(addr - chr_ptr, size) for addr, size in scene.calls
                      if chr_ptr + 0x4000 <= addr < chr_ptr + 0x6000]
            self.assertEqual(blocks, [(0x4130, 32), (0x5074, 24)] * 2)

    def test_invalid_posture_is_unknown_without_losing_rotation_or_health(self):
        for posture in ((-1, 80), (81, 80), (0, 0), (0, -1)):
            with self.subTest(posture=posture):
                scene = Scene()
                scene.put(scene.normal + 0x4148, "ii", *posture)
                got = scene.reader.sample()
                self.assertIsNone(got["enemy_posture"])
                self.assertIsNone(got["enemy_max_posture"])
                self.assertEqual((got["enemy_rotation"], got["enemy_hp"]), (0.5, 80))
                self.assertEqual(got["wolf_max_posture"], 90)

    def test_rotation_is_raw_and_invalid_only_when_outside_supported_range(self):
        for rotation in (float("nan"), float("inf"), -8.5, 7.01, -7.0, 7.0):
            with self.subTest(rotation=rotation):
                scene = Scene()
                scene.put(scene.wolf + 0x5074, "f", rotation)
                got = scene.reader.sample()
                self.assertEqual(got["wolf_rotation"], rotation if abs(rotation) <= 7 else None)
                self.assertEqual((got["wolf_xyz"], got["wolf_posture"]), ((1, 2, 3), 0))
                self.assertEqual(got["enemy_rotation"], 0.5)

    def test_unreadable_optional_blocks_fall_back_without_stale_values(self):
        scene = Scene()
        original = scene.reader.sample()
        del scene.cells[scene.wolf + 0x414C]
        del scene.cells[scene.normal + 0x5074]
        scene.put(scene.wolf + 0x4130, "i", 45)
        scene.put(scene.normal + 0x5080, "3f", 7, 8, 9)
        self.assertEqual(scene.reader.sample(), dict(
            original, wolf_posture=None, wolf_max_posture=None, enemy_rotation=None,
            wolf_hp=45, enemy_xyz=(7, 8, 9)))
        del scene.cells[scene.wolf + 0x4130]
        with self.assertRaisesRegex(game.NoState, "read_failed"):
            scene.reader.sample()

    def test_requires_reflection_with_one_visible_known_gauge(self):
        scene = Scene()
        scene.reader.sample()
        scene.put(scene.flags + 0x220, "I", 0)
        with self.assertRaisesRegex(game.NoState, "outside_reflection"):
            scene.reader.sample()
        self.assertIsNone(scene.reader.cached)
        scene.put(scene.flags + 0x220, "I", 1)
        for shown in (-1, 0):
            scene.gauge(0, 907100, shown)
            scene.gauge(1, 907110, shown)
            with self.subTest(shown=shown), self.assertRaisesRegex(game.NoState, "no_unique_gauge"):
                scene.reader.sample()

    def test_changes_during_sample_discard_both_positions(self):
        for addr, replacement, reason in (
            (Scene.world + 0x678, struct.pack("<I", 43), "crossed_tick"),
            (Scene.wolf + 0x5080, struct.pack("<3f", 1, 2, 4), "unstable_state"),
            (Scene.normal + 0x4130, struct.pack("<ii", 79, 100), "unstable_state"),
            (Scene.normal + 0x4148, struct.pack("<i", 39), "unstable_state"),
            (Scene.wolf + 0x414C, struct.pack("<i", 101), "unstable_state"),
            (Scene.wolf + 0x5074, struct.pack("<f", -0.5), "unstable_state"),
            (Scene.normal + 0x5074, struct.pack("<f", float("nan")), "unstable_state"),
            (Scene.world + 0x88, struct.pack("<Q", Scene.tomoe), "changed_character"),
            (Scene.entries + 56, struct.pack("<Q", Scene.tomoe), "changed_character"),
            (Scene.normal + 0x1A24, struct.pack("<I", 1110801), "changed_character"),
        ):
            with self.subTest(address=addr):
                scene = Scene()
                scene.reader.sample()
                scene.changes[addr] = replacement
                with self.assertRaisesRegex(game.NoState, reason):
                    scene.reader.sample()
                if reason == "changed_character":
                    self.assertIsNone(scene.reader.cached)

    def test_unavailable_or_impossible_states_are_skipped(self):
        for addr, fmt, values, reason in (
            (Scene.world + 0x1C8, "I", (65,), "invalid_set_count"),
            (Scene.group, "I", (4097,), "invalid_character_count"),
            (Scene.group, "I", (0,), "character_absent"),
            (Scene.world + 0x88, "Q", (Scene.normal,), "changed_character"),
            (Scene.group + 8, "Q", (0,), "unloaded"),
            (Scene.group + 8, "Q", (Scene.entries + 1,), "unloaded"),
            (Scene.normal + 0x4130, "ii", (0, 100), "inactive_character"),
            (Scene.wolf + 0x4130, "ii", (101, 100), "inactive_character"),
            (Scene.normal + 0x5080, "3f", (float("nan"), 1, 1), "invalid_xyz"),
            (Scene.wolf + 0x5080, "3f", (1, float("inf"), 1), "invalid_xyz"),
            (Scene.wolf + 0x5080, "3f", (1, 1, -1e6), "invalid_xyz"),
        ):
            with self.subTest(reason=reason, values=values):
                scene = Scene()
                scene.put(addr, fmt, *values)
                with self.assertRaisesRegex(game.NoState, reason):
                    scene.reader.sample()

    def test_read_failure_never_reuses_cached_result(self):
        scene = Scene()
        scene.reader.sample()
        del scene.cells[scene.wolf + 0x5080]
        with self.assertRaisesRegex(game.NoState, "read_failed"):
            scene.reader.sample()
        self.assertIsNone(scene.reader.cached)


class InstallationTests(unittest.TestCase):
    def test_digest_and_character_gauge_mapping(self):
        directory = MagicMock()
        executable = (directory / "sekiro.exe").resolve.return_value
        executable.open.side_effect = lambda mode: BytesIO(b"checked")
        event_file = Mock()
        event_file.read_bytes.return_value = bytes(76) + zlib.compress(b"event")
        commands = [(2003, 11, struct.pack("<4i", 1, character, 0, name))
                    for name, character in ((907100, 1110800), (907110, 1110801))]
        with (patch.object(game.sys, "platform", "win32"),
              patch("portable.prepare.active_cache", return_value=None),
              patch.object(game.loop, "GAME", directory),
              patch.object(game.loop, "GAME_SHA", hashlib.sha256(b"checked").hexdigest()),
              patch.object(game.loop, "OUTPUT", event_file),
              patch.object(game.loop, "verify") as verify,
              patch.object(game.loop, "decode", return_value=([(0, 0, commands)], None))):
            self.assertIs(game.check_installation(), executable)
            verify.assert_called_once_with(event_file.read_bytes.return_value)
            commands.pop()
            with self.assertRaises(ValueError):
                game.check_installation()
            executable.open.side_effect = lambda mode: BytesIO(b"different build")
            with self.assertRaises(ValueError):
                game.check_installation()
            self.assertEqual(verify.call_count, 2)


class WindowBindingTests(unittest.TestCase):
    def setUp(self):
        self.window = Mock()
        self.window.foreground.return_value = 12
        self.path = Path(__file__).resolve()
        self.installation = self.enterContext(patch.object(game, "check_installation", return_value=self.path))
        self.factory = self.enterContext(patch.object(game, "_WinAPI"))
        self.api = self.factory.return_value
        self.api.window_pid.return_value = 123
        self.api.open.return_value = 456

        def image(handle, flags, buf, size):
            buf.value = str(self.path)
            return True

        def modules(handle, module, size, needed):
            module._obj.value = Scene.base
            needed._obj.value = size
            return True

        self.api.image.side_effect = image
        self.api.modules.side_effect = modules

    def test_verification_and_foreground_are_required_before_open(self):
        self.installation.side_effect = ValueError("unverified installation")
        with self.assertRaises(ValueError):
            game.Sekiro106(self.window)
        self.factory.assert_not_called()
        self.installation.side_effect = None
        self.window.foreground.return_value = None
        self.api.window_pid.side_effect = OSError("no window")
        with self.assertRaises(OSError):
            game.Sekiro106(self.window)
        self.api.window_pid.assert_called_once_with(None)
        self.api.open.assert_not_called()

    def test_another_installation_or_missing_module_closes_handle(self):
        expected = self.path
        self.path = expected.parent
        with self.assertRaises(ValueError):
            game.Sekiro106(self.window)
        self.api.close.assert_called_once_with(456)
        self.api.modules.assert_not_called()
        self.api.close.reset_mock()
        self.path = expected
        self.api.modules.side_effect = None
        self.api.modules.return_value = True  # No module address returned.
        with self.assertRaises(OSError):
            game.Sekiro106(self.window)
        self.api.close.assert_called_once_with(456)
        self.api.read.assert_not_called()

    def test_read_only_access_and_pid_change_abort(self):
        with self.assertRaises(OSError):
            with game.Sekiro106(self.window) as reader:
                self.api.window_pid.assert_called_once_with(12)
                self.api.open.assert_called_once_with(0x0410, False, 123)
                self.api.window_pid.return_value = 124
                reader.sample()
        self.api.read.assert_not_called()
        reader.close()
        self.api.close.assert_called_once_with(456)

    def test_short_or_failed_read(self):
        with game.Sekiro106(self.window) as reader:
            for success in (False, True):
                self.api.read.return_value = success  # Zero bytes copied.
                with self.assertRaisesRegex(game.NoState, "read_failed"):
                    reader.sample()
        self.api.close.assert_called_once_with(456)

    def test_focus_loss_before_or_during_read_discards_sample(self):
        scene = Scene()

        def read(handle, address, target, size, actual):
            target.raw = scene.read(address, size)
            actual._obj.value = size
            return True

        self.api.read.side_effect = read
        with game.Sekiro106(self.window) as reader:
            self.window.foreground.return_value = None
            with self.assertRaisesRegex(game.NoState, "focus_lost"):
                reader.sample()
            self.api.read.assert_not_called()
            self.window.foreground.side_effect = [12, 99, 12, 12]
            with self.assertRaisesRegex(game.NoState, "focus_lost"):
                reader.sample()
            self.api.read.assert_called()
            self.assertEqual(reader.sample()["target_id"], 1110800)
        self.api.close.assert_called_once_with(456)


if __name__ == "__main__":
    unittest.main()

"""Read-only teacher observations for a selected local PC 1.06 reflection.

Field references and their exact source revisions are recorded in teacher_training.md.
The only supported process is the verified installed game owning the Sekiro window.
"""

import ctypes as ct
from ctypes import wintypes as wt
import hashlib
import math
from pathlib import Path
import struct
import sys
import zlib

from training_mod import loop_check as loop
from . import encounters
from .state_features import checked_posture, checked_rotation


# The reflection event 2003[11] selects which character owns the visible gauge.
GAUGES = {name:entity for entity,name in encounters.BY_KEY[encounters.DEFAULT].actors}
GAME_DATA = 0x3D5AAC0  # GameDataMan + 0xC0 is the most recent boss, not a presence flag.
WORLD = 0x3D7A1E0
MENU = 0x3D67408
FLAGS = 0x3D55FE8

# SekiroTool ChrDataOffsets/ChrPhysicsOffsets, also in coop posture.rs/game.rs.
# Each block includes fields we already sample. Padding is never interpreted.
_VITALS = struct.Struct("<ii16xii")   # HP pair at +0x130, remaining posture pair at +0x148
_TRANSFORM = struct.Struct("<f8x3f")  # raw facing at +0x74, XYZ at +0x80


class NoState(Exception):
    """A transient gap. Never substitute a previous character or position."""


def check_installation(boss=encounters.DEFAULT):
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise OSError("采集需要 64 位 Windows 和 64 位 Python。")
    from portable.prepare import active_cache
    cache = active_cache()
    game = loop.GAME
    if cache is not None:
        from portable.player import find_game
        game = find_game()
    path = (game / "sekiro.exe").resolve(strict=True)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != loop.GAME_SHA:
            raise ValueError("游戏文件与本机已核对的 PC 1.06 版本不符。")
    if boss!=encounters.AUTO and boss not in encounters.BY_KEY:
        raise ValueError("未知的再战。")
    from portable import game_practice
    if game_practice.selected(cache):
        game_practice.verify_profile(cache, game)
        return path
    event = loop.OUTPUT
    if cache is not None:
        practice = cache / "loop"
        event = practice / "event" / event.name
    else:
        practice = None
    if boss!=encounters.DEFAULT:
        from training_mod.reflection_loop import verify_package
        if practice is not None:
            verify_package(practice)
        else:
            verify_package()
        return path
    blob = event.read_bytes()
    loop.verify(blob)
    events, _ = loop.decode(zlib.decompress(blob[76:]))
    gauges = set()
    for _, _, commands in events:
        for bank, index, payload in commands:
            if (bank, index) == (2003, 11):
                enabled, character, slot, name = struct.unpack("<4i", payload)
                if enabled and slot == 0:
                    gauges.add((name, character))
    if gauges != set(GAUGES.items()):
        raise ValueError("再战事件中的血条与角色对应关系已改变。")
    return path


class _WinAPI:
    def __init__(self):
        user, kernel = (ct.WinDLL(dll, use_last_error=True) for dll in ("user32", "kernel32"))
        def bind(lib, name, result, *args):
            f = getattr(lib, name)
            f.argtypes, f.restype = args, result
            return f
        count = ct.POINTER(wt.DWORD)
        self.pid = bind(user, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, count)
        self.open = bind(kernel, "OpenProcess", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
        self.close = bind(kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
        self.image = bind(kernel, "QueryFullProcessImageNameW", wt.BOOL, wt.HANDLE, wt.DWORD,
                          wt.LPWSTR, count)
        self.modules = bind(kernel, "K32EnumProcessModules", wt.BOOL, wt.HANDLE,
                            ct.POINTER(wt.HMODULE), wt.DWORD, count)
        self.read = bind(kernel, "ReadProcessMemory", wt.BOOL, wt.HANDLE, wt.LPCVOID,
                         wt.LPVOID, ct.c_size_t, ct.POINTER(ct.c_size_t))

    def window_pid(self, hwnd):
        pid = wt.DWORD()
        if not hwnd or not self.pid(hwnd, ct.byref(pid)) or not pid.value:
            raise OSError("游戏窗口已关闭。")
        return pid.value


class Sekiro106:
    """An exact-window, exact-build reader. No game writes or injected code."""

    def __init__(self, window, *, boss=encounters.DEFAULT):
        expected = check_installation() if boss==encounters.DEFAULT else check_installation(boss)
        self.boss = boss
        self.auto_route = boss==encounters.AUTO
        self.api = _WinAPI()
        self.window = window
        self.hwnd = window.foreground()
        self.pid = self.api.window_pid(self.hwnd)
        # PROCESS_QUERY_INFORMATION | PROCESS_VM_READ
        self.handle = self.api.open(0x0410, False, self.pid)
        if not self.handle:
            raise ct.WinError(ct.get_last_error())
        try:
            buf = ct.create_unicode_buffer(32768)
            size = wt.DWORD(len(buf))
            if not self.api.image(self.handle, 0, buf, ct.byref(size)):
                raise ct.WinError(ct.get_last_error())
            if Path(buf.value).resolve(strict=True) != expected:
                raise ValueError("前台窗口不属于已校验的只狼安装。")
            from portable import game_practice, prepare
            self.runtime = game_practice.selected(prepare.active_cache())
            self.loaded = None
            if self.runtime:
                game_practice.snapshot(self.pid).validate()
            module, needed = wt.HMODULE(), wt.DWORD()
            if not self.api.modules(self.handle, ct.byref(module), ct.sizeof(module), ct.byref(needed)):
                raise ct.WinError(ct.get_last_error())
            if not module.value or needed.value < ct.sizeof(module):
                raise OSError("无法确认游戏主模块。")
            self._world = _Reflection(self._read, module.value, boss=boss)
        except BaseException:
            self.close()
            raise

    def _read(self, address, size):
        buf, actual = ct.create_string_buffer(size), ct.c_size_t()
        if not self.api.read(self.handle, address, buf, size, ct.byref(actual)) or actual.value != size:
            raise NoState("read_failed")
        return buf.raw

    def sample(self):
        if self.api.window_pid(self.hwnd) != self.pid:
            raise OSError("游戏窗口已更换，请重新开始采集。")
        if self.window.foreground() != self.hwnd:
            raise NoState("focus_lost")
        state = self._world.sample()
        if self.runtime:
            boss = encounters.key(state["target_id"])
            if self.loaded != boss:
                from portable import game_practice
                game_practice.snapshot(self.pid).validate(boss)
                self.loaded = boss
        if self.window.foreground() != self.hwnd:
            raise NoState("focus_lost")
        return state

    def pin(self, boss):
        """Once routed this handle cannot be assigned to another encounter."""
        if self.boss!=encounters.AUTO or boss not in encounters.TARGETS:
            raise ValueError("未确认的再战或已锁定对手。")
        self._world.boss = self.boss = boss
        self._world.cached = None

    def close(self):
        if self.handle:
            self.api.close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Reflection:
    """Keep one selected encounter for the entire lifetime of a reader."""

    def __init__(self, read, base, *, boss=encounters.DEFAULT):
        self.read, self.base = read, base
        if boss!=encounters.AUTO and boss not in encounters.TARGETS:
            raise ValueError("未支持的再战。")
        self.boss = boss
        self.include_gauge = boss == encounters.AUTO
        self.cached = None
        self.companions = {}
        self.searched_at = 0

    def _u32(self, address):
        return struct.unpack("<I", self.read(address, 4))[0]

    def _ptr(self, address, *, optional=False):
        value = struct.unpack("<Q", self.read(address, 8))[0]
        if not value and optional:
            return 0
        if not 0x10000 <= value < 2**47 or value % 8:
            raise NoState("unloaded")
        return value

    def _scene(self):
        flags = self._ptr(self.base + FLAGS)
        if self._u32(flags + 0x220) != 1:
            raise NoState("outside_reflection")
        menu = self._ptr(self.base + MENU)
        active = []
        for slot in range(3):
            name, shown = struct.unpack("<ii", self.read(menu + 0x2E10 + slot * 0xA8, 8))
            if shown==-1 or name not in encounters.BY_GAUGE:
                continue
            candidates = encounters.BY_GAUGE[name]
            if self.boss!=encounters.AUTO and all(encounters.key(ch)!=self.boss for ch in candidates):
                raise NoState("different_boss")
            active.append(name)
        if len(active) != 1:
            raise NoState("no_unique_gauge")
        world = self._ptr(self.base + WORLD)
        gauge = active[0]
        candidates = encounters.BY_GAUGE[gauge]
        hint = None
        if len(candidates)>1:
            try:
                last = self._u32(self._ptr(self.base + GAME_DATA) + 0xC0)
                if last in candidates:
                    hint = last
            except NoState:
                pass  # Only a hint. It cannot override a missing character.
        return world, self._ptr(world + 0x88), gauge, hint

    def _find_enemy(self, world, gauge, hint):
        candidates = encounters.BY_GAUGE[gauge]
        extras = {ch for target in candidates for ch in encounters.GAUGE_OWNERS[target].allies}
        self.companions.clear()
        found = []
        # Each loaded character set owns an array of 56-byte entries.
        count = self._u32(world + 0x1C8)
        if count > 64:
            raise NoState("invalid_set_count")
        for i in range(count):
            group = self._ptr(world + 0x1D0 + 24 * i, optional=True)
            if not group:
                continue
            n = self._u32(group)
            if not n:
                continue
            if n > 4096:
                raise NoState("invalid_character_count")
            entries = self._ptr(group + 8)
            for j in range(n):
                slot = entries + 56 * j
                character = self._ptr(slot, optional=True)
                if not character:
                    continue
                target = self._u32(character + 0x1A24)
                if target in extras:
                    self.companions[target] = slot,character
                if target not in candidates:
                    continue
                if len(candidates)==1 and not extras:
                    return target,slot,character
                found.append((target,slot,character))
        if not found:
            raise NoState("character_absent")
        if len(found)>1:
            # Stage changes can have both forms loaded. Never resolve two
            # distinct fights using the possibly stale "last boss" field.
            if len({encounters.key(ch) for ch,_,_ in found})>1:
                raise NoState("ambiguous_target")
            alive = []
            for row in found:
                try:
                    self._character(row[2])
                except NoState as exc:
                    if str(exc)!="inactive_character":
                        raise
                else:
                    alive.append(row)
            found = alive if len(alive)==1 else [row for row in alive if row[0]==hint]
            if len(found)!=1:
                raise NoState("ambiguous_target")
        return found[0]

    def _auxiliary(self, fight, wolf):
        """Read loaded individuals synchronously, never borrow last tick's coordinates."""
        actors = {}
        for entity in fight.allies:
            if entity not in self.companions:
                continue
            slot,character = self.companions[entity]
            if self._ptr(slot)!=character or character==wolf or self._u32(character+0x1A24)!=entity:
                raise NoState("changed_character")
            try:
                actors[entity] = self._character(character)
            except NoState as exc:
                if str(exc) not in ("inactive_character","unloaded"):
                    raise
        return actors

    def _character(self, character):
        modules = self._ptr(character + 0x1FF8)
        data = self._ptr(modules + 0x18)
        physics = self._ptr(modules + 0x68)
        # On an unreadable extended block, try only the original required fields.
        try:
            hp, maximum, posture, max_posture = _VITALS.unpack(self.read(data + 0x130, _VITALS.size))
            posture, max_posture = checked_posture(posture, max_posture)
        except NoState as exc:
            if str(exc) != "read_failed":
                raise
            hp, maximum = struct.unpack("<ii", self.read(data + 0x130, 8))
            posture = max_posture = None
        if not 0 < hp <= maximum:
            raise NoState("inactive_character")
        try:
            rotation, x, y, z = _TRANSFORM.unpack(self.read(physics + 0x74, _TRANSFORM.size))
            xyz = (x, y, z)
            rotation = checked_rotation(rotation)
        except NoState as exc:
            if str(exc) != "read_failed":
                raise
            xyz = struct.unpack("<3f", self.read(physics + 0x80, 12))
            rotation = None
        if not all(math.isfinite(value) and abs(value) < 1e6 for value in xyz):
            raise NoState("invalid_xyz")
        return dict(xyz=xyz, hp=hp, max_hp=maximum, posture=posture,
                    max_posture=max_posture, rotation=rotation)

    def sample(self):
        try:
            scene = self._scene()
            world, wolf, gauge, hint = scene
            if not self.cached or self.cached[0] != scene:
                self.cached = scene, *self._find_enemy(world, gauge, hint)
                self.searched_at = None
            _, target, slot, enemy = self.cached
            fight = encounters.GAUGE_OWNERS[target]
            if self.boss!=encounters.AUTO and fight.key!=self.boss:
                raise NoState("different_boss")
            tick = self._u32(world + 0x678)
            if self.searched_at is None:
                self.searched_at = tick
            elif (fight.allies and len(self.companions)<len(fight.allies)
                  and (tick-self.searched_at)%2**32>=120):
                # Rescan a partially populated set only every 120 updates.
                if self._find_enemy(world,gauge,hint)!=(target,slot,enemy):
                    raise NoState("changed_character")
                self.searched_at = tick
            if self._ptr(slot) != enemy or self._u32(enemy + 0x1A24) != target or enemy == wolf:
                raise NoState("changed_character")
            player = self._character(wolf)
            others = self._auxiliary(fight,wolf) if fight.allies else {}
            observed = target
            if fight.kind=="puzzle":
                if not others:
                    raise NoState("character_absent")
                # The gauge is a progress counter. Use an actual living monkey
                # for HP and position. A change of individual opens a new track.
                observed = min(others,key=lambda ch:math.dist(player["xyz"],others[ch]["xyz"]))
                boss = others[observed]
            else:
                boss = self._character(enemy)
            # A world update counter is not a transactional lock. Recheck all
            # fields to catch changes inside one world update.
            if (player!=self._character(wolf)
                    or (observed==target and boss!=self._character(enemy))
                    or (fight.allies and others!=self._auxiliary(fight,wolf))):
                raise NoState("unstable_state")
            if scene != self._scene() or self._ptr(slot) != enemy or self._u32(enemy + 0x1A24) != target:
                raise NoState("changed_character")
            if self._u32(world + 0x678) != tick:
                raise NoState("crossed_tick")
            state = dict(state_tick=tick, target_id=observed)
            if self.include_gauge:
                # Keep recording the confirmed gauge after selection pins the encounter.
                state["gauge_id"] = gauge
            if fight.allies:
                state["gauge_target_id"] = target
                state["loaded_others"] = [dict(entity_id=ch,xyz=values["xyz"],hp=values["hp"])
                                          for ch,values in others.items() if ch!=observed]
            for side, values in (("wolf", player), ("enemy", boss)):
                state.update({f"{side}_{name}": value for name, value in values.items()})
            return state
        except NoState as exc:
            if str(exc) not in ("unstable_state", "crossed_tick"):
                self.cached = None
            raise

"""Transform explicit loose files or a previously verified local R3 set, never a game install."""
from dataclasses import dataclass
from pathlib import Path
import shutil
from zipfile import BadZipFile

from enemy_weapon_checker.solid import purple_dds
from training_mod import assemble, reflection_loop as maps
from . import practice_tools
from .versions import digest, verify

APP = Path(__file__).resolve().parents[1]
HELD = APP / "enemy_weapon_checker/held-surfaces.txt"
HELD_SHA = "0c04a3e60be0de856d44c8368317e67a66550bbd7d5323ddfcaf713dad414865"
INVENTORY = Path(__file__).with_name("recipe.sha256")
INVENTORY_SHA = "bc37cecbc62807f77c440770af7736ffe9179c02c27b2ae8f3603bfffacb601f"
VISUAL = "package-monk-front"
EVENTS = "loop"
MAX_FILE = 96 * 1024**2
TEMPLATE = "chr/c9001.chrbnd.dcx"
SYSTEM = "other/systex.tpf.dcx"


def inventory():
    lines = verify(INVENTORY, INVENTORY_SHA).read_text(encoding="ascii").splitlines()
    return {name: digest for digest, name in (line.split() for line in lines)}


def regular(path, max_bytes=MAX_FILE):
    if (path.is_symlink() or path.resolve() != path or not path.is_file()
            or not 0 < path.stat().st_size <= max_bytes):
        raise ValueError(f"缺少本机素材，或文件不安全。{path.name}")
    return path


def _copy(path, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with path.open("rb") as source, target.open("xb") as out:
        shutil.copyfileobj(source, out)


def _visual_names(manifest):
    return {key[6:]: h for key, h in manifest.items() if key.startswith("built/")}


def _markers():
    markers = {}
    for row in verify(HELD, HELD_SHA).read_text(encoding="ascii").splitlines():
        name, digest, *_ = row.split()
        if len(name) != 5 or name[0] != "c" or not name[1:].isdigit():
            raise ValueError("标色清单中的角色编号无效。")
        markers[f"chr/{name}.chrbnd.dcx"] = digest
    if len(markers) != 63:
        raise ValueError("请完整解压程序，标色清单应覆盖 63 个模型。")
    return markers


@dataclass(frozen=True)
class Inputs:
    root: Path
    visual: Path
    stage: str
    events: Path
    format: str


@dataclass(frozen=True)
class Steps:
    purple: tuple
    wolf: tuple
    front: tuple
    copy: tuple
    texture: bool
    events: tuple

    @property
    def compiler(self):
        return bool(self.purple or self.wolf or self.texture or self.front or "compressed" in self.events)


def source_names():
    """The exact loose-file input list, independent of any installed game or player data."""
    return sorted([*_visual_names(inventory()), TEMPLATE, *("event/" + f.file for f in maps.ALL)])


def inspect(folder):
    """Recognize documented directory shapes only. No recursive drive or profile search."""
    if not folder.is_dir() or folder.resolve() != folder or folder.is_symlink():
        return None
    if (folder / "chr").is_dir() and (folder / "parts").is_dir() and (folder / "other").is_dir():
        visual, stage = folder, "original"
    else:
        options = (folder, folder / "training_mod", folder / "app/training_mod",
                   folder / "AiforSekiro/app/training_mod")
        parent = next((d for d in options if (d / VISUAL).is_dir() or (d / "package").is_dir()), None)
        if parent is None:
            return None
        stage = "front" if (parent / VISUAL).is_dir() else "base"
        visual = parent / (VISUAL if stage == "front" else "package")
    for path in dict.fromkeys((folder / "event", visual.parent / "event" if stage != "original" else folder / "event",
                               folder / "audit106", folder / ".build/training-loop/audit106")):
        if path.is_dir():
            kind = "raw" if (path / (maps.ALL[0].map_id + ".emevd")).is_file() else "compressed"
            return Inputs(folder, visual, stage, path, kind)
    if stage != "original" and (visual.parent / "loop/event").is_dir():
        return Inputs(folder, visual, stage, visual.parent / "loop/event", "practice")
    return None


def preflight(plan):
    """Classify each input by its fingerprint. Only hand unfinished files to the builder."""
    data = inventory()
    targets = _visual_names(data)
    markers = _markers()
    purple, wolf, front, copy, events, problems = [], [], [], [], [], []
    texture = False
    for name, expected in sorted(targets.items()):
        try:
            value = digest(regular(plan.visual / name))
        except (ValueError, OSError):
            problems.append(name)
            continue
        if value == expected:
            copy.append(name)
            continue
        if plan.stage != "front" and value == data.get("base/" + name):
            copy.append(name)
        elif plan.stage != "original":
            problems.append(name)
            continue
        elif name == SYSTEM and value == data[SYSTEM]:
            texture = True
        elif value == markers.get(name):
            purple.append(name)
        elif name.startswith("parts/") and (name not in data or value == data[name]):
            # Ten additional outfits have only their finished bytes pinned.
            wolf.append(name)
        else:
            problems.append(name)
            continue
        if Path(name).name in assemble.MONK_FRONT:
            front.append(Path(name).name)
    if purple:
        try:
            verify(regular(plan.visual / TEMPLATE), data[TEMPLATE])
        except (ValueError, OSError):
            problems.append(TEMPLATE)
    originals = maps.hashes()
    for fight in maps.ALL:
        raw = plan.events / (fight.map_id + ".emevd")
        try:
            if plan.format != "practice" and raw.is_file():
                verify(regular(raw, 8 * 1024**2), originals[fight.map_id])
                events.append("raw")
                continue
            value = digest(regular(plan.events / fight.file, 8 * 1024**2))
            if value == data["loop/event/" + fight.file]:
                events.append("practice")
            elif plan.format != "practice" and value == data["event/" + fight.file]:
                events.append("compressed")
            else:
                problems.append("event/" + fight.file)
        except (ValueError, OSError):
            problems.append("event/" + fight.file)
    if problems:
        raise ValueError(f"有 {len(problems)} 份素材缺失或版本不符。请核对 PC 1.06 文件。\n" +
                         "\n".join(problems))
    return Steps(tuple(purple), tuple(wolf), tuple(front), tuple(copy), texture, tuple(events))


def _visual(plan, steps, builder, work, target, report):
    if steps.purple or steps.texture:
        report(f"正在制作紫色武器。需标色的角色模型有 {len(steps.purple)} 份。")
        solid = work / "solid.dds"
        solid.write_bytes(purple_dds())
        rows = verify(HELD, HELD_SHA).read_text("ascii").splitlines(keepends=True)
        selected = work / "selected.txt"
        models = {Path(name).name.split(".")[0] for name in steps.purple}
        selected.write_bytes("".join(r for r in rows if r.split()[0] in models).encode("ascii"))
        builder.run("purple" if steps.texture else "purple-only", plan.visual, solid, selected, target,
                    work / "coverage.txt")
    if steps.wolf:
        report(f"正在制作透明狼的 {len(steps.wolf)} 份外观文件。")
        builder.run("wolf", plan.visual, target, *(Path(n).name.split(".")[0] for n in steps.wolf))
    if steps.copy:
        report(f"正在导入已校验的 {len(steps.copy)} 份外观文件。")
        for name in steps.copy:
            _copy(plan.visual / name, target / name)
    if steps.front:
        report("正在核对破戒僧握柄方向，只标记握柄箍到刀尖…")
        front = work / "grip"
        front.mkdir()
        builder.run("front", target / "chr", *(name.split(".")[0] for name in steps.front), cwd=front)
        for name in steps.front:
            verify(front / name, assemble.MONK_FRONT[name].hex()).replace(target / "chr" / name)
    assemble.verify_front(target)


def _maps(plan, steps, builder, work, target, report):
    report("正在从本机地图生成 19 个再战入口并核对 78 个练习事件…")
    raw = work / "maps"
    raw.mkdir()
    compressed = []
    for fight, kind in zip(maps.ALL, steps.events, strict=True):
        name = fight.map_id + ".emevd"
        if kind == "compressed":
            compressed.append(plan.events / fight.file)
        elif kind == "practice":
            base = maps.verify(fight, (plan.events / fight.file).read_bytes())
            (raw / name).write_bytes(base)
        else:
            _copy(plan.events / name, raw / name)
    if compressed:
        builder.run("events", *compressed, cwd=raw)
    maps.assemble(raw, target)
    if maps.verify_package(target) != 78:
        raise ValueError("连续再战事件数量不符。")


def generate(plan, steps, game, work, output, tools, fetch, report):
    builder = None
    if steps.compiler:
        verify(game / "oo2core_6_win64.dll", practice_tools.CODEC)
        try:
            dll = practice_tools.obtain_library(plan.root, tools, fetch)
        except BadZipFile as exc:
            raise ValueError("生成工具压缩包已损坏。") from exc
        report("正在准备本地生成工具…")
        builder = practice_tools.Builder(game, work / "compiler", dll)
    _visual(plan, steps, builder, work, output / VISUAL, report)
    _maps(plan, steps, builder, work, output / EVENTS, report)

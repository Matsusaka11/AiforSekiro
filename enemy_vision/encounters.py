"""Reflection identities and experience boundaries. No game or model I/O."""
from pathlib import Path

from training_mod.reflections import ALL, BY_ENTITY as GAUGE_OWNERS, BY_GAUGE, BY_KEY
from . import release_memory

AUTO = "auto"
DEFAULT = "genichiro"
MIBU = "monk"
NAMES = {f.key:f.title for f in ALL}
PRIMARY = {f.key:f.primary for f in ALL}
# The screen monkeys have a shared gauge entity, not a physical opponent.
# Each monkey is its own track but all four use the same encounter memory.
TARGETS = {f.key:(f.allies if f.kind=="puzzle" else f.targets) for f in ALL}
BY_ENTITY = {actor:f for f in ALL for actor in (*f.targets,*TARGETS[f.key])}
GENICHIRO,TOMOE = TARGETS[DEFAULT]
MONK,MONK_GAUGE = BY_KEY[MIBU].actors[0]
ROOT = release_memory.data_root()
WEIGHTS = release_memory.BASE / "outputs" if release_memory.PORTABLE else ROOT


def title(boss):
    return "自动识别再战对手" if boss==AUTO else NAMES[boss]


def key(target):
    if target not in BY_ENTITY:
        raise ValueError(f"未确认的再战角色 {target}，不能选择经验库。")
    return BY_ENTITY[target].key


def same_boss(expected, actual):
    return expected in BY_ENTITY and BY_ENTITY.get(actual) is BY_ENTITY[expected]


def bank(boss, outputs=None):
    if boss not in BY_KEY:
        raise ValueError("未支持的再战。")
    # R3 IDs denote complete swing cycles. Keep every previous database and
    # student in its own namespace, even if an ID happens to have the same name.
    directory = Path(ROOT if outputs is None else outputs)/"teacher-memory-r3"
    return directory if boss==DEFAULT else directory/boss


def bank_owner(folder, outputs=None):
    folder = Path(folder).resolve()
    root = bank(DEFAULT,outputs).resolve()
    if folder==root:
        return DEFAULT
    if folder.parent==root and folder.name in BY_KEY and folder.name!=DEFAULT:
        return folder.name
    raise ValueError("未确认所属敌人的经验库。")


def identify(frames):
    targets = {f["target_id"] for f in frames}
    bosses = {key(target) for target in targets}
    if len(bosses)!=1:
        raise ValueError("录像为空或混入其他敌人，拒绝更新经验。")
    boss = bosses.pop()
    if not targets.issubset(TARGETS[boss]):
        raise ValueError("共享血条角色没有可用的战斗坐标。")
    return boss


def check_destination(boss, *paths, outputs=None):
    """Guard both logical and actual destinations, including junctions on Windows."""
    base = bank(DEFAULT,outputs).absolute()
    primary = base.resolve()
    folder = bank(boss,outputs)
    expected = primary if boss==DEFAULT else primary/boss
    if primary!=base.parent.resolve()/base.name or folder.resolve()!=expected:
        raise ValueError("经验目录异常，不能链接到另一份经验。")
    for path in paths:
        if path is None:
            continue
        original = Path(path).absolute()
        dest = original.resolve()
        sealed = base.parent / release_memory.SOURCE_BASE
        if (original.is_relative_to(sealed) or dest.is_relative_to(sealed.resolve())
                or release_memory.BASE is not None and dest.is_relative_to(release_memory.BASE.resolve())):
            raise ValueError("封版经验只读，不允许写入。")
        legacy = base.parent/"teacher-memory"
        if original.is_relative_to(legacy) or dest.is_relative_to(legacy.resolve()):
            raise ValueError("原经验库仅供读取，R3 必须使用独立目录。")
        if original.is_relative_to(base) and dest!=primary/original.relative_to(base):
            raise ValueError("经验文件异常，不能链接到其他位置。")
        if dest.is_relative_to(primary):
            parts = dest.relative_to(primary).parts
            owner = parts[0].lower() if parts and parts[0].lower() in BY_KEY else DEFAULT
            if owner!=boss:
                raise ValueError("录像和经验目录对应不同的敌人，已停止写入。")
            if dest.is_file() and dest.stat().st_nlink>1:
                raise ValueError("经验库不能与其他文件共享硬链接。")


def check_recording(meta, frames, *destinations):
    boss = identify(frames)
    if meta.get("boss",boss)!=boss:
        raise ValueError("录制的敌人编号与场次配置不一致。")
    check_route(meta, boss)
    check_destination(boss,*destinations)
    return boss


def check_route(meta, boss):
    """The gauge alone cannot identify either Monk or Ape, or Tomoe."""
    route = meta.get("routing")
    cfg = meta.get("guard_test") or {}
    if route is not None:
        if (route.get("boss") != boss or route.get("map_id") != BY_KEY[boss].map_id
                or route.get("first_target") not in TARGETS[boss]):
            raise ValueError("录制路由、地图或开场目标不一致。")
    if (cfg.get("student_type") == "reflection_guard" or "reflection" in cfg
            or route and "reflection" in route):
        from .reflection_guard import check_recording as verify
        verify(meta)

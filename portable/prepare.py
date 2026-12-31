"""Install verified practice files under the player profile. Never alter the Steam tree."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from enemy_vision import release_memory
from training_mod import assemble, loop_check, reflection_loop
from . import game_practice as runtime, practice_recipe as recipe, practice_zip
from .versions import verify

MISSING_EXIT = 15
CACHE_ID = "pc106-r3-front-1"


class NeedSource(ValueError):
    """The game was found, but this installation does not expose the required assets."""


def installed(data):
    return data / "practice" / CACHE_ID


def active_cache():
    """A Core install always uses its own cache. Source may also use the old developer layout."""
    edition = release_memory.edition()
    if edition == "Local":
        return None
    data = release_memory.data_root()
    cache = installed(data)
    if edition == "Core" or cache.exists() or cache.is_symlink():
        _plain(cache.parent)
        _plain(cache)
        return cache
    return None


def _plain(root):
    if root.resolve() != root or root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        raise ValueError(f"练习资源目录禁止重定向。{root.name}")


def _disjoint(a, b):
    return not (a.is_relative_to(b) or b.is_relative_to(a))


def check_location(data, game):
    if not _disjoint(data, game.resolve()):
        raise ValueError("个人资料目录和游戏安装目录必须分开。")
    _plain(installed(data).parent)
    _plain(installed(data))


def _import_reference(plan, output):
    # Only a previously installed, verified Local edition can supply the old recognition reference.
    # Keep it OUTSIDE the two ME3 roots, and never look for arbitrary screenshots.
    if plan.stage != "front":
        return
    source = plan.visual.parent.parent / "baseline/warning.bin"
    if source.is_relative_to(plan.root) and source.exists():
        raw = release_memory.checked(recipe.regular(source, 1568), release_memory.GLYPH_SHA)
        with (output / "warning.bin").open("xb") as handle:
            handle.write(raw)


def verify_set(root):
    """No arbitrary files may reach the ME3 search roots, including hidden links."""
    _plain(root)
    reference = root / "warning.bin"
    if reference.exists() or reference.is_symlink():
        release_memory.checked(recipe.regular(reference, 1568), release_memory.GLYPH_SHA)
    expected = recipe.inventory()
    for sub in (recipe.VISUAL, recipe.EVENTS):
        folder = root / sub
        _plain(folder)
        if not folder.is_dir():
            raise ValueError("练习资源不完整，请选择本机素材重新生成。")
        for p in folder.rglob("*"):
            _plain(p)
            if p.is_dir():
                allowed = {"chr", "parts", "other"} if sub == recipe.VISUAL else {"event"}
                if p.parent != folder or p.name not in allowed:
                    raise ValueError(f"练习资源中发现额外目录。{p.name}")
                continue
            key = "built/" + p.relative_to(folder).as_posix() if sub == recipe.VISUAL else p.relative_to(root).as_posix()
            if key not in expected:
                raise ValueError(f"练习资源中发现额外文件。{p.name}")
            if sub == recipe.EVENTS:
                verify(recipe.regular(p, 8 * 1024**2), expected[key])
    count = len(assemble.verify_front(root / recipe.VISUAL))
    events = reflection_loop.verify_package(root / recipe.EVENTS)
    if count != 90 or events != 78:
        raise ValueError("练习包校验未通过。")
    return count, events


def locate(game, data, source=None):
    direct = source or os.getenv("AIFORSEKIRO_SOURCE")
    if direct:
        roots = [Path(os.path.abspath(Path(direct).expanduser()))]
    else:
        vendor = recipe.APP.parent if release_memory.PORTABLE else recipe.APP
        roots = [data / "sources", game, game / "unpacked", vendor / "sources"]
    for root in roots:
        plan = recipe.inspect(root)
        if plan is not None:
            return plan
        if direct and root.suffix.casefold() == ".zip" and root.is_file():
            return root
        for name in (practice_zip.LOCAL, practice_zip.SOURCES):
            if (root / name).is_file():
                return root / name
    if not direct and runtime.stock(game):
        return None
    if direct:
        raise NeedSource("无法识别所选的旧版素材。请检查目录，或重新选择游戏，使用自动准备。")
    raise NeedSource("找不到完整的 Steam PC 1.06 游戏文件。请在启动器中选择游戏，或核对游戏安装。")


@contextmanager
def _lock(root):
    """The operating system releases this lock even if the launcher exits unexpectedly."""
    name = root / ".build.lock"
    _plain(name)
    if name.exists() and (not name.is_file() or name.stat().st_nlink != 1):
        raise ValueError("请检查练习包的锁文件。")
    with name.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("另一个窗口正在生成练习资源，请稍后再试。") from exc
        yield


def _install(candidate, target):
    old = None
    if target.exists():
        _plain(target)
        if not target.is_dir():
            raise ValueError("练习资源路径已被其他文件占用。")
        old = target.with_name("previous-" + uuid4().hex)
        target.rename(old)
    try:
        candidate.rename(target)
    except OSError:
        if old and not target.exists():
            old.rename(target)
        raise
    return old


def prepare(game, *, source=None, fetch=False, report=print):
    """Find materials once, build in isolation and publish only a complete, checked pair."""
    game = game.resolve(strict=True)
    verify(game / "sekiro.exe", loop_check.GAME_SHA)
    data = release_memory.data_root()
    target = installed(data)
    parent = target.parent
    check_location(data, game)
    direct = source or os.getenv("AIFORSEKIRO_SOURCE")

    def reuse():
        if not target.exists():
            return False
        if runtime.selected(target):
            if direct:
                return False
            runtime.verify_profile(target, game)
            runtime.prepared(report)
            return True
        verify_set(target)
        report("已复用本机练习包。90 份外观文件、19 张地图、78 个事件均已核对。")
        return True

    if target.exists():
        try:
            if reuse():
                return target
        except (OSError, ValueError):
            report("已有练习配置未通过校验。将保留旧目录，重新检查本机环境。")
    plan = locate(game, data, source)
    report("正在检查本机安装。准备期间不会启动游戏或发送按键。")
    if plan is None:
        runtime.check_game(game)
        runtime.module()
    elif isinstance(plan, Path):
        if not _disjoint(parent, plan.resolve()):
            raise ValueError("请选择独立于练习缓存的素材 ZIP。")
    else:
        read_roots = ([plan.visual / name for name in ("chr", "parts", "other")]
                      if plan.stage == "original" else [plan.visual])
        if any(not _disjoint(parent, path) for path in [*read_roots, plan.events]):
            raise ValueError("请选择独立于练习缓存的输入目录。")
        steps = recipe.preflight(plan)
    parent.mkdir(parents=True, exist_ok=True)
    _plain(parent)
    with _lock(parent), TemporaryDirectory(prefix=".work-", dir=parent) as tmp:
        if target.exists():
            try:
                if reuse():
                    return target
            except (OSError, ValueError):
                pass
        work = Path(tmp)
        if plan is None:
            output = work / "practice"
            output.mkdir()
            (output / runtime.MARKER).write_bytes(runtime.marker_bytes())
            runtime.verify_profile(output, game)
            old = _install(output, target)
            if old:
                report(f"此前的目录已保留在 {old}")
            runtime.prepared(report)
            return target
        if isinstance(plan, Path):
            report("正在从本机 ZIP 读取清单内的素材。程序和脚本不会导入。")
            archive = plan
            plan = practice_zip.stage(archive, work / "inputs")
            steps = recipe.preflight(plan)
            if steps.compiler:
                # Only use an independently supplied, pinned tool outside the ZIP.
                from dataclasses import replace
                plan = replace(plan, root=archive.parent)
        output = work / "practice"
        output.mkdir()
        recipe.generate(plan, steps, game, work, output, parent, fetch, report)
        _import_reference(plan, output)
        verify_set(output)
        report("90 份外观文件、19 张地图、78 个练习事件校验通过。")
        old = _install(output, target)
        if old:
            report(f"此前的目录已保留在 {old}")
    report("已完成本机准备。原版游戏、个人录像与经验库均未改动。")
    return target

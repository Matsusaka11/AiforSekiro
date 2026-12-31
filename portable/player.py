"""Windows player entry point. No game, recording or live controls on startup."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from .versions import ME3, VERSION, WEIGHT_ARCHIVE, WEIGHTS, verify
from enemy_vision import release_memory as release

APP = release.APP
VISUAL = APP / "training_mod/package-monk-front"
EVENTS = APP / "training_mod/loop"
LOADER = APP / "me3/bin/me3.exe"


def application_runtime():
    if not release.PORTABLE or Path(sys.executable).resolve() != APP / "runtime/python.exe":
        raise ValueError("请从完整解压的 R3 Windows 目录启动。")
    # The official scikit-learn wheel already ships this dependency of CPU torch.
    # Keep the directory handle alive, including when torch is the first ML import.
    return os.add_dll_directory(str(APP / "runtime/packages/sklearn/.libs"))


def steam_paths():
    """Read only Steam install locations. No process or account data."""
    if sys.platform == "win32":
        import winreg
        for hive, key, name in (
                (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Valve\Steam", "InstallPath")):
            try:
                with winreg.OpenKey(hive, key) as handle:
                    yield Path(winreg.QueryValueEx(handle, name)[0])
            except OSError:
                pass
    for env in ("ProgramFiles(x86)", "ProgramFiles"):
        if env in os.environ:
            yield Path(os.environ[env]) / "Steam"


def libraries(steam):
    yield steam
    try:
        with (steam / "steamapps/libraryfolders.vdf").open(encoding="utf-8-sig") as stream:
            for line in stream:
                pair = re.fullmatch(r'\s*"(?:path|[0-9]+)"\s*"([^"]+)"\s*', line, re.I)
                if pair:
                    folder = Path(pair[1].replace("\\\\", "\\"))
                    if folder.is_absolute() and not str(folder).startswith("\\\\"):
                        yield folder
    except (OSError, UnicodeError):
        return


def find_game(given=None):
    path = given or os.getenv("SEKIRO_GAME_DIR")
    if path:
        folder = Path(path).expanduser()
        folder = folder.parent if folder.name.lower() == "sekiro.exe" else folder
        if not (folder / "sekiro.exe").is_file():
            raise ValueError("所选位置找不到 sekiro.exe，请重新选择游戏程序。")
        return folder.resolve()
    for steam in dict.fromkeys(steam_paths()):
        for folder in libraries(steam):
            candidate = folder / "steamapps/common/Sekiro"
            if (candidate / "sekiro.exe").is_file():
                return candidate.resolve()
    raise ValueError("没有自动找到 Steam 版《只狼》，请点击“选择游戏”并选择 sekiro.exe。")


def loader():
    for name, value in ME3.items():
        verify(APP / "me3" / name, value)
    proc = subprocess.run([LOADER, "--version"], capture_output=True, cwd=APP,
                          encoding="utf-8", timeout=15, check=True)
    if proc.stdout.strip() != "me3 0.13.0":
        raise ValueError("包内 ME3 版本异常。")
    print("ME3 0.13.0 已核对，使用包内加载器。")


def practice_paths():
    from .prepare import active_cache
    root = active_cache()
    if root is not None:
        return root / "package-monk-front", root / "loop"
    return VISUAL, EVENTS


def check_assets(*, game):
    from . import game_practice as runtime
    from training_mod.assemble import verify_front
    from training_mod.reflection_loop import verify_package
    from enemy_vision.exploration import Warning
    visual, events = practice_paths()
    if release.edition() == "Core" and runtime.selected(visual.parent):
        from training_mod import loop_check
        from .prepare import check_location
        check_location(release.data_root(), loop_check.GAME)
        runtime.verify_profile(visual.parent, loop_check.GAME)
        Warning()
        print("已核对 PC 1.06、自动练习组件与危字模型。实际效果在游戏加载时应用。")
        return
    if not visual.is_dir() or not events.is_dir():
        raise ValueError("缺少本机练习配置。请打开启动器自动准备，或运行 --prepare。")
    if release.edition() == "Core":
        from .prepare import check_location, verify_set
        from training_mod import loop_check
        if game:
            check_location(release.data_root(), loop_check.GAME)
            verify(loop_check.GAME / "sekiro.exe", loop_check.GAME_SHA)
        count, total = verify_set(visual.parent)
    else:
        count = len(verify_front(visual))
        if events.resolve() != events or any(p.is_symlink() or p.is_junction() for p in events.rglob("*")):
            raise ValueError("禁止重定向练习事件目录。")
        total = verify_package(events, game=game)
    detector = Warning()
    print("危字识别使用" + ("本机原版参考。" if detector.patterns else "便携数值模型。"))
    print(f"已核对 {count} 份正向紫色武器和透明狼资源、19 张地图、{total} 个练习事件及危字识别。")


def verify_bank():
    from examples.replay import read_weights
    info = release.manifest()
    for name, value in info["files"].items():
        verify(release.BASE / "experience" / name, value)
    with (release.BASE / "experience/ratings.csv").open(encoding="utf-8", newline="") as stream:
        from collections import Counter
        counts = Counter(row["boss"] for row in csv.DictReader(stream))
    if counts != {name: row["ratings"] for name, row in info["opponents"].items()}:
        raise ValueError("封版评分清单计数不一致。")
    archive = verify(release.BASE / WEIGHT_ARCHIVE, WEIGHTS)
    for name, data in read_weights(archive).items():
        if (release.BASE / name).read_bytes() != data:
            raise ValueError(f"封版模型与基准包不符。{name}")
    print(f"封版只读库已核对，共 33 场、{sum(counts.values()):,} 条评分。")


def replay():
    from examples.replay import main
    main(["--weights", str(verify(release.BASE / WEIGHT_ARCHIVE, WEIGHTS))])
    print("已逐帧复算永真片段，未连接游戏或发送按键。")


def training_probe():
    print("正在检查战后训练组件，首次加载可能较慢。", flush=True)
    from importlib.metadata import distributions
    variants = sorted(dist.metadata["Name"] for dist in distributions()
                      if (dist.metadata["Name"] or "").lower().startswith("opencv-"))
    if variants != ["opencv-python"]:
        raise ValueError("需要且只允许一个 opencv-python 运行库，请完整解压。")
    import numpy as np
    import torch
    from PIL import Image
    from enemy_vision import guard_finetune as tune, train_motion
    from enemy_vision.motion_student import INPUT_SIZE
    from enemy_vision.wgc import capture_class
    capture_class()
    Image.new("RGB", (2, 2))
    # Exercise both post-battle training paths on synthetic inputs. Never publish these results.
    rng = np.random.default_rng(72)
    y = (np.arange(32) % 3 == 1).astype(np.int32)
    with TemporaryDirectory(prefix="R3-train-") as temp:
        train_motion.train(rng.normal(size=(32, INPUT_SIZE)).astype(np.float32), y, ["self-test"],
                           "actions/groups/self-test", Path(temp) / "test.npz")
    x = rng.normal(size=(32, 12, 166)).astype(np.float32)
    future = np.full((32, 6), -1, np.int64)
    future[:, 0] = y
    rows = tune.Rows(x, y.astype(np.float32), np.ones(32, bool), future, np.full(32, 8000000),
                     np.arange(32), np.array([], dtype=np.int64))
    result, report = tune.fit(tune.initial_layers("emma"), rows, epochs=1)
    if (torch.version.cuda is not None or report["selected_epoch"] != 1
            or any(not np.isfinite(a).all() for layer in result for a in layer)):
        raise ValueError("CPU 训练组件未通过检查。")
    print(f"嵌入式 Python {sys.version.split()[0]}、WGC、图像处理、动作分组和 CPU 训练已通过。")


def self_test():
    print(f"AiforSekiro v{VERSION}  /  R3")
    with TemporaryDirectory(prefix="R3-probe-") as temp:
        os.environ["AIFORSEKIRO_DATA"] = str(Path(temp) / "offline")
        from enemy_vision import encounters, encounter_training, specialist_control
        from enemy_vision.exploration_learning import probabilities
        from enemy_vision.exploration_memory import motion_snapshot
        if encounters.ROOT != Path(temp).resolve() / "offline":
            raise ValueError("自检没有隔离到临时目录。")
        loader()
        verify_bank()
        for boss in release.SEEDED:
            count, ready = encounter_training.inspect(boss, verify_model=True)
            folder = encounters.bank(boss)
            view = motion_snapshot(folder / "exploration.sqlite3", folder / "motions.sqlite3",
                                   target=encounters.PRIMARY[boss])
            rate = probabilities(view["pooled"])["near"]["attack"]
            stats = release.summary(boss)
            if (count or not ready or rate != stats["near_attack_probability"]
                    or view["references"] != stats["references"]):
                raise ValueError("封版开场策略未能复原。")
            print(f"{encounters.title(boss)}　封版 {stats['registered']} 场，个人 0 场，近身基础出刀 {rate:.2%}")
        card, _ = specialist_control.choose("emma", "front", None, "specialist")
        if not card or card["model"] != release.EMMA_SHA:
            raise ValueError("永真专属防御未生效。")
        if release.edition() == "Local":
            check_assets(game=False)
        else:
            from enemy_vision.exploration import Warning
            Warning()
            if any(p.exists() for p in (VISUAL, EVENTS, release.BASE / "warning.bin")):
                raise ValueError("核心包内不应包含游戏衍生资源。")
            from .game_practice import module
            module()
            print("核心包的危字模型与自动练习组件已核对。离线自检不访问游戏。")
        replay()
        training_probe()
        if encounters.ROOT.exists():
            raise ValueError("离线检查意外写入了个人目录。")
        print("自检通过。整个过程没有启动游戏或写入玩家经验。")


def launch_args(game, *, executable=None, packages=None):
    from . import game_practice as runtime
    visual, events = packages or practice_paths()
    command = [str(executable or LOADER), "--crash-reporting=false", "launch", "-g", "sekiro",
               "--online=false", "--exe", str(game / "sekiro.exe")]
    if runtime.selected(visual.parent):
        return command + ["--native", str(runtime.verify_profile(visual.parent, game))]
    return command + ["--package", str(visual), "--package", str(events)]


def launch(game):
    # The loader may stay with the game for its lifetime. Do not keep the GUI's output pipes.
    process = subprocess.Popen(launch_args(game), cwd=APP / "me3", stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        status = process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        status = None
    if status:
        raise RuntimeError(f"ME3 启动失败（{status}）。请确认 Steam 正在运行且原版游戏已退出。")
    print("已向 ME3 发出离线练习启动请求。请在游戏中确认紫色武器和透明狼，再选择观察或实战。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    for action in ("locate", "data", "replay", "self-test", "list-sources", "prepare", "check", "dry-run", "launch",
                   "simulate", "live", "stop"):
        modes.add_argument("--" + action, dest="mode", action="store_const", const=action)
    parser.add_argument("--game", type=Path, help="sekiro.exe or its directory")
    parser.add_argument("--source", type=Path, help="PC 1.06 or R3 Local inputs, as a folder or ZIP")
    parser.add_argument("--fetch-tool", action="store_true", help="Allow a verified Yabber download for this preparation")
    parser.add_argument("--loaded", action="store_true", help="Include the running game's practice status with --check")
    args = parser.parse_args(argv)
    if args.loaded and args.mode != "check":
        parser.error("--loaded requires --check")
    if args.mode != "prepare" and (args.source or args.fetch_tool):
        parser.error("--source and --fetch-tool require --prepare")
    if args.mode == "list-sources":
        from .practice_recipe import source_names
        print("\n".join(source_names()))
        return 0
    if args.mode == "locate":
        print(find_game(args.game))
        return
    if args.mode == "stop":
        if not release.PORTABLE:
            raise ValueError("停止命令仅用于便携版。")
        from enemy_vision.teacher_stream import request_guard_stop
        request_guard_stop(release.data_root() / "teacher-live")
        print("已请求停止，等待录制或复盘结束。")
        return
    with application_runtime():
        return run(args)


def run(args):
    if args.mode == "self-test":
        return self_test()
    if args.mode == "data":
        print(release.data_root())
        return
    if args.mode == "replay":
        return replay()
    # Set before importing modules which cache paths at module initialization.
    game = find_game(args.game)
    os.environ["SEKIRO_GAME_DIR"] = str(game)
    print(f"游戏目录　{game}\n个人目录　{release.data_root()}", flush=True)
    loader()
    if args.mode == "prepare":
        # No game, capture or control callback is reachable from preparation.
        from . import prepare, practice_tools
        from enemy_vision.exploration import Warning
        verify_bank()
        if release.edition() == "Local":
            check_assets(game=True)
        else:
            try:
                prepare.prepare(game, source=args.source, fetch=args.fetch_tool)
            except practice_tools.NeedTool as exc:
                print(exc)
                return practice_tools.TOOL_EXIT
            except prepare.NeedSource as exc:
                print(exc)
                return prepare.MISSING_EXIT
            detector = Warning()
            print("危字识别使用" + ("本机原版参考。" if detector.patterns else "便携数值模型。"))
        return 0
    from . import game_practice as runtime, prepare
    if release.edition() == "Core" and not prepare.active_cache().exists() and runtime.stock(game):
        prepare.prepare(game)
    check_assets(game=True)
    verify_bank()
    if args.mode == "check" and getattr(args, "loaded", False) and runtime.selected(prepare.active_cache()):
        runtime.report_running()
    if args.mode == "dry-run":
        print(json.dumps(launch_args(game), ensure_ascii=False))
        print("仅显示启动计划，未启动游戏。")
        return
    if args.mode == "launch":
        return launch(game)
    from enemy_vision import teacher_live
    from enemy_vision.hud_window import font
    flags = ["--" + args.mode, "--marker", "front", "--specialist"]
    try:
        font(15)
        font(15, True)
    except OSError:
        print("未找到中文显示字体，本次关闭战斗悬浮窗。HUD disabled because Chinese fonts are unavailable.")
        flags.extend(["--hud", "off"])
    if args.mode == "live":
        print("实战控制已选择。前台确认交战后发送真实按键。", flush=True)
    teacher_live.main(flags)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("已停止。")
    except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error, subprocess.SubprocessError,
            BadZipFile, ImportError) as exc:
        sys.exit(f"无法继续。{exc}")

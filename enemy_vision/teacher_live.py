"""Acquire timestamped observations from one selected local practice session."""

import argparse
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

import cv2

from . import encounters, reflection_guard, release_memory
from .capture_health import empty_message, waiting_hint
from .sekiro106 import NoState, Sekiro106, _WinAPI, check_installation
from .teacher_stream import STOP_FILE, foreground_session, read_state, record, request_guard_stop
from .game_window import NS, SekiroWindow
from .wgc import ClientArea, capture_class, qpc_offset_ns


TRAINING_MOD = Path(__file__).resolve().parents[1] / "training_mod"
SHARED_TRAINING = TRAINING_MOD / "Shared-Guard.cmd"


def wait_for_fight(window, wait_seconds, *, clock=time.perf_counter_ns, sleep=time.sleep,
                   stop_requested=None):
    start = clock()
    deadline = None if wait_seconds is None else start + int(wait_seconds * NS)
    next_notice = start + 3 * NS
    reader = None
    reason = "no_foreground_game"
    pending = None
    try:
        while True:
            if stop_requested and stop_requested():
                if reader:
                    reader.close()
                return None, None
            hwnd = window.foreground()
            if hwnd and reader is not None and hwnd != reader.hwnd:
                # A game relaunched during the pre-fight wait must be verified
                # from scratch. An active recording never changes its HWND.
                reader.close()
                reader = pending = None
            if hwnd and reader is None:
                reader = Sekiro106(window, boss=encounters.AUTO)
            if reader and hwnd == reader.hwnd:
                try:
                    state = read_state(reader, clock)
                    if window.foreground() != hwnd:
                        raise NoState("focus_lost")
                    target, tick = state["target_id"], state["state_tick"]
                    if target not in encounters.BY_ENTITY:
                        raise NoState("ambiguous_target")
                    if pending and target == pending[0] and 0 < (tick - pending[1]) % 2**32 < 2**31:
                        return reader, state
                    pending = target, tick
                    reason = "confirming_boss"
                except NoState as exc:
                    pending = None
                    reason = str(exc)
            else:
                pending = None
                reason = "no_foreground_game"
            now = clock()
            if deadline is not None and now >= deadline:
                raise TimeoutError(f"未读到{encounters.title(encounters.AUTO)}再战的有效状态（{reason}）。"
                                   "请确认已进入再战、已显示敌人血条且游戏在前台。")
            if now >= next_notice:
                remaining = ("不限时等待。" if deadline is None else f"还可等待 {math.ceil((deadline-now)/NS)} 秒。")
                print(f"[等待游戏] {encounters.title(encounters.AUTO)}。{waiting_hint(reason)}。{remaining}", flush=True)
                next_notice = now + 15 * NS
            sleep(.1)
    except BaseException:
        if reader:
            reader.close()
        raise


def _guard_text(boss, card, selection):
    title = encounters.title(boss)
    reason = selection["reason"]
    if reason == "special_objective":
        return f"[仅观察] {title}。{reflection_guard.SELECTION_TEXT[reason]}"
    if card is not None:
        return (f"[专属防御] {title}，门槛 {card['cutoff']:.2f}，模型 {card['model'][:12]}。"
                "接近和选招使用共享分数。")
    return (f"[共享防御] {title}。{reflection_guard.SELECTION_TEXT[reason]}"
            f"共享分数连续两次达到 {reflection_guard.CUTOFF:.2f} 才请求防御。")


def _route(args, parser):
    """Confirm each opponent again before opening that opponent's memory."""
    from types import SimpleNamespace
    from secrets import randbelow
    from .specialist_control import choose
    from .specialist_guard import LOAD_ERRORS
    root = encounters.ROOT / "teacher-live"
    capture_class()
    window = SekiroWindow()
    with foreground_session(root) as signal:
        window.dpi_aware()
        stop = release_memory.APP.parent / "Start.cmd" if release_memory.PORTABLE else SHARED_TRAINING
        print(f'等待、录制或复盘时均可请求停止。\n& "{stop}" --stop', flush=True)
        while True:
            print("[等待游戏] 进入任意再战并锁定对手，连续两次世界更新确认后选择经验库。", flush=True)
            reader, first = wait_for_fight(window, args.wait, stop_requested=signal)
            if reader is None:
                print("已停止等待。", flush=True)
                return
            with reader:
                boss = encounters.key(first["target_id"])
                reader.pin(boss)
                output = root / f"run-{randbelow(10**9)}-{randbelow(10**9)}"
                while output.exists():
                    output = root / f"run-{randbelow(10**9)}-{randbelow(10**9)}"
                current = argparse.Namespace(**vars(args), boss=boss, output=output)
                active = args.live and reflection_guard.supports_combat(boss)
                try:
                    controller, current.guard_selection = choose(boss,args.marker,args.speed,args.guard_policy)
                except LOAD_ERRORS as exc:
                    parser.error(f"{encounters.title(boss)}无法启用专属防御。{exc} 本场未发送按键。")
                current.reflection = reflection_guard.profile(
                    boss, first, binding="right-mouse" if active else "simulate", marker=args.marker,
                    controller=controller)
                print(_guard_text(boss,controller,current.guard_selection),flush=True)
                prepared = SimpleNamespace(window=window, reader=reader, first=first, signal=signal)
                stats = _run(current, parser, prepared)
            if (args.guard_policy=="specialist-only" or not stats or stats.get("stop_reason") != "boss_change"
                    or args.seconds or signal() or (output / STOP_FILE).exists()):
                return stats
            print("上一场已结束。下一场将重新识别敌人并单独录制。", flush=True)


def _field_plan(boss):
    from .arena_memory import prepare, with_recovery
    field = release_memory.field(boss, prepare(boss))
    return with_recovery(field,local=True)


def _field_text(field):
    if field["roof"]:
        method = "先核对天守阁边界"
    elif field.get("local"):
        terrain = field["local"]
        method = (f"主动脱困已启用，局部地形记忆 {len(terrain['sources'])} 场，"
                  f"通行点 {len(terrain['paths'])}，停滞点 {len(terrain['stalls'])}，"
                  f"垫步反馈 {len(terrain['routes'])}，已启用近镜头危字检查")
    elif field.get("collect_local"):
        method = "本场只检查本段来路，战后积累局部地形记忆"
    elif field.get("recovery"):
        method = "主动脱困已启用，超出历史范围且停滞 1.2 秒后检查异常视角"
    elif field["sources"]:
        method = "检查至少两轮都到过的边缘"
    else:
        method = "仅检查本段来路"
    return f'场地脱困已载入 {len(field["sources"])} 场轨迹，{method}。'


def _rise_text():
    from .knockdown import HIT_PERCENT, FIRST_MS, CHECK_MS
    return (f"受击起身已启用。单次损失生命上限的 {HIT_PERCENT}% 或更多，最早 {FIRST_MS} 毫秒后尝试空格垫步。"
            f"按下后观察至少 {CHECK_MS} 毫秒，视角未变或镜头转动但狼几乎未动时最多补按一次。")


def _approach_text(boss):
    from .approach_policy import SLOPE_MS, STABLE_MS, TALL
    text = "[主动接近] 远处持续安全时逐步提高前进概率，前进和等待采用相同的中断检查。"
    if boss in TALL or boss == encounters.AUTO:
        text += f"破戒僧锁定点偏高时需稳定至少 {STABLE_MS} 毫秒，只放宽前进。"
    if boss in (encounters.MIBU, encounters.AUTO):
        text += f"水生村高差较大时额外核对历史足迹和至少 {SLOPE_MS} 毫秒的连续画面。"
    if boss == encounters.AUTO:
        text += "三猿和樱龙不启用。"
    return text


def _check_all(marker="unknown", speed=None, *, guard_policy="shared"):
    from .encounter_training import inspect
    from .exploration import Warning
    from .specialist_control import choose
    from .specialist_guard import LOAD_ERRORS, readiness
    Warning()
    print(_rise_text())
    print(_approach_text(encounters.AUTO))
    available, fallback, observed, blocked = [], [], [], []
    for boss, title in encounters.NAMES.items():
        runs, ready = inspect(boss, verify_model=True)
        state = "已有招式分组" if ready else "积累招式"
        try:
            card, selection = choose(boss,marker,speed,guard_policy)
        except LOAD_ERRORS as exc:
            blocked.append(title)
            state += f"  [不可启动] {exc}"
        else:
            if selection["reason"]=="special_objective":
                observed.append(title)
                state = "[仅观察]"
            elif card is not None:
                available.append(title)
                state += f"  [专属防御] 门槛 {card['cutoff']:.2f}，模型 {card['model'][:12]}"
            else:
                fallback.append(title)
                detail = (readiness(boss,marker,speed) if guard_policy=="shared"
                          else reflection_guard.SELECTION_TEXT[selection["reason"]])
                state += f"  [共享防御] {detail}"
        base = release_memory.summary(boss)
        origin = f"封版 {base['registered']} 场，个人 " if base else ""
        print(f"  {title}  {origin}{runs} 场  {state}  {encounters.bank(boss)}")
        field = _field_plan(boss)
        if field:
            print("    " + _field_text(field))
    print(f"已核对 {len(encounters.NAMES)} 个再战入口和各自的经验目录。未创建新库。")
    SekiroWindow().check_client_rect()
    check_installation(encounters.AUTO)
    _WinAPI()
    capture_class()
    ClientArea()
    qpc_offset_ns()
    print("PC 1.06、再战事件、WGC 组件、窗口客户区查询与系统计时器检查通过。未读取游戏进程或采集画面。")
    if guard_policy=="specialist-only" and not available:
        raise ValueError("没有与当前涂装、倍率匹配且已校准的专属防御。")
    if guard_policy=="specialist":
        print(f"专属防御 {len(available)} 个，共享防御 {len(fallback)} 个，仅观察 {len(observed)} 个，"
              f"不可启动 {len(blocked)} 个。")
        if blocked:
            raise ValueError("以下对手的专属防御包未通过核验，进入对应再战时会停止。"+"、".join(blocked))
    if available:
        print("本次可用专属防御的对手为"+"、".join(available)+"。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="共享防御、专属防御与连续再战学习", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="检查本机环境，不发送按键")
    mode.add_argument("--stop", action="store_true", help="结束等待或录制，等待本场保存")
    mode.add_argument("--simulate", action="store_true", help="只观察，实战库只读")
    mode.add_argument("--live", action="store_true", help="在确认前台交战后操作并学习")
    guard = parser.add_mutually_exclusive_group()
    parser.set_defaults(guard_policy="shared")
    guard.add_argument("--specialist",dest="guard_policy",action="store_const",const="specialist",
                       help="连续再战，每场优先用已校准的专属防御，缺少模型或尚未校准时用共享防御")
    guard.add_argument("--specialist-only",dest="guard_policy",action="store_const",const="specialist-only",
                       help="只试一场已校准的专属防御，无法接管时退出")
    parser.add_argument("--marker", choices=reflection_guard.MARKERS, default="unknown")
    parser.add_argument("--hud", choices=("auto", "left", "right", "off"), default="auto")
    parser.add_argument("--wait", type=float, help="等待进入交战的秒数，默认不限时")
    parser.add_argument("--seconds", type=float, default=0, help="录制秒数，0 表示不限时")
    parser.add_argument("--speed", type=float, help="已知的游戏倍率")
    args = parser.parse_args(argv)
    if args.stop:
        folder = request_guard_stop(encounters.ROOT / "teacher-live")
        if folder is None:
            print("已请求停止等待。如果正在复盘，程序会在复盘结束后退出。", flush=True)
        else:
            print(f"已请求结束 {folder}。请等待录制窗口保存本场。", flush=True)
        return
    if (not math.isfinite(args.seconds) or args.seconds < 0
            or args.wait is not None and (not math.isfinite(args.wait) or args.wait < 0)):
        parser.error("请指定有效的等待时间和采集时长。")
    if args.speed is not None and (not math.isfinite(args.speed) or args.speed <= 0):
        parser.error("游戏倍率应为正数。")
    if args.hud == "auto":
        args.hud = os.environ.get("SEKIRO_HUD", "right").strip().lower()
    if args.hud not in ("left", "right", "off"):
        parser.error("SEKIRO_HUD 可选 right、left 或 off。")
    try:
        student = reflection_guard.SharedStudent(encounters.MIBU)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"共享防御包无法通过核验。{exc}")
    if args.guard_policy=="specialist":
        print("连续再战，优先使用已校准的专属防御。缺包或尚未校准时使用共享防御。"
              "三猿和樱龙只观察。换人后重新选择。",flush=True)
    elif args.guard_policy=="specialist-only":
        print("单场专属防御试验。只使用匹配的已校准权重，无法匹配时退出。",flush=True)
    else:
        print(f"共享模型 {student.file_digest[:12]}，防御门槛 {student.cutoff}。"
              "防御、接近和选招使用同一分数。", flush=True)
    if args.check:
        return _check_all(args.marker,args.speed,guard_policy=args.guard_policy)
    if args.live:
        print("[实战训练] 前台确认交战后将自动操作。切出游戏或手动操作时停手。", flush=True)
    else:
        print("[模拟] 由你操作，不发按键，不更新实战经验。", flush=True)
    return _route(args, parser)


def _run(args, parser, prepared):
    from .arena_memory import supported
    from .encounter_training import configure
    from .exploration import Warning
    from .exploration_memory import load, load_perils, motion_snapshot
    configure(args)
    Warning()
    boss = args.boss
    folder = args.output
    if prepared.first["target_id"] not in encounters.TARGETS[boss]:
        raise ValueError("开场目标与再战身份不符。")
    if prepared.signal():
        return
    routing = dict(mode="auto", boss=boss, title=encounters.title(boss),
                   map_id=encounters.BY_KEY[boss].map_id, first_target=prepared.first["target_id"],
                   prior_runs=args.previous_runs, specialist=args.motion_choices,
                   motion_store=str(args.action_memory), score_store=str(args.explore_memory),
                   reflection=args.reflection,guard_selection=args.guard_selection)
    motion = None
    base = release_memory.summary(boss)
    if base:
        routing["base_runs"] = base["registered"]
        routing["base_sha256"] = release_memory.HISTORY_SHA
    if args.motion_choices:
        motion = motion_snapshot(args.explore_memory, args.action_memory, target=encounters.PRIMARY[boss])
        learning = motion["pooled"]
    else:
        learning = load(args.explore_memory)
    field = None if boss == encounters.DEFAULT else _field_plan(boss)
    if field:
        print(_field_text(field), flush=True)
    print(f"已确认{encounters.title(boss)}。等待 WGC 战斗画面，按 Ctrl+C 结束并保存。目录为 {folder}", flush=True)
    stats = record(prepared.window, prepared.reader, folder, seconds=args.seconds, speed=args.speed,
                   boss=boss, routing=routing, reflection=args.reflection, stop_requested=prepared.signal,
                   hud=None if args.hud == "off" else args.hud, motion_learning=motion, learning=learning,
                   peril_memory=load_perils(args.explore_memory), wall_plan=field,
                   auto_escape=boss == encounters.DEFAULT or supported(boss))
    with prepared.signal.reviewing():
        if stats.get("stop_reason") == "boss_change" and not stats["frames"]:
            print("对手切换时尚无完整画面，已跳过本场学习。", flush=True)
            return stats
        if not stats["frames"]:
            raise ValueError(empty_message(stats["failures"], stats.get("capture_health", {})))
        if stats.get("stop_reason") == "low_disk":
            print("磁盘可用空间不足 1 GiB，已提前收尾。", flush=True)
        panel = stats.get("battle_hud", {})
        if panel.get("failed"):
            reason = "运行中退出" if panel.get("ready") else "启动失败"
            detail = str(panel.get("error", "")).partition("\n")[0]
            print(f"显示框{reason}。{detail} 详见 session.json 中的 battle_hud。")
        elif panel.get("recognition_error"):
            print(f"显示框独立识别动作时出错。{panel['recognition_error']}")
        print(f"已保存 {stats['frames']} 张画面、{stats['samples']} 条位置记录。开始核对操作与评分。", flush=True)
        _finish(args, stats)
    return stats


def _finish(args, stats):
    """Validate recorded scores and receipts before updating the selected bank."""
    from .guard_report import report
    from .combat_session import review, brief
    from .reflection_review import analyze, write_review
    from .reflection_guard import check_recording
    check_recording(stats)
    if stats["guard_test"]["reflection"] != args.reflection:
        raise ValueError("实战身份或控制权发生变化，停止入库。")
    audit = report(args.output)
    print(f"已核对 {audit['frames']} 帧，防御决策 {audit['counts'].get('decision', 0)} 次。")
    live = args.reflection["binding"] == "right-mouse"
    guard_rows = None
    if live:
        import numpy as np
        from .exploration_memory import learn, describe
        from .specialist_guard import WIDTH
        guard_rows = np.zeros((audit["frames"], WIDTH), np.float32)
        experience = learn(args.output, args.explore_memory, guard_rows=guard_rows)
        update = experience["memory"]
        print(f"已核对逐轮选择，新增 {update['added']} 次探索经验。" + describe(update["after"]), flush=True)
    outcome = review(args.output, args.output / "combat", memory=args.action_memory)
    print(brief(outcome))
    defense, examples = analyze(args.output, guard_rows=guard_rows)
    print(f"防御和实际回执已保存到 {write_review(args.output, defense)}", flush=True)
    if "specialist_guard" in defense:
        from .specialist_review import brief as shadow_brief
        print(shadow_brief(defense["specialist_guard"]), flush=True)
    if args.boss == encounters.DEFAULT and live:
        from .encounter_training import bootstrap
        try:
            print(bootstrap(args.action_memory),flush=True)
        except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
            print(f"已保存本场复盘。招式学生训练未完成。{exc}",file=sys.stderr)
    elif args.boss != encounters.DEFAULT:
        from .encounter_training import finish
        try:
            finish(args.output, outcome, live)
        except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
            print(f"已保存本场复盘。迁移报告或招式学生训练未完成。{exc}", file=sys.stderr)
    if live and examples is not None:
        from .specialist_training import TRAINING_ERRORS, after_battle
        try:
            after_battle(args.output, defense, examples)
        except TRAINING_ERRORS as exc:
            print(f"已保存本场复盘，专属防御未更新。{exc}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已停止等待。")
    except (OSError, RuntimeError, ValueError, cv2.error, sqlite3.Error) as exc:
        sys.exit(str(exc))

"""Group actions after verified play. Simulated sessions use isolated stores."""
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from .action_group_features import EXTRA, fragments
from .action_store import companion
from .action_groups import intervals
from .combat_review import associate, feedback
from .combat_coverage import boundaries, opportunities
from .guard_latency import checked, lines
from .motion_discovery import discover
from .motion_features import extract, FEATURE_VERSION
from .motion_memory import remember
from .recording import read_run


def _write(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")


def review(run, output, *, memory):
    from . import encounters
    from .reflection_guard import check_recording, check_positions
    from .action_validation import bundle, load_check, ChoiceReplay

    start = time.perf_counter()
    run, output, memory = Path(run).resolve(), Path(output).resolve(), Path(memory).resolve()
    group_memory = companion(memory)
    meta, frames, states = read_run(run)
    check_recording(meta)
    encounters.check_recording(meta, frames, memory, group_memory)
    check_positions(meta, states)
    cfg = meta["guard_test"]
    if memory != Path(meta["routing"]["motion_store"]).resolve():
        raise ValueError("动作库与本场再战不一致。")
    if cfg["live_input"]:
        proof = json.loads((run/"exploration-learning/summary.json").read_bytes())
        if (proof["run_id"] != meta["run_id"] or proof["source"] != "verified_live"
                or not proof["feedback"]["verified"] or proof["frames"] != len(frames)):
            raise ValueError("需要先完成本场实发防御和探索评分核对。")
    elif memory != (run/"isolated/motions.sqlite3").resolve():
        raise ValueError("模拟场只能使用本场独立动作库。")
    _, _, actions, check = checked(run)
    candidates = choice_replay = student_check = None
    directory = bundle(memory)
    if directory.is_dir():
        try:
            candidates = load_check(memory, directory, meta["run_id"])
            plans = lines(run/"teacher/exploration.jsonl")
            choice_replay = ChoiceReplay(candidates[0], actions, plans, target=encounters.PRIMARY[meta["boss"]])
        except (ValueError, KeyError, OSError, TypeError, IndexError, sqlite3.Error) as exc:
            candidates = None
            student_check = dict(skipped=str(exc))
    output.mkdir(parents=True, exist_ok=False)
    extra = np.full((len(frames), EXTRA), np.nan, dtype=np.float32)
    vectors, valid = extract(run, frames, states, choice_replay=choice_replay, action_features=extra)
    proposals = list(discover(frames, vectors, valid, extra=extra))
    grouping = (group_memory, fragments(frames, vectors, valid, extra, proposals))
    from .knockdown import refill_mask
    trials, events, signals = feedback(frames, states, actions, replay=False, toggle=True,
                                       refill_hold=refill_mask(frames, states))
    links = associate(proposals, trials, events)
    _write(output/"trials.jsonl", trials)
    _write(output/"events.jsonl", events)
    _write(output/"boundaries.jsonl", boundaries(states))
    windows, coverage = opportunities(frames, actions, events, replay=False, toggle=True)
    _write(output/"coverage.jsonl", windows)
    context = dict(mode="recorded", policy=cfg["policy"], binding=cfg["binding"],
                   model_sha256=cfg["model_sha256"], feature_version=FEATURE_VERSION,
                   nominal_fps=meta["nominal_fps"], game_speed=meta.get("game_speed"),
                   report=str(output), feedback=signals, student_type=cfg["student_type"],
                   reflection=cfg["reflection"])
    from .exploration_review import review as review_exploration
    experiments, context["exploration"] = review_exploration(
        frames, states, actions, lines(run/"teacher/exploration.jsonl"), cfg)
    _write(output/"exploration.jsonl", experiments)
    rows, learned = remember(memory, meta["run_id"], proposals, source=run, context=context,
                              evidence=links, frozen=False, controls=True, grouping=grouping)
    _write(output/"motions.jsonl", rows)
    from collections import Counter
    observations = [dict(start=q["start"], end=q["end"], **q["swing"], **q["evidence"]["passage_check"])
                    for q in rows if "swing" in q]
    _write(output/"swing-cycles.jsonl", observations)
    cycles = dict(candidates=len(observations), complete=sum(q["complete"] for q in observations),
                  projection=dict(Counter(q["projection"] for q in observations)),
                  observations=dict(Counter(q["observation"] for q in observations)))
    groups = learned.pop("action_groups", None)
    if groups is not None:
        spans = intervals(rows, groups["links"])
        _write(output/"action-groups.jsonl", spans)
        groups.update(intervals=len(spans), combined=sum(len(s["parts"]) > 1 for s in spans))
        if candidates is not None:
            from .action_validation import evaluate
            try:
                from .action_group_features import student_rows
                from .motion_student import training_mask
                allowed, resets = training_mask(frames, valid, extra, actions)
                student_check = evaluate(candidates,choice_replay,frames,student_rows(vectors,extra),
                                         allowed,rows,output,resets=resets)
            except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
                student_check = dict(skipped=str(exc))
    summary = dict(run_id=meta["run_id"], source=str(run), memory=str(memory), **context,
                   frames=len(frames), valid_frames=int(np.sum(valid)), audit=check,
                   observed_fps=meta.get("observed_fps"), seconds=meta.get("seconds"),
                   learning=learned, action_groups=groups, swing_cycles=cycles, coverage=coverage,
                   action_students=student_check)
    from .motion_sequences import snapshot
    sequences, _, _ = snapshot(memory, summary, rows)
    with (output/"sequences.json").open("x", encoding="utf-8") as stream:
        json.dump(sequences, stream, ensure_ascii=False, indent=2)
    summary["offline_seconds"] = round(time.perf_counter()-start, 3)
    with (output/"summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return summary


def brief(summary):
    learning, feedback = summary["learning"], summary["feedback"]
    control = learning["frozen_control"]
    detail = ""
    if summary["policy"] == "weapon_live" and summary["binding"] != "simulate":
        detail = (f"已授权 {feedback['armed_decisions']} 帧，共计算 {feedback['decisions']} 帧。"
                  f"受限原因和帧数为 {feedback['blocked_reasons']}。\n")
    if summary.get("coverage"):
        c = summary["coverage"]
        detail += (f"{c['references']} 次状态变化中，前 {c['horizon_ms']} 毫秒内收到建议 "
                   f"{c['with_suggestion']} 次，有按下记录 {c['with_press']} 次。"
                   "这组数字只核对时间，见 coverage.jsonl。\n")
    if summary.get("exploration"):
        e = summary["exploration"]
        label = "实发" if e["live"] else "模拟"
        detail += f"探索{label}动作次数为 {e['actions']}。详见 combat/exploration.jsonl。\n"
        if e.get("rise"):
            h = e["rise"]
            detail += (f"疑似倒地 {h['hits']} 次，起身{label}首按 {h['first']} 次，补按 {h['retry']} 次，"
                       f"保护期间防御 {h['ungraded_guards']} 次不计分。镜头和位移仅表示响应迹象。\n")
        calm = e.get("calm")
        if calm and calm["decisions"]:
            detail += f"近身低威胁时选择了 {calm['decisions']} 次，{label}出刀 {calm['attacks']} 次。\n"
        lock = e.get("relock")
        if lock and lock["sent"]:
            detail += (f"尝试按 U 重新锁定 {lock['sent']} 次，1 秒内有 {lock['stable']} 次重新稳定看到锁定点，"
                       f"{lock['not_seen']} 次未见恢复，{lock['incomplete']} 次观察中断。\n")
        wall = e.get("near_wall")
        guide = e.get("wall_guide")
        if guide:
            detail += (f"场地脱困参考 {len(guide['sources'])} 场旧轨迹。风险帧按来源统计为 {guide['risk_frames']}，"
                       f"{label}脱困按来源统计为 {guide['by_source']}。\n")
            if guide.get("recovery"):
                detail += (f"离墙实验发现 {guide['risk_frames'].get('recovery',0)} 个额外候选帧，"
                           f"其中{label}补充垫步 {guide['by_source'].get('recovery',0)} 次。\n")
                if guide.get("local"):
                    terrain = guide["local"]
                    detail += (f"局部地形产生 {guide['risk_frames'].get('local',0)} 个候选帧，"
                               f"{label}主动脱困 {guide['by_source'].get('local',0)} 次。"
                               f"本场检查到 {terrain['failed_moves']} 次移动后仍停在原处。"
                               f"近镜头危字 {terrain['warnings'].get('large_peril',0)} 帧。\n")
                    for delay, local in guide.get("local_windows",{}).items():
                        detail += (f"局部脱困后 {delay} 毫秒可核对 {local['measured']} 次，"
                                   f"位移与视野达标 {local['moved_with_view']} 次，受伤 {local['injured']} 次。\n")
                for delay, stats in guide.get("windows",{}).items():
                    trial = guide["recovery_windows"][delay]
                    detail += (f"按键后 {delay} 毫秒，全部离墙中可单独核对 {stats['measured']} 次"
                               f"（含提前松开 {stats['short']} 次），移动至少 0.25 单位 {stats['moved']} 次，"
                               f"其中视野也达标 {stats['moved_with_view']} 次。同期受伤 {stats['injured']} 次。"
                               f"补充垫步可核对 {trial['measured']} 次，移动且视野达标 {trial['moved_with_view']} 次。\n")
            if not e["auto_escape"]:
                detail += "已关闭主动脱困，仅记录风险。\n"
            elif e["live"]:
                detail += (f"有 {guide['observed']} 次脱困可单独核对。300 毫秒后沿建议方向移动至少 0.25 单位的"
                           f"有 {guide['moved']} 次，其中 {guide['moved_with_view']} 次锁定点和武器的可见率也达标。"
                           f"全部可核对的尝试中有 {guide['injured']} 次同期受伤。位移及可见率不能证明已经离墙。\n")
        elif e.get("wall_estimate_frames")==0:
            detail += "本场没有可用的墙距估计，未依据墙距预警或检查离墙落点。\n"
        elif not e.get("auto_escape", True):
            detail += "本场关闭主动离墙，仍记录近墙风险并检查移动落点。\n"
        elif e["live"]:
            detail += (f"离墙操作中有 {e['escapes']} 次可单独观察，"
                       f"其中 {e['increased']} 次在 300 毫秒后离边界远了 0.1 单位以上。\n")
        if wall and wall["frames"]:
            condition = "疑似受困" if guide else "近墙"
            detail += (f"{condition}且距离不超过 2.5 的 {wall['frames']} 帧中，"
                       f"{wall['missing_lock']} 帧未检出锁定点，{wall['missing_blade']} 帧未检出紫色武器，"
                       f"{label}出刀 {wall['attacks']} 次。\n")
    groups = summary.get("action_groups")
    if groups is not None:
        evaluation = summary.get("action_students")
        if evaluation:
            if "skipped" in evaluation:
                detail += f"跳过普通动作学生对照。{evaluation['skipped']}\n"
            elif evaluation.get("choices"):
                combined = evaluation["at_choices"]["combined"]
                detail += (f"战后重放 {evaluation['choices']} 次选招，联合判断与原决策记录有 "
                           f"{combined['mismatches']} 处差异。与开场教师库一致 {combined['agree']} 次，"
                           f"不一致 {combined['disagree']} 次，学生未报号 {combined['silent']} 次，"
                           f"学生报号但教师无法核对 {combined['unknown']} 次。\n")
        counts = groups.get("inventory")
        note = ""
        if counts:
            note = (f"其中 {counts['repeated']} 组在至少两轮里与狼的生命或架势变化同时出现，"
                    f"{counts['once']} 组仅有一轮，{counts['no_change']} 组没有这类记录。"
                    f"这些是复查线索，不能据此确定招式数量。\n")
        conclusion = (
            f"教师找到 {groups['candidates']} 个候选片段。只用开局已有的动作组，认出 {groups['recognized']} 段，"
            f"倒序匹配 {groups['reversed_matches']} 段。\n"
            f"战后新增 {len(groups['new_ids'])} 组，合并 {len(groups['aliases'])} 组，"
            f"现有 {groups['after']} 个重复动作组，尚未逐招核实。"
            f"本场仍有 {groups['candidates']-groups['assigned_after']} 段未归组。\n"
            f"{note}")
    else:
        conclusion = (f"旧片段库匹配 {control['matches']} 段，倒序匹配 {control['reversed_matches']} 段。\n")
    return (detail + f"学生建议 {feedback['suggestions']} 次，实发按下 {feedback['sent_presses']} 次，"
            f"模拟按下 {feedback['simulated_presses']} 次，受限 {feedback['blocked_suggestions']} 次。\n"
            + conclusion + "状态变化尚未判为弹反或格挡。")

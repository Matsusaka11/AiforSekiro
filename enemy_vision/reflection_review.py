"""Post-fight evidence for the selected defense and its shared reference."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from . import encounters, reflection_guard as guard
from .guard_latency import checked, distribution, lines
from .guard_metrics import evaluate, scoring_windows
from .recording import identity, image_at, references
from .weapon_geometry import Geometry
from .recording import online_pairs
from .weapon_track import GAP_NS

REPORT = "reflection-guard"


def read(path):
    return json.loads(path.read_bytes())


def holds(actions, frames, events):
    """Require a complete press receipt and release. No pairing across track boundaries."""
    by_frame = {f["frame"]: identity(f) for f in frames}
    times = [e["start_ns"] for e in events]
    result = []
    down = None
    for g in actions:
        if g["result"] != "sent":
            continue
        if g["request"] == "press":
            if down is not None or not g["student_suggest"]:
                raise ValueError("重复按下或缺少对应的实发建议。")
            down = g
        elif g["request"] == "release":
            if down is None or down["send_end_ns"] > g["send_start_ns"]:
                raise ValueError("缺少对应的防御按下回执。")
            start, end = down["send_end_ns"], g["send_start_ns"]
            inside = []
            for j in range(bisect_left(times, start), bisect_left(times, end)):
                e = events[j]
                if e["end_ns"] <= end and tuple(e["track"]) == by_frame[down["frame"]]:
                    inside.append(dict(kind=e["kind"], start_ns=e["start_ns"], end_ns=e["end_ns"]))
            result.append(dict(frame=down["frame"], decision_ns=down["decision_ns"],
                               press_ns=start, release_start_ns=end, release_ns=g["send_end_ns"],
                               safety=g["kind"] == "safety", reason=g.get("reason") or g.get("guard_abstention"),
                               changes=inside))
            down = None
    if down is not None:
        raise ValueError("本场仍有未核对松开的防御。")
    return result


def measure(name, frames, actions, states, spec, *, return_data=False):
    decisions = [a for a in actions if a["kind"] != "safety"]
    events = list(references(states))
    flags = np.zeros(len(frames), bool)
    trial = spec["mode"]=="specialist"
    baseline = np.zeros(len(frames),bool) if trial else flags
    stamp = np.full(len(frames), -1, dtype=np.int64)
    valid = np.zeros(len(frames), bool)
    reasons, tracks = Counter(), []
    previous = None
    tracking = Counter()
    seconds = 0.
    for i, (f, g) in enumerate(zip(frames, decisions, strict=True)):
        if (g["frame"], g["source_ns"], g["run_id"]) != (f["frame"], f["source_ns"], f["run_id"]):
            raise ValueError("决策与画面无法对齐。")
        if previous is None or identity(f) != identity(previous):
            tracks.append({k: f[k] for k in ("frame", "segment", "episode", "target_id", "source_ns")})
        if g["kind"] == "decision":
            score = g["student_score"]
            if (g["guard_owner"] != spec["mode"] or g["student_cutoff"] != spec["cutoff"]
                    or trial and (score is None)!=(g["base_score"] is None)
                    or g["student_suggest"] is not (not g["guard_abstention"] and g["raw_suggest"])
                    or g["request"] == "press" and not g["student_suggest"]):
                raise ValueError(f"第 {f['frame']} 帧的防御触发与开场模型不符。")
            valid[i] = score is not None
            stamp[i] = g["decision_ns"]
            tracking["missing_visual" if g["guard_lock"] is None else
                     "locked" if g["guard_lock"] else "unlocked"] += 1
            if g["position_sample_ns"] is None:
                tracking["missing_geometry"] += 1
            flags[i] = g["raw_suggest"]
            if trial:
                baseline[i] = g["base_suggest"]
            if g["guard_abstention"]:
                reasons[g["guard_abstention"]] += 1
            elif g["student_suggest"] and g["request"] != "press":
                reasons["already_held" if g["held_before"] else "not_pressed"] += 1
        if g["result"] == "blocked":
            reasons[g["reason"] or "blocked"] += 1
        linked = (g.get("guard_continuous") and previous is not None and identity(previous) == identity(f)
                  and valid[i] and valid[i-1]
                  and f["source_ns"] - previous["source_ns"] <= GAP_NS)
        seconds += (f["source_ns"] - previous["source_ns"])/1e9 if linked else 1/60
        previous = f
    data = dict(name=name, rows=frames, events=events, observed_seconds=seconds, valid=valid,
                times=np.array([f["source_ns"] for f in frames], dtype=np.int64))
    windows = scoring_windows(data, stamp)
    scores = evaluate(data,baseline,windows=windows,details=True)
    contacts = []
    for event, hit in zip(events, scores.pop("events"), strict=True):
        contacts.append(dict(kind=event["kind"], segment=hit["segment"], episode=event["track"][2],
                             target_id=event["track"][3], start_ns=event["start_ns"], end_ns=event["end_ns"],
                             shared_frame=hit["frame"]))
    comparison = {"shared":scores}
    if trial:
        trial_scores = evaluate(data,flags,windows=windows,details=True)
        for event,hit in zip(contacts,trial_scores.pop("events"),strict=True):
            event["specialist_frame"] = hit["frame"]
        comparison["specialist"] = trial_scores
    real = holds(actions, frames, events)
    latency = distribution([g["send_end_ns"] - g["source_ns"] for g in decisions
                            if g["request"] == "press" and g["result"] == "sent"])
    summary = dict(scores=comparison, decisions=int((stamp >= 0).sum()), tracks=tracks,
                tracking=dict(tracking), contacts=contacts,
                reasons=dict(reasons), sent=len(real), holds=real,
                latency=latency, lost_hp_during_hold=sum(any(e["kind"] == "hp_drop" for e in h["changes"])
                                                        for h in real))
    if return_data:
        return summary, dict(data, eligible=windows, dispatch=stamp)
    return summary


def _decoded(run, frames, actions, pool):
    # Only image decoding overlaps. Predictions consume the original order.
    pending = deque()
    for frame, action in zip(frames, actions, strict=True):
        future = None if action["kind"] == "skip" else pool.submit(image_at, run, frame)
        pending.append((action, future))
        if len(pending) >= 8:
            yield pending.popleft()
    yield from pending


def verify_pixels(run, frames, states, actions, spec, *, observations=None):
    verifier = guard.Verifier(spec,run,frames[0]["run_id"])
    geo = Geometry()
    decisions = (a for a in actions if a["kind"] != "safety")
    with ThreadPoolExecutor(max_workers=3) as pool:
        decoded = _decoded(run, frames, decisions, pool)
        for i, ((frame, recent), (g, future)) in enumerate(zip(online_pairs(frames, states), decoded, strict=True)):
            if future is None:
                geo = Geometry()
                verifier.skip()
                continue
            pixels = future.result()
            verifier.verify(frame, g, geo.observe(frame, pixels, recent), pixels)
            if observations is not None and verifier.student.current is not None:
                observations[i] = verifier.student.current[-1]


def analyze(run, *, recheck=False, guard_rows=None):
    """Return the ordinary review plus optional verified inputs for post-fight training."""
    meta, frames, actions, _ = checked(run)
    cfg = meta["guard_test"]
    spec = guard.check_recording(meta)
    encounters.check_recording(meta, frames)
    states = lines(run/"teacher/positions.jsonl")
    guard.check_positions(meta, states)
    shadow = cfg.get("specialist_guard")
    controlled = spec["mode"]=="specialist"
    if recheck or not cfg["live_input"] or ((controlled or shadow is not None) and guard_rows is None):
        from .specialist_guard import WIDTH
        guard_rows = np.zeros((len(frames), WIDTH), np.float32) if controlled or shadow is not None else None
        verify_pixels(run, frames, states, actions, spec, observations=guard_rows)
    result, data = measure(run.name, frames, actions, states, spec, return_data=True)
    active, added = None, 0
    if cfg["live_input"]:
        learn = read(run/"exploration-learning/summary.json")
        if (learn["source"] != "verified_live" or not learn["feedback"]["verified"]
                or learn["run_id"] != meta["run_id"] or learn["frames"] != len(frames)):
            raise ValueError("未通过共享防御和实发回执核对。")
        active, added = learn["active"], learn["memory"]["added"]
        if recheck:
            from .exploration_review import active_summary, audit
            journal = lines(run/"teacher/exploration.jsonl")
            audit(frames, actions, journal, cfg, states=states)
            if active_summary(states, actions, journal, normalized=True) != active:
                raise ValueError("实际交战的损血或操作统计与原始回执不符。")
    combat = read(run/"combat/summary.json")
    if (combat["run_id"] != meta["run_id"] or combat["frames"] != len(frames)
            or Path(combat["memory"]).resolve() != Path(meta["routing"]["motion_store"]).resolve()):
        raise ValueError("动作复盘来自其他场次。")
    groups = combat.get("action_groups") or {}
    examples = None
    if guard_rows is not None:
        from . import specialist_review, specialist_samples
        from .specialist_guard import LOAD_ERRORS
        try:
            examples = specialist_samples.from_verified(meta["run_id"], data, actions, guard_rows, states=states)
            if controlled:
                result["specialist_guard"] = specialist_review.controlled(examples,actions,spec)
                result["shared_sha256"] = cfg["shared_sha256"]
            elif shadow is not None:
                if "error" in shadow:
                    raise ValueError(shadow["error"])
                result["specialist_guard"] = specialist_review.audit(run, meta, examples)
        except LOAD_ERRORS as exc:
            if recheck or controlled:
                raise ValueError(f"专属防御核对失败。{exc}") from exc
            result["specialist_guard"] = {"error": str(exc) or type(exc).__name__}
            examples = None
    summary = dict(**result, run=run.name, uid=meta["run_id"], spec=spec,
                active=active, added=added, prior_runs=meta["routing"]["prior_runs"],
                groups={k: groups.get(k) for k in ("before", "after", "phases_before", "phases_after")},
                model_sha256=cfg["model_sha256"], frames=meta["frames"],
                fps=meta["observed_fps"], speed=meta.get("game_speed"),
                duration=meta["seconds"], requested=meta.get("requested_seconds"), stop=meta.get("stop_reason"),
                transitions=meta.get("track_transitions", {}), issues=meta.get("failures", {}))
    if "guard_selection" in meta["routing"]:
        summary["guard_selection"] = meta["routing"]["guard_selection"]
    return summary, examples


def summarize(run, *, recheck=False):
    return analyze(run, recheck=recheck)[0]


def render(data):
    spec = data["spec"]
    title = encounters.title(spec["boss"])
    state = "特殊任务，仅观察" if not spec["combat"] else "实战学习" if data["active"] else "仅模拟"
    speed = data["speed"] if data["speed"] is not None else "未知"
    marker = "破戒僧正向标紫" if spec["marker"] == "front" else "未知"
    intro = (f"共享模型负责防御，门槛 {spec['cutoff']}。接近和选招使用同一分数。" if spec["combat"]
             else "专用机制尚未接入。这里只记录画面和模型输出，不操控狼。")
    if spec["mode"]=="specialist":
        intro = f"专属模型负责防御，门槛 {spec['cutoff']}。接近和选招沿用共享分数。"
    selection = data.get("guard_selection")
    if selection and selection["requested"]=="specialist" and spec["combat"] and spec["mode"]=="shared":
        intro = guard.SELECTION_TEXT[selection["reason"]] + intro
    out = [f"# {title} · {state}", "",
           f"{data['run']}　{intro}开场已有 {data['prior_runs']} 场，涂装声明为{marker}。"
           f"采集 {data['fps']:.2f} FPS，游戏倍率 {speed}。", "",
           "按原决策完成时刻向后看 180 毫秒。每条建议最多匹配一次，这些数字只衡量时机。", "",
           "| 防御来源 | 原始建议 | 掉血前覆盖 | 仅架势变化前覆盖 | 未配对建议每分钟 |",
           "|---|---:|---:|---:|---:|"]
    for name,q in data["scores"].items():
        label = "专属模型" if name=="specialist" else "共享模型"
        out.append(f"| {label} | {q['suggestions']} | {q['hp']}/{q['hp_total']} | "
                   f"{q['posture']}/{q['posture_total']} | {q['unmatched_per_min']} |")
    if "specialist_guard" in data:
        from .specialist_review import brief
        out.extend(["", brief(data["specialist_guard"])])
    out.extend(["", f"实际发出并松开 {data['sent']} 次防御，其中 {data['lost_hp_during_hold']} 次按住期间狼掉血。"
                "游戏没有提供弹反真值。"])
    if data["latency"]["count"]:
        out.extend(["", f"从画面产生到防御按下回执，耗时中位数 {data['latency']['median_ms']:.2f} 毫秒，"
                    f"第 95 百分位为 {data['latency']['p95_ms']:.2f} 毫秒。"])
    tracking = data["tracking"]
    unlocked = tracking.get("unlocked",0)
    out.extend(["", f"共 {data['frames']} 帧，完成 {data['decisions']} 次决策。"
                f"有画面观测但未识别到锁定点 {unlocked} 帧，缺少有效几何 {tracking.get('missing_geometry',0)} 帧。"
                f"两者都没有而暂停防御 {data['reasons'].get('no_lock_or_geometry',0)} 帧。"
                f"记录了 {len(data['tracks'])} 段轨迹，结束原因为 {data['stop']}。"])
    if data["active"]:
        a = data["active"]
        rates = a["per_minute"]
        out.extend(["", f"授权交战 {a['seconds']} 秒，主动攻击 {a['counts']['attacks']} 次，"
                    f"濒死 {a['counts']['wolf_at_one']} 次。正式库新增评分 {data['added']} 条。"])
        if a["seconds"]:
            out.extend(["", f"每分钟主动攻击 {rates['attacks']} 次。狼损失生命上限的 "
                        f"{rates['wolf_max_hp_loss']:.1%}，敌人损失 {rates['enemy_max_hp_loss']:.1%}。"
                        "练习回血后重复受伤会使累计比例超过 100%。"])
        if data["groups"].get("before") is not None:
            out.extend(["", f"正式库中重复动作组从 {data['groups']['before']} 个变为 {data['groups']['after']} 个。"
                        "新组在战后形成，下一场才能使用。"])
    if not data["active"]:
        out.extend(["", "本场动作分组单独保存，正式经验库保持不变。"])
    out.extend(["", f"[查看原帧号、跳过原因、按键时间与交锋变化]({REPORT}.json)。"])
    return "\n".join(out) + "\n"


def save(run, *, recheck=False):
    run = Path(run)
    return write_review(run, summarize(run, recheck=recheck))


def write_review(run, result):
    folder = run / "combat"
    target = folder / (REPORT + ".md")
    for path, text in ((folder/(REPORT+".json"), json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)),
                       (target, render(result))):
        if path.exists():
            if path.read_text(encoding="utf8") != text:
                raise ValueError(f"复算与已有结果不符，未覆盖 {path}")
        else:
            with path.open("x", encoding="utf8") as out:
                out.write(text)
    return target


def _archive_spec(meta):
    """Read historical shared decisions only. Never authorize learning on the old schema."""
    cfg, route = meta["guard_test"], meta["routing"]
    spec = cfg["reflection"]
    if (spec["version"] != guard.PACKAGE or spec["mode"] != "shared" or cfg["student_type"] != guard.ROLE
            or cfg["model_sha256"] != guard.WEIGHT_SHA256 or spec["cutoff"] != guard.CUTOFF
            or route["reflection"] != spec or meta["boss"] != spec["boss"] or route["boss"] != meta["boss"]
            or route["map_id"] != spec["map_id"] or route["first_target"] != spec["first_target"]
            or cfg.get("failures") or cfg.get("held_at_end") or cfg.get("replay")):
        raise ValueError("这场历史录像无法确认共享模型与再战身份。")
    expected = guard.profile(meta["boss"], dict(spec, target_id=spec["first_target"]),
                             binding=cfg["binding"], marker=spec["marker"])
    if any(expected[k] != spec.get(k) for k in expected if k not in ("version", "score_sources")):
        raise ValueError("历史录像与本场地图、角色或控制权限不符。")
    return expected


def archive_shared(meta, actions):
    """Normalize a closed archive solely for verification of its shared guard stream."""
    spec = _archive_spec(meta)
    for g in actions:
        if g["kind"] == "decision":
            g["raw_suggest"] = g["shared_suggest"]
            if g["shared_score"] != g["student_score"]:
                raise ValueError("历史录像的实发分数与共享模型不符。")
            for key in guard.ARCHIVE_FIELDS:
                g.pop(key, None)
    return spec


def verify(run):
    """No file creation, database writes or controller, even on an archive."""
    run = Path(run)
    saved = read(run/"combat"/(REPORT+".json"))
    if saved["spec"]["version"] == guard.VERSION:
        current = summarize(run, recheck=True)
        if saved != current or (run/"combat"/(REPORT+".md")).read_text(encoding="utf8") != render(current):
            raise ValueError("复算与已有结果不符。")
        return current
    meta, frames, actions, _ = checked(run)
    spec = archive_shared(meta, actions)
    if (encounters.identify(frames) != meta["boss"] or saved["uid"] != meta["run_id"]
            or meta["guard_test"]["reflection"] != saved["spec"] or len(frames) != saved["frames"]):
        raise ValueError("历史报告不属于这场录像。")
    states = lines(run/"teacher/positions.jsonl")
    guard.check_positions(meta, states)
    verify_pixels(run, frames, states, actions, spec)
    current = measure(run.name, frames, actions, states, spec)
    if (any(saved[k] != current[k] for k in ("decisions", "holds", "sent", "lost_hp_during_hold", "latency"))
            or current["scores"]["shared"] != saved["scores"]["shared"]):
        raise ValueError("共享模型复算与历史记录不符。")
    return current


def status():
    receipts = defaultdict(set)
    specialist = defaultdict(set)
    for path in (encounters.ROOT/"teacher-live").glob(f"run-*-*/combat/{REPORT}.json"):
        try:
            run = path.parents[1]
            meta = read(run/"session.json")
            cfg, data = meta["guard_test"], read(path)
            if (not cfg["live_input"] or not data["sent"] or data["sent"] != len(data["holds"])
                    or data["frames"] != meta["frames"] or data["uid"] != meta["run_id"]
                    or data["spec"] != cfg["reflection"] or not data["active"]
                    or meta["status"] not in ("finished", "interrupted")):
                continue
            if data["spec"]["version"] == guard.VERSION:
                guard.check_recording(meta)
            else:
                _archive_spec(meta)
            proof = read(run/"exploration-learning/summary.json")
            if (proof["feedback"]["verified"] and proof["run_id"] == meta["run_id"]
                    and proof["frames"] == meta["frames"] and proof["source"] == "verified_live"):
                receipts[meta["boss"]].add(meta["run_id"])
                if data["spec"]["mode"]=="specialist":
                    specialist[meta["boss"]].add(meta["run_id"])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"未计入 {path.parents[1].name}，无法核实记录。{exc}")
    for fight in encounters.ALL:
        if not guard.supports_combat(fight.key):
            print(f"{fight.title} · 仅观察")
            continue
        total = len(receipts.get(fight.key, ()))
        chosen = len(specialist.get(fight.key, ()))
        print(f"{fight.title} · 实发记录 {total} 场（专属防御 {chosen} 场，共享防御 {total-chosen} 场）")
    return receipts


def recent():
    files = [p for p in (encounters.ROOT/"teacher-live").glob(f"run-*-*/combat/{REPORT}.json")
             if p.with_suffix(".md").is_file() and (p.parents[1]/"session.json").is_file()]
    if not files:
        raise ValueError("尚无已完成的再战报告。")
    return max(files, key=lambda p: (p.parents[1]/"session.json").stat().st_mtime_ns).parents[1]


def main():
    parser = argparse.ArgumentParser(description="只读核对再战防御来源与实发回执", allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--status", action="store_true")
    choice.add_argument("--latest", action="store_true")
    choice.add_argument("--verify-latest", action="store_true")
    choice.add_argument("--verify", type=Path)
    args = parser.parse_args()
    try:
        if args.status:
            status()
        elif args.latest:
            path = recent()/"combat"/(REPORT+".md")
            print(path.read_text(encoding="utf8"), path)
        else:
            run = args.verify or recent()
            result = verify(run)
            spec = result.get("spec",{})
            owner = "专属防御" if spec.get("mode")=="specialist" else "共享防御"
            if spec.get("combat") is False:
                owner = "仅观察"
            print(f"{run.name} {owner}核验通过，共 {result['decisions']} 次决策，"
                  f"{result['sent']} 次实际按下并松开。")
            if "specialist_guard" in result:
                from .specialist_review import brief
                print(brief(result["specialist_guard"]))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

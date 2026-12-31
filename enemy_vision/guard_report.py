"""Check recorded button edges against the original timeline and summary."""
from collections import Counter
import json

from .guard_control import FRAME_KEYS
from .position_pairs import source_time_ns
from .recording import FRAME_FIELDS, _load, _times


def _frames(run):
    meta = json.loads((run / "session.json").read_text("utf-8"))
    rows = _load(run / "teacher" / "frames.jsonl", FRAME_FIELDS)
    if not rows or len(rows) != meta["frames"] or meta.get("backend") != "wgc":
        raise ValueError("需要有完整图片记录的 WGC 采集目录。")
    last_frame = last_time = -1
    for row in rows:
        frame, source = row["frame"], source_time_ns(row)
        if (row["run_id"] != meta["run_id"] or row.get("backend") != "wgc"
                or type(frame) is not int or frame <= last_frame or source <= last_time
                or row["capture_end_ns"] < row["capture_start_ns"]
                or row.get("image") != f"{frame:08d}.jpg"
                or not (run / "student" / row["image"]).is_file()):
            raise ValueError("画面编号、图片文件或采集时间不一致。")
        last_frame, last_time = frame, source
    return meta, rows


def audit(meta, frames, path, *, replay):
    """Each frame has one disposition. Safety releases never count as decisions."""
    lookup = {s["frame"]: s for s in frames}
    held, index, count = False, 0, 0
    last_edge = -1
    counts, commands, skipped = Counter(), Counter(), Counter()
    decisions, sends = [], []
    binding = "simulate" if replay else meta["guard_test"]["binding"]
    if binding not in ("simulate", "right-mouse"):
        raise ValueError("未识别的防御键配置。")
    with path.open(encoding="utf-8") as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            ref = lookup.get(row["frame"])
            if (row["seq"] != count or ref is None or any(row[k] != ref[k] for k in FRAME_KEYS)
                    or row["binding"] != binding or row["timeline"] != ("replay" if replay else "live")
                    or row["held_before"] is not held):
                raise ValueError(f"第 {count} 条操作的来源或持键状态不一致。")
            kind, result, action = row["kind"], row["result"], row["request"]
            start, decision = row["decision_start_ns"], row["decision_ns"]
            if (type(start) is not int or type(decision) is not int or not 0 <= start <= decision
                    or (not replay and start < ref["capture_end_ns"])):
                raise ValueError("决策时间早于采集或决策开始。")
            if kind == "safety":
                if (not held or action != "release" or not row["reason"]
                        or row["frame"] > frames[min(index, len(frames)-1)]["frame"]):
                    raise ValueError("安全松开记录无效。")
            else:
                if index >= len(frames) or row["frame"] != frames[index]["frame"]:
                    raise ValueError("图片与决策没有逐帧对应。")
                index += 1
                if kind == "decision" and action in ("press", "release", "wait"):
                    decisions.append(decision - start)
                    commands[action] += 1
                elif kind == "skip" and action is None and result == "blocked":
                    skipped[row["reason"]] += 1
                else:
                    raise ValueError("未知操作或跳过原因。")
            a, b = row["send_start_ns"], row["send_end_ns"]
            if result in ("sent", "simulated", "failed"):
                if (type(a) is not int or type(b) is not int or not decision <= a <= b or a < last_edge
                        or action != ("release" if held else "press")):
                    raise ValueError("操作边沿或发送时间异常。")
                last_edge = b
                if result != "failed":
                    if result != ("simulated" if binding == "simulate" else "sent"):
                        raise ValueError("模拟操作与实发操作混淆。")
                    held = not held
                    if result == "sent" and kind == "decision":
                        sends.append(b - ref["source_ns"])
                elif not row["error"]:
                    raise ValueError("没有记录输入失败原因。")
            elif (a is not None or b is not None or
                  not (result == "blocked" and row["reason"] and kind != "safety"
                       or result == "wait" and action == "wait"
                       or result == "unchanged" and action == ("press" if held else "release"))):
                raise ValueError("未发送动作的记录异常。")
            if row["held_after"] is not held:
                raise ValueError("操作完成后的持键状态异常。")
            counts[kind] += 1
            counts[result] += 1
    if held or index != len(frames):
        raise ValueError("结束时防御未松开或缺失决策记录。")
    if not replay and (count != meta["guard_test"]["rows"]
                       or counts != meta["guard_test"]["counts"]):
        raise ValueError("操作日志与本场汇总不一致。")
    return dict(run_id=meta["run_id"], replay=replay, binding=binding, frames=index, events=count,
                counts=dict(counts), requested=dict(commands), skipped=dict(skipped),
                policy_ms=_times(decisions), source_to_send_ms=_times(sends), held_at_end=held)


def report(run):
    meta, frames = _frames(run)
    if "guard_test" not in meta:
        raise ValueError("这场没有录制操作。")
    return audit(meta, frames, run / "teacher" / "actions.jsonl", replay=False)

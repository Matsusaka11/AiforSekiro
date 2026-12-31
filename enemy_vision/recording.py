"""Recorded fight identity, position-only replay and retrospective event references."""
from collections import deque
import json

import cv2
import numpy as np

from .game_window import FPS
from .state_features import motion_samples


MS = 1_000_000
FRAME_FIELDS = ("track_start_ns", "frame", "capture_start_ns", "capture_end_ns", "duplicate_image")
POSITION_FIELDS = ("state_tick", "sample_ns", "sample_start_ns", "sample_end_ns", "wolf_xyz", "enemy_xyz")
KEY = ("run_id", "segment", "episode", "target_id", "track_start_ns")


def identity(row):
    return tuple(row[k] for k in KEY)


def connected(a, b):
    return a is not None and identity(a) == identity(b) and 0 < b["frame"] - a["frame"] <= 3


def _load(path, fields):
    records = []
    with path.open(encoding="utf-8-sig") as log:
        for line_number, line in enumerate(log, 1):
            where = f"{path.name} 第 {line_number} 行"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where} 的 JSON 无法解析") from exc
            if not isinstance(row, dict) or any(k not in row for k in fields):
                raise ValueError(f"{where} 缺少必需字段")
            if not isinstance(row.get("run_id"), str) or not row["run_id"].strip():
                raise ValueError(f"{where} 的 run_id 无效")
            for key in ("segment", "episode", "target_id"):
                if type(row.get(key)) is not int or row[key] < 1:
                    raise ValueError(f"{where} 的 {key} 必须是正整数")
            if "duplicate_image" in fields and type(row["duplicate_image"]) is not bool:
                raise ValueError(f"{where} 的 duplicate_image 必须是布尔值")
            records.append(row)
    return records


def _times(ns):
    if not ns:
        return {"count": 0, "median": None, "p95": None}
    median, p95 = np.percentile(ns, [50, 95])
    return {"count": len(ns), "median": float(median / MS), "p95": float(p95 / MS)}



def read_run(run):
    frames = _load(run / "teacher/frames.jsonl", FRAME_FIELDS)
    states = _load(run / "teacher/positions.jsonl", POSITION_FIELDS)
    meta = json.loads((run / "session.json").read_text("utf-8"))
    if (not frames or not states or len(frames) != meta["frames"] or len(states) != meta["samples"]
            or meta.get("nominal_fps") != FPS or meta.get("backend") != "wgc"
            or any(s["run_id"] != meta["run_id"] or "track_start_ns" not in s
                   for stream in (frames, states) for s in stream)
            or any(f.get("backend") != "wgc" or f.get("image") != f"{f['frame']:08d}.jpg"
                   for f in frames)):
        raise ValueError("需要同一场完整的 60 Hz WGC 日志和原始图片文件名")
    return meta, frames, states


def image_at(run, stamp):
    path = run / "student" / stamp["image"]
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        if (run/"teacher/recording-retention.json").is_file():
            raise ValueError(f"{run.name} 已精简，只保留关键帧和训练特征。逐帧重放请改用完整录像。") from None
        raise
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码 {path}")
    return image


def online_pairs(frames, states):
    """Rebuild the exact live motion stream using an allowlist of position fields."""
    recent = deque(maxlen=96)
    keys = KEY + POSITION_FIELDS
    samples = motion_samples({k: s[k] for k in keys} for s in states)
    current = next(samples, None)
    prior = -1
    for f in frames:
        cutoff = min(f["source_ns"], f["capture_start_ns"])
        while current and current["sample_ns"] <= cutoff:
            if current["sample_ns"] <= prior:
                raise ValueError("位置记录时间倒退")
            prior = current["sample_ns"]
            recent.append(current)
            current = next(samples, None)
        yield f, recent


def references(states):
    """State changes are proxies for events, not contact or deflect labels."""
    hp = ("wolf_hp", "enemy_hp")
    changes = np.array([b["sample_ns"] for a, b in zip(states, states[1:])
                        if any(b.get(k) != a.get(k) for k in hp)], dtype=np.int64)
    maxima = ("wolf_max_hp", "wolf_max_posture", "enemy_max_hp", "enemy_max_posture")
    for a, b in zip(states, states[1:]):
        t = b["sample_ns"]
        if (identity(a) != identity(b) or not 0 < t - a["sample_ns"] <= 8_330_000
                or any(a.get(k) != b.get(k) for k in maxima)):
            continue
        if a.get("wolf_hp") is not None and b.get("wolf_hp") is not None and b["wolf_hp"] < a["wolf_hp"]:
            kind = "hp_drop"
        elif (a.get("wolf_posture") is not None and b.get("wolf_posture") is not None
              and b["wolf_posture"] < a["wolf_posture"]
              and not np.any(np.abs(changes - t) <= 100 * MS)):
            kind = "posture_only"
        else:
            continue
        yield dict(track=identity(b), kind=kind, start_ns=a["sample_start_ns"], end_ns=t,
                   tick=b["state_tick"], hp=b.get("wolf_hp"), posture=b.get("wolf_posture"))

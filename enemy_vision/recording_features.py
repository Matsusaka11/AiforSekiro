"""Read the verified motion features of previously compacted recordings."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .guard_sequence import VERSION as GUARD_VERSION
from .motion_features import FEATURE_VERSION


ARCHIVE = "teacher/training-features.npz"
RECEIPT = "teacher/recording-retention.json"
FORMAT = 1


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            value.update(part)
    return value.hexdigest()


def sources(run):
    return {p: digest(run/p) for p in ("session.json","teacher/frames.jsonl","teacher/positions.jsonl")}


def _header(archive, run_id, indices):
    meta = json.loads(str(archive["meta"]))
    if (meta["format"] != FORMAT or meta["motion"] != FEATURE_VERSION
            or meta["defense"] != GUARD_VERSION or meta["run_id"] != run_id
            or meta["frames"] != len(indices) or not np.array_equal(archive["frame"],indices)):
        raise ValueError("精简录像的训练特征与场次、帧号或模型版本不一致。")
    return meta


def _verified(run):
    receipt = json.loads((run/RECEIPT).read_text("utf-8"))
    if (receipt["run_id"] != json.loads((run/"session.json").read_text("utf-8"))["run_id"]
            or receipt["archive_sha256"] != digest(run/ARCHIVE)):
        raise ValueError("精简录像的训练特征校验失败。")
    return receipt["run_id"]


def motion(run, frames, extra=None):
    uid = _verified(run)
    if any(f["run_id"]!=uid for f in frames):
        raise ValueError("动作特征不能跨场复用。")
    with np.load(run/ARCHIVE,allow_pickle=False) as z:
        meta = _header(z,uid,[f["frame"] for f in frames])
        if meta["sources"] != sources(run):
            raise ValueError("精简录像的原始时间线有变化。")
        if extra is not None:
            extra[:] = z["extra"]
        return z["vectors"],z["valid"]

"""Verified shared-defense recordings, in order of entry in the opponent's R3 ledger."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from . import encounters, reflection_guard as shared, reflection_review as review
from .guard_latency import checked, lines
from .guard_sequence import StreamingWindow
from .guard_targets import targets
from .recording import identity
from .specialist_guard import LOAD_ERRORS, WIDTH, permitted, scope

SCHEMA = "guard-inputs-1"


def records(boss, marker, speed):
    """Only graded, completed, real encounters. Never order random folder names or mtimes."""
    scope(boss, marker, speed)
    bank = encounters.bank(boss)
    path = bank/"motions.sqlite3"
    encounters.check_destination(boss, path)
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        runs = list(db.execute("SELECT run_id,source FROM runs ORDER BY rowid"))
    root = (encounters.ROOT/"teacher-live").resolve()
    found = []
    for uid, source in runs:
        run = Path(source).resolve()
        report = run/"combat/reflection-guard.json"
        if (run.parent != root or not report.is_file()
                or (run/"teacher/recording-retention.json").is_file()):
            continue
        info = review.read(report)
        spec = info["spec"]
        if info["uid"] != uid or spec["boss"] != boss:
            raise ValueError("专属防御训练来源与动作库不一致。")
        if (spec["marker"] == marker and info["speed"] == speed and spec["combat"]
                and spec["binding"] == "right-mouse" and info["active"]
                and info["scores"]["shared"]["references"] and not info.get("specialist_guard",{}).get("error")):
            found.append((uid, run))
    return found


@dataclass
class Examples:
    uid: str
    data: dict
    x: np.ndarray
    linked: np.ndarray
    pulse_linked: np.ndarray
    active: np.ndarray
    scores: np.ndarray
    flags: np.ndarray

    def labels(self, *, hp_only=False):
        target = np.zeros(len(self.x), bool)
        for event, ix in zip(self.data["events"], self.data["eligible"], strict=True):
            if not hp_only or event["kind"] == "hp_drop":
                target[ix] = True
        return target

    def windows(self):
        """Feed only the saved 166 observations through the live sampler in capture order."""
        window = StreamingWindow()
        for i, frame in enumerate(self.data["rows"]):
            if self.data["dispatch"][i] < 0:
                continue
            row = self.x[i]
            pair = window.push(frame, self.linked[i], row[:96] if row[160] else None,
                               row[96:160] if row[162] else None)
            if pair is not None:
                yield i, np.concatenate(pair, axis=1)


def _cache(run):
    return encounters.ROOT.parent/".build"/SCHEMA/(run.name+".npz")


def _load_cache(path, uid, n):
    # A cache is an optimization, never a substitute for checking the journal and its scores.
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            x = z["x"]
            if (str(z["uid"]) == uid and x.shape == (n, WIDTH) and x.dtype == np.float32
                    and str(z["digest"]) == sha256(x.tobytes()).hexdigest()):
                return x
    except LOAD_ERRORS:
        pass
    return None


def _save_cache(path, uid, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder)/"inputs.npz"
        np.savez_compressed(temp, uid=uid, x=x, digest=sha256(x.tobytes()).hexdigest())
        temp.replace(path)


def cache_verified(run, examples):
    _save_cache(_cache(run), examples.uid, examples.x)


def load(source, boss, marker, speed):
    uid, run = source
    meta, frames, actions, _ = checked(run)
    saved = review.read(run/"combat/reflection-guard.json")
    proof = review.read(run/"exploration-learning/summary.json")
    cfg = meta["guard_test"]
    trial = cfg["reflection"]["mode"]=="specialist"
    shared_digest = cfg.get("shared_sha256") if trial else cfg["model_sha256"]
    if (meta["run_id"] != uid or saved["uid"] != uid or proof["run_id"] != uid
            or meta["boss"] != boss or encounters.identify(frames) != boss
            or not cfg["live_input"] or cfg["binding"] != "right-mouse" or not saved["active"]
            or saved["spec"] != cfg["reflection"] or saved["frames"] != len(frames)
            or proof["source"] != "verified_live" or not proof["feedback"]["verified"]
            or proof["active"] != saved["active"] or proof["memory"]["added"] != saved["added"]
            or proof["frames"] != len(frames) or shared_digest != shared.WEIGHT_SHA256
            or saved.get("model_sha256",saved.get("shared_sha256")) != cfg["model_sha256"]
            or trial and saved.get("shared_sha256")!=shared_digest
            or meta.get("game_speed") != speed or saved["speed"] != speed
            or saved["spec"]["marker"] != marker):
        raise ValueError("专属防御只接受同对手、同标色、同倍率的已核对实战。")
    spec = (shared.check_recording(meta) if saved["spec"]["version"] == shared.VERSION
            else review.archive_shared(meta, actions))
    states = lines(run/"teacher/positions.jsonl")
    shared.check_positions(meta, states)
    current, data = review.measure(run.name, frames, actions, states, spec, return_data=True)
    contacts = [{k:v for k,v in event.items() if k!="reference_frame"} for event in saved["contacts"]]
    if (current["contacts"] != contacts
            or any(current[k] != saved[k] for k in ("decisions", "holds", "sent", "latency"))
            or current["scores"]["shared"] != saved["scores"]["shared"]
            or trial and current["scores"]["specialist"]!=saved["scores"].get("specialist")):
        raise ValueError("无法重现防御时机或按键回执。")
    n = len(frames)
    path = _cache(run)
    x = _load_cache(path, uid, n)
    fresh = x is None
    if fresh:
        print(f"从原图核对{encounters.title(boss)}防御输入，{n:,} 帧。", flush=True)
        x = np.zeros((n, WIDTH), np.float32)
        review.verify_pixels(run, frames, states, actions, spec, observations=x)
    examples = from_verified(uid, data, actions, x, states=states)
    del states
    if not fresh:
        # Do not trust stale inputs after a code or recording change.
        verifier = shared.Verifier(spec,run,uid)
        guards = (a for a in actions if a["kind"]!="safety")
        for i,(row,g) in enumerate(zip(x,guards,strict=True)):
            if data["dispatch"][i] < 0:
                verifier.skip()
                continue
            answer = verifier.student.step(frames[i],examples.linked[i],row[:96] if row[160] else None,
                                           row[96:160] if row[162] else None)
            if (answer["score"] != (examples.scores[i] if data["valid"][i] else None)
                    or answer["suggest"] != examples.flags[i]):
                raise ValueError("缓存无法复现已核对的实机分数和时机。")
            if trial:
                world = None if g["position_sample_ns"] is None else {"sample_ns":g["position_sample_ns"]}
                observed = dict(visual={"lock":bool(row[0])} if row[160] else None,world=world,
                                pairing=g["pairing"],continuous=g["guard_continuous"])
                verifier.check(frames[i],g,shared.decision(answer,spec,observed))
    else:
        _save_cache(path, uid, x)
    return examples


def from_verified(uid, data, actions, x, *, states=None):
    """Caller has checked shared decisions and recovered their exact last input rows."""
    frames = data["rows"]
    n = len(frames)
    if (x.shape != (n, WIDTH) or x.dtype != np.float32 or not np.isfinite(x).all()
            or not np.array_equal(x[:,160], data["valid"]) or np.any(x[:,163:])
            or np.any(x[~data["valid"]])):
        raise ValueError("专属防御输入缺失或时间线不完整。")
    linked = np.zeros(n, bool)
    pulse_linked = np.zeros(n, bool)
    active = np.zeros(n, bool)
    scores = np.full(n, np.nan)
    flags = np.zeros(n, bool)
    receipts = data["dispatch"].copy()
    previous = None
    guards = (a for a in actions if a["kind"] != "safety")
    for i,(f,g) in enumerate(zip(frames,guards,strict=True)):
        if g["kind"] != "decision":
            previous = None
            continue
        if g.get("send_end_ns") is not None:
            receipts[i] = max(receipts[i],g["send_end_ns"])
        linked[i] = bool(i and g["guard_continuous"] and identity(frames[i-1]) == identity(f))
        key = (identity(f), g.get("authorization"))
        pulse_linked[i] = linked[i] and previous == key
        previous = key
        score = shared.policy_score(g)
        if score is not None:
            scores[i] = score
            active[i] = permitted(f,g)
        flags[i] = g["base_suggest"] if g.get("guard_owner")=="specialist" else g["raw_suggest"]
    reviewed = dict(data, receipts=receipts)
    if states is not None:
        reviewed["forecast_targets"], reviewed["guard_mask"] = targets(data, states)
    return Examples(uid, reviewed, x, linked, pulse_linked, active, scores, flags)

"""Persistent teacher prototypes. Read the old label before learning each motion."""

from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from .motion_discovery import Motion, PHASES, distances
from .motion_features import WIDTH

SCHEMA = 2
MATCH = .34
SUPPORT = .46
MARGIN = .03
PENDING_LIMIT = 512
MIN_REPEAT_NS = 1_000_000_000


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS runs (
               run_id TEXT PRIMARY KEY, source TEXT NOT NULL, context TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS motions (
               run_id TEXT NOT NULL REFERENCES runs, start INTEGER NOT NULL,
               label INTEGER, seed INTEGER NOT NULL, status TEXT NOT NULL,
               info TEXT NOT NULL, trace BLOB, decision TEXT NOT NULL, evidence TEXT NOT NULL,
               PRIMARY KEY (run_id, start))""")
    db.execute("CREATE INDEX IF NOT EXISTS seeds ON motions(seed, label)")
    db.execute(f"PRAGMA user_version={SCHEMA}")


def _item(info, blob):
    trace = np.frombuffer(blob, dtype="<f4").reshape(PHASES, WIDTH)
    return Motion(json.loads(info), trace)


def _bank(db, frozen):
    seeds = defaultdict(list)
    for info, blob, label in db.execute("SELECT info,trace,label FROM motions WHERE seed=1 ORDER BY rowid"):
        seeds[label].append(_item(info, blob))
    if any(len(items) != 2 for items in seeds.values()):
        raise ValueError("教师动作库缺少成对的原始样例。")
    pending = []
    if not frozen:
        rows = db.execute("""SELECT info,trace FROM motions WHERE label IS NULL AND status='pending'
                          ORDER BY rowid DESC LIMIT ?""", (PENDING_LIMIT,))
        pending = [_item(info, blob) for info, blob in rows][::-1]
    return seeds, pending


def _number(label):
    return f"{label:03d}" if label is not None else None


def _ref(motion, distance):
    return dict(run_id=motion.info["run_id"], start=motion.info["start"], peak=motion.info["peak"],
                end=motion.info["end"], distance=round(float(distance), 5))


def _decide(motion, seeds, pending, frozen):
    info = motion.info
    if not info["usable"]:
        return "low_visibility", None, None, None
    # Bound drift. An old class keeps both founding examples. Every assignment
    # needs one close example and agreement from the second.
    labels = [k for k, v in seeds.items() if v[0].info["target_id"] == info["target_id"]]
    examples = [ex for label in labels for ex in seeds[label]]
    eligible = [i for i,p in enumerate(pending) if p.info["target_id"] == info["target_id"] and
                (p.info["run_id"] != info["run_id"] or
                 info["peak_ns"]-p.info["peak_ns"] >= MIN_REPEAT_NS)]
    d = distances(motion, examples + [pending[i] for i in eligible])
    known = d[:len(examples)].reshape(-1, 2)
    fits = sorted((float(min(row)), label, int(np.argmin(row)))
                  for row, label in zip(known, labels)
                  if min(row) <= MATCH and max(row) <= SUPPORT)
    if fits:
        best, label, index = fits[0]
        ref = _ref(seeds[label][index], best)
        if len(fits) > 1 and fits[1][0]-best < MARGIN:
            return "ambiguous", None, ref, None
        return "recognized", label, ref, None
    if frozen:
        return "unknown", None, None, None
    candidates = d[len(examples):]
    if len(candidates) and min(candidates) <= MATCH:
        j = int(np.argmin(candidates))
        i = eligible[j]
        return "promoted", max(seeds, default=0)+1, _ref(pending[i], candidates[j]), i
    return "pending", None, None, None


def remember(path, run_id, motions, *, source, context, evidence=None, frozen=False, controls=False,
             grouping=None):
    """One atomic run per source ID. Frozen evaluation never updates any example.

    Evidence is stored after each decision and never participates in matching.
    The first sighting remains unknown in the chronological log even when a
    later observation promotes it to a numbered pair in the searchable index.
    """
    path = Path(path)
    if frozen:
        db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path)
    evidence = {} if evidence is None else evidence
    results = []
    with closing(db), db:
        db.execute("BEGIN" if frozen else "BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and not frozen and not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table'").fetchone():
            _schema(db)
        elif version != SCHEMA:
            raise ValueError("教师动作库版本不兼容。请指定同版本库或新路径。")
        if db.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
            raise ValueError("该场已入库，不能重复学习或用同一场验证自身。")
        first_run = db.execute("SELECT context FROM runs LIMIT 1").fetchone()
        if first_run and not frozen and ((json.loads(first_run[0]).get("mode") == "replay")
                                        != (context.get("mode") == "replay")):
            raise ValueError("模拟重放与实机记录须使用不同的动作库。")
        # The deployed student is pinned to the original seeds. In grouped
        # sessions, keep recording its comparisons but never mint more pairs.
        lock_legacy = frozen or grouping is not None
        seeds, pending = _bank(db, lock_legacy)
        groups = None
        if grouping is not None:
            from .action_store import attach, process
            group_path, parts = grouping
            motions = list(motions)
            if (Path(group_path).resolve() == path.resolve() or len(motions) != len(parts)
                    or any(any(m.info[k] != item.info[k] for k in
                               ("run_id", "start", "peak", "end", "target_id"))
                           for m, item in zip(motions, parts))):
                raise ValueError("动作分组库路径冲突或片段来源不符。")
            attach(db, group_path, frozen)
            if db.execute("""SELECT uid FROM acts.sessions
                            EXCEPT SELECT run_id FROM main.runs LIMIT 1""").fetchone():
                raise ValueError("动作分组库包含旧片段库尚未见过的场次，请核对两份快照。")
            decisions, groups = process(db, run_id, parts, source=source,
                                        mode=context.get("mode", "observations"), frozen=frozen)
            groups["memory"] = str(Path(group_path).resolve())
        first = len(seeds)
        # A fixed snapshot scores a new fight and its time-reversed controls.
        # Neither branch gets to change a prototype or create a new one.
        initial = dict(seeds) if controls else {}
        if not frozen:
            db.execute("INSERT INTO runs VALUES(?,?,?)", (run_id, str(source), _dump(context)))
        prior_end = -1
        for number, motion in enumerate(motions):
            info = motion.info
            if (info["run_id"] != run_id or not prior_end <= info["start"] <= info["peak"] < info["end"]
                    or not info["start_ns"] <= info["peak_ns"] < info["end_ns"]
                    or motion.trace.shape != (PHASES, WIDTH)):
                raise ValueError("候选片段有重叠、倒序或来源不符。")
            prior_end = info["end"]
            comparison = {}
            if controls:
                reverse = Motion(info, motion.trace[::-1])
                forward = _decide(motion, initial, [], True)
                backward = _decide(reverse, initial, [], True)
                comparison.update(frozen_id=_number(forward[1]), reversed_id=_number(backward[1]))
            if controls and lock_legacy:
                status, label, ref, index = forward
            else:
                status, label, ref, index = _decide(motion, seeds, pending, lock_legacy)
            decision = dict(status=status, known_before=_number(label) if status == "recognized" else None,
                            new_id=_number(label) if status == "promoted" else None, nearest=ref, **comparison)
            if groups is not None:
                decision["action"] = decisions[number]
            links = evidence.get(info["start"], {})
            results.append(dict(**info, **decision, evidence=links))
            if frozen:
                continue
            if status == "pending":
                pending.append(motion)
                pending = pending[-PENDING_LIMIT:]
            if status == "promoted":
                prior = pending.pop(index)
                seeds[label] = [prior, motion]
                db.execute("UPDATE motions SET label=?,seed=1 WHERE run_id=? AND start=?",
                           (label, prior.info["run_id"], prior.info["start"]))
            blob = motion.trace.astype("<f4", copy=False).tobytes() if info["usable"] else None
            db.execute("INSERT INTO motions VALUES(?,?,?,?,?,?,?,?,?)",
                       (run_id, info["start"], label, int(status == "promoted"), status,
                        _dump(info), blob, _dump(decision), _dump(links)))
        index = {start:_number(label) for start,label in db.execute(
            "SELECT start,label FROM motions WHERE run_id=?", (run_id,))}
        for row in results:
            row["group_after_session"] = row["known_before"] if frozen else index[row["start"]]
        # This is presentation data. Read outcomes only once every label has
        # been assigned. Neither DB stores the resulting activity counts.
        if groups is not None:
            from .action_review import from_attached
            groups["inventory"] = from_attached(db, groups)
    recognized = [r for r in results if r["known_before"]]
    baseline = None
    if controls:
        hits = [r["frozen_id"] for r in results if r["frozen_id"]]
        baseline = dict(matches=len(hits), ids=sorted(set(hits)),
                        reversed_matches=sum(r["reversed_id"] is not None for r in results))
    summary = dict(frozen=frozen, classes_before=first, classes_after=len(seeds),
                         frozen_control=baseline,
                         candidates=len(results), usable=sum(r["usable"] for r in results),
                         counts=dict(Counter(r["status"] for r in results)),
                         recognized=len(recognized),
                         recognized_ids=sorted({r["known_before"] for r in recognized}),
                         from_previous_runs=sum(r["nearest"]["run_id"] != run_id for r in recognized),
                         new_ids=[r["new_id"] for r in results if r["new_id"]],
                         match_threshold=MATCH, second_example_limit=SUPPORT)
    if groups is not None:
        summary["action_groups"] = groups
    return results, summary


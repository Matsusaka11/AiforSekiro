"""Versioned action memory attached to the legacy teacher transaction.

Append-only observations. Initial decisions stay immutable, including when a
later round explains a former unknown or an old action acquires an alias.
"""
from collections import defaultdict
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sqlite3

import numpy as np

from .action_group_features import SHAPE
from .action_groups import PENDING_LIMIT, SUPPORT, combine, learn, recognize

VERSION = 3
BATCH = 384


def companion(memory):
    return Path(memory).with_suffix(".actions.sqlite3")


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _name(n):
    return f"A{n:03d}" if n else None


def _schema(db):
    db.execute("""CREATE TABLE acts.sessions(
        uid TEXT PRIMARY KEY, source TEXT NOT NULL, mode TEXT NOT NULL)""")
    db.execute("""CREATE TABLE acts.actions(
        id INTEGER PRIMARY KEY, created TEXT NOT NULL, alias INTEGER)""")
    db.execute("""CREATE TABLE acts.phases(
        id INTEGER PRIMARY KEY, target INTEGER NOT NULL, action INTEGER)""")
    db.execute("""CREATE TABLE acts.samples(
        serial INTEGER PRIMARY KEY, uid TEXT NOT NULL, target INTEGER NOT NULL,
        start INTEGER NOT NULL, info TEXT NOT NULL, phase INTEGER, founder INTEGER NOT NULL,
        window BLOB, decision TEXT, UNIQUE(uid,start))""")
    db.execute("CREATE INDEX acts.by_phase ON samples(target,phase,founder)")
    db.execute(f"PRAGMA acts.user_version={VERSION}")


def attach(db, path, frozen=False):
    """For read-only use the main connection must also be opened with uri=True."""
    path = Path(path).resolve()
    if frozen and not path.is_file():
        raise ValueError("找不到要验证的动作分组库。")
    if not frozen:
        path.parent.mkdir(parents=True, exist_ok=True)
    db.execute("ATTACH DATABASE ? AS acts", (path.as_uri()+"?mode=ro" if frozen else str(path),))
    version = db.execute("PRAGMA acts.user_version").fetchone()[0]
    if version == 0 and not frozen and not db.execute(
            "SELECT 1 FROM acts.sqlite_master WHERE type='table'").fetchone():
        _schema(db)
    elif version != VERSION:
        raise ValueError("动作分组库版本不兼容，请使用独立的新库。")


def _window(blob):
    x = np.frombuffer(blob, dtype="<f4").reshape(SHAPE)
    if not np.isfinite(x).all():
        raise ValueError("动作分组窗口包含非法数值。")
    return x


def _bank(db, target):
    groups = defaultdict(list)
    for phase, blob in db.execute("""SELECT phase,window FROM acts.samples
            WHERE target=? AND founder=1 ORDER BY phase,serial""", (target,)):
        groups[phase].append(_window(blob))
    ids = {p for p, in db.execute("SELECT id FROM acts.phases WHERE target=?", (target,))}
    if ids != set(groups) or any(len(group) != SUPPORT for group in groups.values()):
        raise ValueError("动作分组库缺少独立样例。")
    return {k:np.stack(v) for k, v in groups.items()}


def verify(memory):
    """Inspect the teacher catalog on --check, without editing either file."""
    original = Path(memory).resolve()
    path = companion(original)
    with closing(sqlite3.connect(original.as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        attach(db, path, frozen=True)
        if db.execute("PRAGMA acts.quick_check").fetchone() != ("ok",):
            raise ValueError("动作分组库完整性检查失败。")
        grouped = [key for key, in db.execute("SELECT uid FROM acts.sessions ORDER BY rowid")]
        main = [key for key, in db.execute("SELECT run_id FROM main.runs ORDER BY rowid")]
        if grouped and main[-len(grouped):] != grouped:
            raise ValueError("分组库和原片段库的最近场次或顺序不对应。")
        if db.execute("""SELECT 1 FROM acts.samples s
                LEFT JOIN main.motions m ON s.uid=m.run_id AND s.start=m.start
                LEFT JOIN acts.sessions h ON h.uid=s.uid
                LEFT JOIN acts.phases p ON p.id=s.phase AND p.target=s.target
                WHERE m.start IS NULL OR h.uid IS NULL OR s.decision IS NULL
                   OR (s.phase IS NOT NULL AND p.id IS NULL) LIMIT 1""").fetchone():
            raise ValueError("部分分组样例与原始片段或对象不一致。")
        phases = sum(len(_bank(db,t)) for t, in db.execute("SELECT DISTINCT target FROM acts.phases"))
        active = {a for a, in db.execute("SELECT id FROM acts.actions WHERE alias IS NULL")}
        if active != {a for a, in db.execute("SELECT DISTINCT action FROM acts.phases")}:
            raise ValueError("动作编号与组内片段的关联不完整。")
        runs = len(grouped)
    return dict(runs=runs, phases=phases, groups=len(active))


def _update(db, target, batch, known):
    # Search only recent unresolved samples. Old evidence remains inspectable.
    pending = list(db.execute("""SELECT serial,info,window FROM acts.samples
            WHERE target=? AND phase IS NULL AND window IS NOT NULL AND serial<?
            ORDER BY serial DESC LIMIT ?""", (target, batch[0][0], PENDING_LIMIT)))[::-1]
    ids = [s for s, _, _ in pending]
    info = [json.loads(i) for _, i, _ in pending]
    windows = [_window(x) for _, _, x in pending]
    for serial, item in batch:
        ids.append(serial)
        info.append(item.info)
        windows.append(item.window)
    first = db.execute("SELECT coalesce(max(id),0)+1 FROM acts.phases").fetchone()[0]
    found = learn(np.stack(windows), info, known, first)
    founders = set()
    for stage, indices in found.seeds:
        db.execute("INSERT INTO acts.phases(id,target) VALUES(?,?)", (stage, target))
        founders.update(indices.tolist())
        known[stage] = np.stack([windows[j] for j in indices])
    db.executemany("""UPDATE acts.samples SET phase=?,founder=?,
        window=CASE WHEN ? THEN window ELSE NULL END WHERE serial=?""",
        [(int(p), int(k in founders), int(k in founders), ids[k])
         for k, p in enumerate(found.labels) if p])


def _combine(db, uid):
    previous = dict(db.execute("SELECT id,action FROM acts.phases ORDER BY id"))
    first = db.execute("SELECT coalesce(max(id),0)+1 FROM acts.actions").fetchone()[0]
    history = [(json.loads(i), p) for i, p in db.execute(
        "SELECT info,phase FROM acts.samples WHERE phase IS NOT NULL ORDER BY serial")]
    mapping, retired, links = combine(history, previous, first)
    new = sorted(n for n in set(mapping.values()) if n >= first)
    db.executemany("INSERT INTO acts.actions(id,created) VALUES(?,?)", [(n, uid) for n in new])
    db.executemany("UPDATE acts.actions SET alias=? WHERE id=?", [(b, a) for a, b in retired.items()])
    db.executemany("UPDATE acts.phases SET action=? WHERE id=?",
                   [(a, p) for p, a in mapping.items() if previous[p] != a])
    return mapping, new, retired, links


def _worker(db, uid, samples, source, mode, frozen):
    if db.execute("SELECT 1 FROM acts.sessions WHERE uid=?", (uid,)).fetchone():
        raise ValueError("该场已进入动作分组库，不能再次学习或验证自身。")
    first = db.execute("SELECT mode FROM acts.sessions LIMIT 1").fetchone()
    if first and ((first[0] == "replay") != (mode == "replay")):
        raise ValueError("模拟重放与实机观察不能共用动作分组库。")
    by_target = defaultdict(list)
    last = -1
    for i, item in enumerate(samples):
        row = item.info
        if (row["run_id"] != uid or not last <= row["start"] <= row["peak"] < row["end"]
                or not row["start_ns"] <= row["peak_ns"] < row["end_ns"]):
            raise ValueError("动作分组的来源、时间或边界不符。")
        last = row["end"]
        cycle = row.get("swing")
        if cycle is not None and (not row["start"] < cycle["passage"] < row["end"]
                or not row["start_ns"] < cycle["passage_ns"] < row["end_ns"]
                or not cycle["complete"] and item.window is not None):
            raise ValueError("挥刀通过时刻超界，或未完成收刀的片段被用作样例。")
        if item.window is not None:
            if item.window.shape != SHAPE or not np.isfinite(item.window).all():
                raise ValueError("动作分组特征无效。")
            by_target[row["target_id"]].append(i)
    old = dict(db.execute("SELECT id,action FROM acts.phases"))
    records = [dict(phase_before=None, action_before=None, reverse=None, score=None,
                    block=item.info["block"], status=("incomplete" if item.info.get(
                        "swing",{}).get("complete") is False else "low_visibility")) for item in samples]
    banks = {}
    for target, indices in by_target.items():
        banks[target] = _bank(db, target)
        for k in range(0, len(indices), BATCH):
            idx = indices[k:k+BATCH]
            x = np.stack([samples[i].window for i in idx])
            ids, opposite, scores = recognize(x, banks[target])
            for i, p, b, score in zip(idx, ids, opposite, scores, strict=True):
                records[i].update(phase_before=int(p) or None, action_before=_name(old.get(int(p))),
                                  reverse=_name(old.get(int(b))),
                                  score=round(float(score), 5) if np.isfinite(score) else None,
                                  status="recognized" if p else "unknown")
    mapping, new, retired, links = old, [], {}, []
    if not frozen:
        if mode == "recorded":
            from .release_memory import review_teacher
            review_teacher(db, samples, by_target, records, BATCH)
        db.execute("INSERT INTO acts.sessions VALUES(?,?,?)", (uid, str(source), mode))
        queue = defaultdict(list)
        for item, decision in zip(samples, records, strict=True):
            row = item.info
            target, before = row["target_id"], decision["phase_before"]
            pending = before is None and item.window is not None
            blob = item.window.astype("<f4", copy=False).tobytes() if pending else None
            serial = db.execute("""INSERT INTO acts.samples(uid,target,start,info,phase,founder,window)
                VALUES(?,?,?,?,?,0,?)""", (uid, target, row["start"], _dump(row), before, blob)).lastrowid
            if pending:
                queue[target].append((serial, item))
        # Exclude later samples from the pending SELECT until their batch. This
        # also prevents a long recording from counting a later sample twice.
        for target, pending in queue.items():
            for k in range(0, len(pending), BATCH):
                _update(db, target, pending[k:k+BATCH], banks[target])
        mapping, new, retired, links = _combine(db, uid)
        after = dict(db.execute("SELECT start,phase FROM acts.samples WHERE uid=?", (uid,)))
    for item, decision in zip(samples, records, strict=True):
        p = decision["phase_before"] if frozen else after[item.info["start"]]
        decision.update(phase_after=p, action_after=_name(mapping.get(p)))
    if not frozen:
        db.executemany("UPDATE acts.samples SET decision=? WHERE uid=? AND start=?",
                       [(_dump(d), uid, item.info["start"]) for item, d in zip(samples, records, strict=True)])
    hits = [r["action_before"] for r in records if r["action_before"]]
    return records, dict(frozen=frozen, candidates=len(samples), usable=sum(map(len, by_target.values())),
                         incomplete=sum(r["status"]=="incomplete" for r in records),
                         low_visibility=sum(r["status"]=="low_visibility" for r in records),
                         before=len(set(old.values())), after=len(set(mapping.values())),
                         phases_before=len(old), phases_after=len(mapping), recognized=len(hits),
                         recognized_ids=sorted(set(hits)), new_ids=[_name(n) for n in new],
                         reversed_matches=sum(bool(r["reverse"]) for r in records),
                         assigned_after=sum(bool(r["action_after"]) for r in records),
                         aliases={_name(a):_name(b) for a, b in retired.items()},
                         links=links, phase_actions={str(p):_name(a) for p, a in mapping.items()})


def process(db, uid, samples, *, source, mode, frozen=False):
    """The caller owns the shared transaction, including rollback of both DBs."""
    if not db.in_transaction:
        raise ValueError("动作分组必须在事务中保存。")
    try:
        from threadpoolctl import threadpool_limits
        limit = threadpool_limits(limits=2, user_api="blas")
    except ImportError:
        limit = nullcontext()
    with limit:
        return _worker(db, uid, samples, source, mode, frozen)

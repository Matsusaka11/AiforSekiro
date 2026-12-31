"""Bind verified attempts to the opening A catalog without rewriting either SQLite file."""
from collections import Counter, defaultdict
from statistics import median
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from . import credit_timing, motion_policy as policy
from .action_store import attach, companion
from .action_validation import opening_labels, _weights
from .arena import TARGET
from .encounters import same_boss
from .exploration_learning import (FOLLOW_MS, VERSION, combat_return, delayed_pressure, empty_totals, observe_late_posture,
                                   probabilities)
from .guard_control import MS
from .recording import identity


def _seek_sample(stream, stamp, *, at_least=False):
    """Read an exact or next sample and leave the cursor immediately after it."""
    lower, upper = 0, stream.seek(0, 2)
    next_row = None
    while lower < upper:
        middle = (lower+upper)//2
        stream.seek(max(0, middle-1))
        if middle and stream.read(1) != b"\n":
            stream.readline()
        line = stream.readline()
        if not line:
            upper = middle
            continue
        item = json.loads(line)
        if item["sample_ns"] == stamp:
            return item
        if item["sample_ns"] < stamp:
            lower = stream.tell()
        else:
            next_row = item, stream.tell()
            upper = middle
    if at_least and next_row:
        stream.seek(next_row[1])
        return next_row[0]
    return None


def _prior_pressure(row, path, target=TARGET):
    """Score only the original verified follow-up interval from a legacy recording."""
    start, end = row["observed_until_ns"], row["follow_until_ns"]
    if not (row["end_ns"] <= start < end <= row["start_ns"]+FOLLOW_MS*MS):
        return None
    trial = dict(entry=row)
    def matches(s):
        return (s["run_id"]==row["run_id"] and s["target_id"]==target
                and s["segment"]==row["segment"] and s["episode"]==row["episode"]
                and s["sample_ns"] == s["sample_end_ns"] and s["coordinate_status"]=="valid")
    with path.open("rb") as stream:
        prev = _seek_sample(stream, start)
        if not prev or not matches(prev):
            return None
        for line in stream:
            s = json.loads(line)
            if s["sample_ns"] > end:
                return None
            if s["coordinate_status"] != "valid":
                continue
            if (not matches(s) or not 0 < s["sample_ns"]-prev["sample_ns"] <= 25*MS
                    or any(s[k]!=prev[k] for k in ("enemy_hp","wolf_hp","enemy_max_hp","wolf_max_hp"))):
                return None
            observe_late_posture(trial, prev, s)
            if s["sample_ns"] == end:
                proof = delayed_pressure(trial,row["follow_end"])
                if proof:
                    return dict(proof, start_ns=row["start_ns"])
                return None
            prev = s
    return None


def _archives(db, folder):
    """Resolve only local recordings with matching IDs, regardless of their original path."""
    sources, legacy = {}, {}
    folder = Path(folder).resolve()
    for uid, origin in db.execute("SELECT uid,source FROM acts.sessions WHERE mode='recorded'"):
        directory = (folder/Path(origin).name).resolve()
        if directory.parent != folder or not directory.name.startswith("run-"):
            continue
        try:
            meta = json.loads((directory/"session.json").read_text("utf-8-sig"))
            if meta["run_id"] == uid:
                sources[uid] = directory
                # This historical receipt format needs its original position log.
                # It never selects or opens a predictor.
                if (meta["guard_test"]["exploration"] or {}).get("motion_version") == "ordinary-choice-1":
                    legacy[uid] = directory/"teacher/positions.jsonl"
        except (KeyError, TypeError, OSError, ValueError):
            continue
    return sources, legacy


def _confirmed_drop(positions, track, start, end, hp):
    """A pending coordinate read can bracket a drop. Match the live valid-only clock."""
    limit = credit_timing.MAX_GAP_NS
    sample = _seek_sample(positions, end-limit, at_least=True)
    before = None
    saw_start = saw_end = False
    while sample and sample["sample_ns"] <= end+limit:
        stamp = sample["sample_ns"]
        if identity(sample) == track and sample["sample_start_ns"] >= track[-1] and sample["sample_end_ns"] == stamp:
            if sample["sample_start_ns"] == start and stamp < end and sample["wolf_hp"] > hp:
                saw_start = True
            if stamp == end and sample["wolf_hp"] == hp:
                saw_end = True
            if sample["coordinate_status"] == "valid":
                if stamp < end:
                    before = sample
                else:
                    if (saw_start and saw_end and before and stamp-before["sample_ns"] <= limit
                            and sample["wolf_max_hp"] == before["wolf_max_hp"]
                            and sample["wolf_hp"] == hp and before["wolf_hp"] > hp):
                        return track[-1], stamp, before["wolf_hp"]-hp
                    break
        line = positions.readline()
        sample = json.loads(line) if line else None


def _archive_hits(folder, uid, expected):
    """Use event timestamps as an index only. Confirm both HP readings on the original track."""
    hits = {}
    try:
        summary = json.loads((folder/"combat/summary.json").read_bytes())
        if summary["run_id"] != uid or summary["mode"] != "recorded":
            return {}
        with (folder/"combat/events.jsonl").open("rb") as stream, (folder/"teacher/positions.jsonl").open("rb") as positions:
            for line in stream:
                event = json.loads(line)
                if event["kind"] != "hp_drop":
                    continue
                track = tuple(event["track"])
                source, segment, episode, target, origin = track
                start, end = event["start_ns"], event["end_ns"]
                if (source != uid or not same_boss(expected, target) or start < origin
                        or not 0 < end-start <= credit_timing.MAX_GAP_NS):
                    continue
                proof = _confirmed_drop(positions, track, start, end, event["hp"])
                if proof:
                    hits.setdefault((segment, episode, target), []).append(proof)
    except (KeyError, TypeError, OSError, ValueError):
        return {}
    return hits


def _quarantine(db, sources, pooled, target):
    """Reassess old verified ordinary receipts without modifying the append-only ledger."""
    from .exploration_memory import VERSIONS, _overlaps
    indices, held = {}, {}
    overlaps = _overlaps(db)
    for uid, frame, episode, context, action, score, raw in db.execute(
            "SELECT run_id,frame,episode,context,action,reward,details FROM experience.attempts "
            "WHERE source='verified_live' AND policy IN (?,?,?,?) "
            "AND json_extract(details,'$.attribution') IS NULL ORDER BY rowid", VERSIONS):
        if uid not in sources or context not in credit_timing.CONTEXTS or (uid,frame) in overlaps:
            continue
        q = json.loads(raw)
        if (q.get("move_id") or q.get("peril") or q.get("exclusion") or "start_ns" not in q
                or (q["run_id"], q["frame"], q["episode"], q["context"], q["action"], q["reward"])
                != (uid, frame, episode, context, action, score)):
            continue
        if uid not in indices:
            indices[uid] = _archive_hits(sources[uid], uid, target)
        stamp = q["start_ns"]
        proof = None
        for origin, end, loss in indices[uid].get((q["segment"],episode,q.get("target_id",TARGET)), ()):
            if origin <= stamp and (hit := credit_timing.evidence(stamp,end,loss)):
                proof = hit
                if end > stamp:
                    break
        if proof:
            in_pool = not q.get("strategy",{}).get("cue")
            held[uid,frame] = dict(proof, run_id=uid, frame=frame, from_pool=in_pool)
            if in_pool:
                pair = pooled[context][action]
                pair[0] -= 1
                pair[1] = round(pair[1]-combat_return(q), 6)
    return held


def _references(db, allowed, sources=None, *, expected=TARGET, held=(), foundation=None):
    """Read each physical attempt once. The nearest preceding interval can be a gap.

    Require the overlapping-strike exclusion, including on new R3 opponents
    before the first student is trained. Follow the phase recognized by the
    opening teacher. A category first founded after the fight cannot qualify.
    """
    refs, skipped = [], Counter()
    imported = set()
    if db.execute("SELECT 1 FROM experience.sqlite_master WHERE type='table' AND name='r3_imports'").fetchone():
        imported = {uid for uid, in db.execute("SELECT uid FROM experience.r3_imports")}
    rows = db.execute("""
        SELECT r.run_id,r.frame,r.episode,r.context,r.action,r.reward,r.details
        FROM experience.attempts r JOIN acts.sessions s ON s.uid=r.run_id
        WHERE r.source='verified_live' AND r.policy=? AND s.mode='recorded'
        AND (json_extract(r.details,'$.strategy.model') IS NOT NULL OR
             (json_extract(r.details,'$.ordinary_policy')=?
              AND json_type(r.details,'$.strategy') IS NULL
              AND (r.context!='pressure' OR json_type(r.details,'$.previous_receipt_ns')='integer')))
        ORDER BY s.rowid,r.frame""", (VERSION, policy.GROUP_VERSION))
    for uid, frame, episode, context, action, score, raw in rows:
        q = json.loads(raw)
        if (context not in policy.CONTEXTS or q.get("move_id") or q.get("peril")
                or q["exclusion"] is not None or q["run_id"] != uid or q["frame"] != frame
                or q["episode"] != episode or q["context"] != context or q["action"] != action
                or q["reward"] != score or not -1 <= score <= 1):
            raise ValueError("普通动作的评分与实战回执不一致。")
        if (uid,frame) in held:
            continue
        cue = q["strategy"]["cue"] if "strategy" in q else None
        base_vote = bool(cue and cue["label"].startswith("B"))
        if base_vote != (foundation is not None):
            skipped["other_catalog"] += 1
            continue
        found = db.execute("""
            SELECT s.start,s.target,s.info,s.decision,s.phase,p.action
            FROM acts.samples s LEFT JOIN acts.phases p ON p.id=s.phase AND p.target=s.target
            WHERE s.uid=? AND s.start<=? ORDER BY s.start DESC LIMIT 1""", (uid,frame)).fetchone()
        if not found or frame >= (info := json.loads(found[2]))["end"]:
            skipped["no_interval"] += 1
            continue
        start, target, _, decision, phase, group = found
        if (info["start"] != start or info["run_id"] != uid or target != info["target_id"]
                or info["episode"] != episode or info["segment"] != q["segment"]
                or not same_boss(expected,target) or q.get("target_id",TARGET)!=target):
            skipped["different_track"] += 1
            continue
        vote = json.loads(decision) if decision else {}
        if foundation is not None:
            identity, stages = foundation
            phase = vote.get("release_phase")
            if (vote.get("release") != identity or type(phase) is not int or phase <= 0
                    or q.get("attribution") != credit_timing.VERSION):
                skipped["unconfirmed_foundation"] += 1
                continue
            label = stages.get(f"{phase:03d}")
            if label not in allowed or cue["label"] != label or cue.get("phase", phase) != phase:
                skipped["foundation_conflict"] += 1
                continue
            refs.append(dict(run_id=uid, frame=frame, episode=episode, segment=q["segment"],
                             start=start, phase=phase, label=label, context=context, action=action,
                             reward=score, from_pool=False))
            continue
        # Never promote an unknown interval merely because it was later used
        # to found a class. A student/teacher disagreement is quarantined.
        if (not group or vote.get("status") != "recognized"
                or not phase or vote.get("phase_before") != phase):
            skipped["unknown"] += 1
            continue
        label = f"A{group:03d}"
        if label not in allowed:
            skipped["not_trained"] += 1
            continue
        if cue and uid in imported:
            # Previous A numbers are in a different vocabulary. An equal
            # decimal suffix is not evidence that the two teachers agreed.
            skipped["previous_catalog"] += 1
            continue
        if cue and cue.get("phase") is not None and cue["phase"] != phase:
            skipped["phase_conflict"] += 1
            continue
        if cue and policy.group_id(cue["label"]) and cue["label"] != vote["action_before"]:
            skipped["conflict"] += 1
            continue
        refs.append(dict(run_id=uid, frame=frame, episode=episode, segment=q["segment"],
                         start=start, phase=phase, label=label, context=context, action=action,
                         reward=score, from_pool=cue is None))
        if (sources and uid in sources and context=="after_deflect" and score==0
                and q.get("follow_end") in ("another_input","horizon")):
            try:
                proof = _prior_pressure(q, sources[uid],target)
            except (KeyError, TypeError, OSError, ValueError):
                proof = None
            if proof:
                refs[-1].update(original_reward=score, reward=proof["adjustment"], late_posture=proof)
    return refs, dict(skipped)


def _book(refs, allowed, runs):
    seen, book = set(), {}
    for row in refs:
        source = row["run_id"], row["frame"]
        label = row["label"]
        if (source in seen or source[0] not in runs or label not in allowed
                or not policy.group_id(label) or not -1 <= row["reward"] <= 1):
            raise ValueError("开场分组经验重复或来源无效。")
        seen.add(source)
        policy.record(book, dict(row, strategy={"cue":{"label":label}}))
    return book


def stage_book(refs, labels):
    stages = {}
    for r in refs:
        p = r["phase"]
        if type(p) is not int or p <= 0:
            raise ValueError("开局评分的阶段来源无效。")
        key = f"{p:03d}"
        if key not in labels:
            # New phases can join a trained group before the next refit.
            continue
        if labels[key] != r["label"]:
            raise ValueError("开局评分与阶段的动作组不符。")
        policy.record_stage(stages,dict(r,strategy={"cue":{"label":r["label"],"phase":p}}))
    return stages


def transitions(history, labels):
    """Empirical next-phase hypotheses, conditional on a continuing visible track.

    Unknown successors stay in the denominator. Never skip over another
    movement to reach a known one. Delays refer to two estimated passages,
    not the time left from the current image to a future hit.
    """
    total, pairs = Counter(), defaultdict(list)
    previous = None
    for info, phase in history:
        key = f"{phase:03d}" if phase else None
        chain = tuple(info[k] for k in ("run_id","episode","segment","target_id","block"))
        now = info.get("swing",{}).get("passage_ns")
        if previous is not None:
            last, old, then = previous
            if old == chain:
                total[last] += 1
                if key in labels and now is not None and 0 < now-then <= 4000*MS:
                    pairs[last,key].append((chain[:2], (now-then)/MS))
        previous = (key,chain,now) if key in labels and now is not None else None
    result = defaultdict(list)
    for (a,b), hits in pairs.items():
        if len(hits)<3 or len({h[0] for h in hits})<2:
            continue
        result[a].append(dict(phase=int(b),label=labels[b],count=len(hits),observed=total[a],
                              passage_interval_ms=round(median(dt for _,dt in hits))))
    return {p:sorted(items,key=lambda x:(-x["count"],x["phase"]))[:3] for p,items in result.items()}


def snapshot(memory, directory, catalog, *, archive=None, target=TARGET):
    """Freeze the mapping, scores and source frames before any live decisions."""
    from .exploration_memory import _totals
    memory, directory, catalog = map(Path, (memory, directory, catalog))
    manifest = json.loads((directory/"manifest.json").read_text("utf-8"))
    model = directory/"groups.npz"
    data = model.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != manifest["groups_sha256"]:
        raise ValueError("分组学生权重与训练记录不一致。")
    phase_model = directory/"phases.npz"
    phase_data = phase_model.read_bytes()
    phase_digest = sha256(phase_data).hexdigest()
    if phase_digest != manifest["phases_sha256"]:
        raise ValueError("阶段识别权重与训练记录不一致。")
    with closing(sqlite3.connect(catalog.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        attach(db, companion(catalog), frozen=True)
        mapping, runs = opening_labels(db, manifest, None)
        recorded = [r[0] for r in db.execute("SELECT run_id FROM main.runs ORDER BY rowid")]
        if not runs or runs != recorded[-len(runs):]:
            raise ValueError("动作库与普通分组记录未对齐。")
        labels = {raw:"A"+key for raw,key in mapping["groups"].items()}
        stage_labels = {raw:"A"+key for raw,key in mapping["phases"].items()}
        history = ((json.loads(raw),p) for raw,p in db.execute(
            "SELECT info,phase FROM acts.samples ORDER BY serial"))
        stages = dict(model=phase_digest, labels=stage_labels, catalog=_weights("phases",manifest),
                      transitions=transitions(history,stage_labels))
        allowed = set(labels.values())
        refs, skipped, pooled, held = [], {}, empty_totals(), {}
        if memory.is_file():
            db.execute("ATTACH DATABASE ? AS experience", (memory.resolve().as_uri()+"?mode=ro",))
            pooled = _totals(db)
            root = memory.parent.parent.parent if target!=TARGET else memory.parent.parent
            folder = archive if archive is not None else root/"teacher-live"
            sources, legacy = _archives(db, folder)
            held = _quarantine(db, sources, pooled, target)
            refs, skipped = _references(db, allowed, legacy, expected=target, held=held)
            skipped.update(Counter(item["reason"] for item in held.values()))
    student = policy.open_model(model,digest,None,labels=labels,stages=stages,
                                phase_path=phase_model,target=target).model
    if (student.meta["catalog"] != _weights("groups", manifest)
            or student.meta["runs"] != manifest["runs"]):
        raise ValueError("分组学生和建组样例不一致。")
    # A past silent choice is already in the global pool. Move its count and
    # final return into this group, without double-counting or changing history.
    for row in refs:
        if row["from_pool"]:
            pair = pooled[row["context"]][row["action"]]
            pair[0] -= 1
            pair[1] = round(pair[1]-row.get("original_reward",row["reward"]), 6)
    probabilities(pooled)
    totals = _book(refs, allowed, set(runs))
    record = dict(version=policy.GROUP_VERSION, model=digest, labels=labels, runs=runs, stages=stages,
                  pooled=pooled, references=refs, skipped=skipped, held_injuries=list(held.values()))
    # Preserve the original action order. choice_at uses this order for each draw.
    payload = json.dumps(record, allow_nan=False, separators=(",",":")).encode("utf-8")
    return dict(model=digest, data=data, totals=totals, pooled=pooled, labels=labels,
                stages=stages,phase_data=phase_data,
                phase_scores=stage_book(refs,stage_labels),
                snapshot=payload, references=len(refs), reassigned=sum(r["from_pool"] for r in refs),
                late_posture=sum("late_posture" in r for r in refs), held_injuries=len(held))


def restore(folder, checksum, digest, uid):
    """Replay from the archived opening state, never from today's live catalog."""
    payload = (Path(folder)/policy.SNAPSHOT_FILE).read_bytes()
    if sha256(payload).hexdigest() != checksum:
        raise ValueError("开场分组经验快照校验失败。")
    saved = json.loads(payload)
    if (saved["version"] != policy.GROUP_VERSION or saved["model"] != digest
            or uid in saved["runs"] or not all(policy.group_id(s) for s in saved["labels"].values())):
        raise ValueError("分组快照的编号、模型或来源场次不符。")
    return restore_books(saved, uid)


def restore_books(saved, uid):
    """Materialize both disjoint catalogs from the battle's own opening."""
    probabilities(saved["pooled"])
    saved["totals"] = _book(saved["references"], set(saved["labels"].values()), set(saved["runs"]))
    saved["phase_scores"] = stage_book(saved["references"],saved["stages"]["labels"])
    if ("foundation" in saved) != ("foundation" in saved["stages"]):
        raise ValueError("封版开局记录不完整。")
    if "foundation" in saved:
        base = saved["foundation"]
        index = saved["stages"]["foundation"]
        if (uid in base["runs"] or set(saved["runs"]).intersection(base["runs"])
                or not all(s.startswith("A") for s in saved["labels"].values())
                or not all(s.startswith("B") for s in index["labels"].values())):
            raise ValueError("个人与封版动作库来源或编号重叠。")
        sources = {(r["run_id"], r["frame"]) for r in saved["references"]}
        if any((r["run_id"], r["frame"]) in sources for r in base["references"]):
            raise ValueError("同一次操作不能同时计入两层招式。")
        groups = _book(base["references"], set(index["labels"].values()), set(base["runs"]) | set(saved["runs"]))
        phases = stage_book(base["references"], index["stages"]["labels"])
        for dest, updates in ((saved["totals"], groups), (saved["phase_scores"], phases)):
            for context, labels in updates.items():
                dest.setdefault(context, {}).update(labels)
    return saved

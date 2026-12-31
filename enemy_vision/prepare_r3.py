"""One-time chronological rebuild of the active R3 banks from archived fights.

Run with python -B -m enemy_vision.prepare_r3. No game connection, controller,
manual categories or old action IDs. Publish only a complete, verified tree.
"""
from bisect import bisect_right
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import action_store, action_validation, encounters
from .action_group_features import EXTRA, fragments, student_rows
from .combat_review import associate
from .encounter_training import check_bank
from .exploration_learning import VERSION as SCORE_VERSION, previous_strike
from .group_credit import snapshot
from .guard_control import MS
from .guard_latency import lines
from .motion_discovery import discover
from .motion_features import extract
from .motion_memory import remember
from .motion_student import training_mask
from .pressure import CONTACT_MIN_MS
from .recording import identity, read_run, references
from .recording_features import digest, RECEIPT
from .swing_cycle import VERSION
from .teacher_stream import foreground_session


def _readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True))


def _copy_scores(source, dest):
    """Keep verified global and peril experience. Quarantine all old named cues."""
    if not source.is_file():
        return 0
    if dest.exists():
        raise FileExistsError(dest)
    with _readonly(source) as src, closing(sqlite3.connect(dest)) as out, out:
        src.backup(out)
        out.execute("CREATE TABLE r3_imports(uid TEXT PRIMARY KEY)")
        out.execute("INSERT INTO r3_imports SELECT DISTINCT run_id FROM attempts")
        if out.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("迁移后的选招经验库不完整。")
        return out.execute("SELECT count(*) FROM attempts").fetchone()[0]


def _prior_impacts(scores, uid, run, frames, states):
    """Isolate supported overlaps in legacy cold starts without editing receipts."""
    if not scores.is_file():
        return 0
    with closing(sqlite3.connect(scores)) as db, db:
        rows = db.execute("""
            SELECT frame,action,episode,reward,details FROM attempts
            WHERE run_id=? AND source='verified_live' AND policy=? AND context='pressure'
            AND json_type(details,'$.strategy') IS NULL
            AND json_type(details,'$.previous_receipt_ns') IS NULL""",(uid,SCORE_VERSION)).fetchall()
        if not rows:
            return 0
        journal = lines(run/"teacher/exploration.jsonl")
        plans = {p["frame"]:p for p in journal if p["kind"]=="plan"}
        presses = {(k["frame"],k["end_ns"]) for k in journal
                   if k["kind"]=="key" and k["down"] and k["result"]=="sent" and k["action"] in ("attack","thrust")}
        by_frame = {f["frame"]:identity(f) for f in frames}
        states = [s for s in states if s["coordinate_status"]=="valid"]
        stamps = [s["sample_ns"] for s in states]
        db.execute("""CREATE TABLE IF NOT EXISTS r3_overlaps(
            uid TEXT, frame INTEGER, proof TEXT NOT NULL, PRIMARY KEY(uid,frame))""")
        for frame,action,episode,reward,raw in rows:
            entry = json.loads(raw)
            plan = plans[frame]
            start = entry["start_ns"]
            anchor = entry["pressure_anchor"]
            receipt = plan["pressure"]["receipt_ns"]
            track = by_frame[frame]
            if (track!=by_frame[anchor] or track[:3]!=(uid,entry["segment"],episode)
                    or (entry["run_id"],entry["frame"],entry["episode"],entry["action"],entry["reward"])
                    != (uid,frame,episode,action,reward)
                    or plan["pressure"]["anchor"]!=anchor or (anchor,receipt) not in presses
                    or plan.get("choice")!=action or plan["context"]!="pressure" or receipt>=start
                    or (action=="attack" and (frame,start) not in presses)
                    or (action=="wait" and start!=plan["decision_ns"])):
                raise ValueError("旧场次的追击回执与评分不符。")
            entry["previous_receipt_ns"] = receipt
            i = bisect_right(stamps,start)
            j = bisect_right(stamps,min(entry["observed_until_ns"],start+CONTACT_MIN_MS*MS))
            if i == 0:
                continue
            before = states[i-1]
            for sample in states[i:j]:
                if (identity(before)!=track or identity(sample)!=track
                        or not 0 < sample["sample_ns"]-before["sample_ns"] <= 25*MS):
                    break
                if proof := previous_strike(entry,before,sample):
                    proof.update(start_ns=start,previous_receipt_ns=receipt,pressure_anchor=anchor)
                    db.execute("INSERT INTO r3_overlaps VALUES(?,?,?)",(uid,frame,json.dumps(proof)))
                    break
                before = sample
        return db.total_changes


def _sessions(old, live, boss):
    with _readonly(old/"motions.actions.sqlite3") as db:
        sources = list(db.execute("SELECT uid,source,mode FROM sessions ORDER BY rowid"))
    with _readonly(old/"motions.sqlite3") as db:
        ids = [uid for uid, in db.execute("SELECT run_id FROM runs ORDER BY rowid")]
    if not sources or [s[0] for s in sources] != ids[-len(sources):]:
        raise ValueError("原动作库的场次或先后顺序不完整。")
    seen = set()
    for uid, origin, mode in sources:
        folder = (live/Path(origin).name).resolve()
        if (mode!="recorded" and not (mode=="observations" and boss==encounters.DEFAULT)
                or folder.parent!=live.resolve() or not folder.name.startswith("run-")
                or uid in seen):
            raise ValueError("录像来源不是对应对手的独立实战或观察。")
        seen.add(uid)
        yield uid,folder,mode


def _rebuild_one(boss, record, memory, cache):
    uid, run, mode = record
    meta,frames,states = read_run(run)
    guard = meta.get("guard_test") or {}
    if (meta["run_id"]!=uid or encounters.identify(frames)!=boss or meta.get("boss",boss)!=boss
            or guard.get("replay") or (mode=="recorded" and guard.get("live_input") is not True)
            or any(s["target_id"] not in encounters.TARGETS[boss] for s in states)):
        raise ValueError(f"重建来源的场次、敌人或采集方式不一致。{run.name}")
    extra = np.full((len(frames),EXTRA),np.nan,np.float32)
    vectors,valid = extract(run,frames,states,action_features=extra)
    proposals = list(discover(frames,vectors,valid,extra=extra))
    parts = fragments(frames,vectors,valid,extra,proposals)
    # Outcomes are available only in the post-hoc evidence column. Grouping
    # reads the pixels, geometry and timestamps from the two objects above.
    events = [dict(e,event=i,trial_seq=None) for i,e in enumerate(references(states),1)]
    evidence = associate(proposals,[],events)
    context = dict(mode=mode, rebuilt=VERSION, nominal_fps=meta["nominal_fps"],
                   game_speed=meta.get("game_speed"))
    _,report = remember(memory,uid,proposals,source=run,context=context,evidence=evidence,
                        controls=True,grouping=(action_store.companion(memory),parts))
    overlaps = _prior_impacts(memory.with_name("exploration.sqlite3"),uid,run,frames,states)
    guards = lines(run/"teacher/actions.jsonl") if mode=="recorded" else None
    allowed,resets = training_mask(frames,valid,extra,guards)
    with cache.open("xb") as f:
        np.savez_compressed(f,uid=uid,indices=[q["frame"] for q in frames],
                            rows=student_rows(vectors,extra),valid=allowed,resets=resets)
    summary = report["action_groups"]
    return dict(run_id=uid,folder=run.name,frames=len(frames),available=int(allowed.sum()),
                compacted=(run/RECEIPT).is_file(),mode=mode,held_overlaps=overlaps,
                **{k:summary[k] for k in (
                    "candidates","incomplete","low_visibility","usable","recognized",
                    "reversed_matches","after","phases_after")})


def _build_boss(boss, old, live, staging, stop):
    folder = encounters.bank(boss,staging)
    folder.mkdir(parents=True,exist_ok=True)
    catalog = folder/"motions.sqlite3"
    scores = folder/"exploration.sqlite3"
    attempts = _copy_scores(old/scores.name,scores)
    sessions = list(_sessions(old,live,boss))
    inputs, history = {}, []
    for i,record in enumerate(sessions,1):
        if stop():
            raise InterruptedError("已取消本轮重建。")
        print(f"{encounters.title(boss)} {i}/{len(sessions)}  {record[1].name}",flush=True)
        cache = staging/f"{boss}-{i}.npz"
        history.append(_rebuild_one(boss,record,catalog,cache))
        inputs[record[0]] = cache
    state = action_store.verify(catalog)
    size, shared = check_bank(folder,outputs=staging)
    data = dict(**state,boss=boss,sessions=history,original_scores=attempts,trained=False)
    if size>=2 and shared:
        model = catalog.with_suffix(f".action-check-{size:08d}")
        meta = action_validation.build(catalog,model,workers=1,prepared=inputs)
        action_validation.load_check(catalog,model,None)
        initial = snapshot(scores,model,catalog,archive=live,target=encounters.PRIMARY[boss])
        data.update(trained=True,train_frames=meta["frames"],references=initial["references"],
                    held_injuries=initial["held_injuries"],transitions=len(initial["stages"]["transitions"]),
                    skipped=json.loads(initial["snapshot"])["skipped"])
    return data


def _fingerprints(banks):
    return {str(p):digest(p) for _,bank in banks
            for p in (bank/"motions.sqlite3",bank/"motions.actions.sqlite3",bank/"exploration.sqlite3")
            if p.is_file()}


def rebuild():
    root = encounters.ROOT.resolve()
    legacy = root/"teacher-memory"
    live = root/"teacher-live"
    dest = encounters.bank(encounters.DEFAULT)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"已存在独立经验库，拒绝覆盖。{dest}")
    banks = []
    for k in (encounters.DEFAULT, *sorted(set(encounters.BY_KEY)-{encounters.DEFAULT})):
        source = legacy if k==encounters.DEFAULT else legacy/k
        if any((source/p).exists() for p in ("motions.sqlite3","motions.actions.sqlite3","exploration.sqlite3")):
            if source.resolve()!=source or not (source/"motions.actions.sqlite3").is_file():
                raise ValueError(f"不能确认独立实战库。{source}")
            banks.append((k,source))
    if not banks:
        raise ValueError("找不到可重建的实战记录。")
    with foreground_session(live) as stop, TemporaryDirectory(dir=root,prefix=".r3-") as tmp:
        staging = Path(tmp)
        before = _fingerprints(banks)
        stats = [_build_boss(k,source,live,staging,stop) for k,source in banks]
        ready = encounters.bank(encounters.DEFAULT,staging)
        report = dict(version=VERSION,original=before,banks=stats)
        (ready/"rebuild.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        if (stop() or dest.exists() or dest.is_symlink() or before!=_fingerprints(banks)
                or dest.resolve()!=root/dest.name or ready.resolve().parent!=staging.resolve()):
            raise ValueError("重建被中止、原数据有变化或目标目录异常，未发布。")
        ready.rename(dest)
    return report


if __name__=="__main__":
    cv2.setNumThreads(1)
    result = rebuild()
    for item in result["banks"]:
        print(f'{encounters.title(item["boss"])}已重建 {item["runs"]} 场，'
              f'{item["groups"]} 组，{item["phases"]} 个阶段。'
              + ("已发布学生。" if item["trained"] else "等待独立场次。"))

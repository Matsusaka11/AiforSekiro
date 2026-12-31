"""Offline test of grouped-action versus phase recognition. Never sends input.

The forecasts are produced with raw chronological features first. Only then
are opening teacher decisions joined for scoring. A teacher may add new
phases or retire IDs; immutable founding observations identify the catalog.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np

from .action_store import attach, companion, verify, SUPPORT
from .action_group_features import EXTRA, current_row, student_rows
from .motion_features import extract
from .motion_student import MotionStudent, assess, recognize, training_mask
from .guard_latency import lines
from .recording import read_run


def bundle(memory):
    memory = Path(memory)
    original = memory.with_suffix(".action-check")
    # New opponents' students are published as complete, immutable directories.
    # An interrupted fit never shadows an earlier verified student.
    if memory.name=="motions.sqlite3":
        trained = [p for p in memory.parent.glob(original.name+"-"+"[0-9]"*8)
                   if p.is_dir() and (p/"manifest.json").is_file()]
        if trained:
            return max(trained)
    return original


def _fingerprint(db, count):
    digest = sha256()
    refs = Counter()
    for i, target, uid, start, blob in db.execute("""SELECT phase,target,uid,start,window
            FROM acts.samples WHERE founder=1 AND phase<=? ORDER BY phase,serial""", (count,)):
        refs[i] += 1
        digest.update(json.dumps([i, target, uid, start]).encode())
        digest.update(blob)
    if not count or refs != Counter({i:SUPPORT for i in range(1, count+1)}):
        raise ValueError("缺少建组原始片段。")
    return digest.hexdigest()


def _weights(kind, meta):
    key = json.dumps([kind,meta["identity"],meta["runs"],meta["mapping"]],sort_keys=True).encode()
    # Bind the model to this class space, source list and group mapping.
    return "actions/"+kind+"/"+sha256(key).hexdigest()


def build(memory, destination, workers=2, *, prepared=None):
    """Fit two separate learners from a shared read-only teacher snapshot."""
    from .train_motion import examples, train

    memory, destination = Path(memory).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    verify(memory)
    samples = defaultdict(list)
    with closing(sqlite3.connect(memory.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        attach(db, companion(memory), frozen=True)
        sources = list(db.execute("SELECT uid,source,mode FROM acts.sessions ORDER BY rowid"))
        if not sources or any(mode=="replay" for _,_,mode in sources):
            raise ValueError("普通动作对照需要独立的实机观察库。")
        mapping = dict(db.execute("SELECT id,action FROM acts.phases ORDER BY id"))
        identity = _fingerprint(db,len(mapping))
        for uid, raw, p in db.execute("""SELECT uid,info,phase FROM acts.samples
                WHERE phase IS NOT NULL ORDER BY serial"""):
            m = json.loads(raw)
            if m["run_id"] != uid:
                raise ValueError("动作样例的来源不一致。")
            samples[uid].append(dict(m,label=p))
    meta = dict(identity=identity, runs=[uid for uid,_,_ in sources],
                mapping={str(p):int(a) for p,a in mapping.items()})
    destination.mkdir(parents=True, exist_ok=False)

    def features(record):
        uid, folder, _ = record
        run = Path(folder)
        if prepared is not None:
            # Only the current rebuild's private scratch directory. The UID
            # indexes a path created in this process, never a path from SQL.
            frames = lines(run/"teacher/frames.jsonl")
            with np.load(prepared[uid],allow_pickle=False) as z:
                if (str(z["uid"])!=uid or any(q["run_id"]!=uid for q in frames)
                        or not np.array_equal(z["indices"],[q["frame"] for q in frames])):
                    raise ValueError("重建特征的场次或帧号与训练来源不一致。")
                return examples(frames,z["rows"],z["valid"],samples[uid],resets=z["resets"])
        cfg, frames, states = read_run(run)
        if cfg["run_id"] != uid:
            raise ValueError("训练画面与分组库的场次不一致。")
        extra = np.full((len(frames), EXTRA), np.nan, np.float32)
        vectors, valid = extract(run,frames,states,action_features=extra)
        log = run/"teacher/actions.jsonl"
        allowed, resets = training_mask(frames, valid, extra, lines(log) if log.is_file() else None)
        return examples(frames, student_rows(vectors, extra), allowed, samples[uid], resets=resets)

    x, y = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(data, labels) in enumerate(pool.map(features, sources),1):
            x.append(data)
            y.append(labels)
            print(f"已读取第 {i}/{len(sources)} 场，{len(data)} 个训练帧。",flush=True)
    labels = np.concatenate(y)
    data = np.concatenate(x)
    x.clear()
    if set(np.unique(labels)) != {0,*mapping}:
        raise ValueError("部分组内片段没有可用的学生输入。")
    by_group = np.array([0]+[mapping[p] for p in range(1,len(mapping)+1)],np.int32)
    for kind, target in (("groups",by_group[labels]),("phases",labels)):
        output = destination/(kind+".npz")
        train(data,target,meta["runs"],_weights(kind,meta),output)
        meta[kind+"_sha256"] = sha256(output.read_bytes()).hexdigest()
    meta["frames"] = len(labels)
    with (destination/"manifest.json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)
    print(f"已训练分组及阶段识别器。共 {len(set(mapping.values()))} 个动作组，{len(mapping)} 种组内片段。",flush=True)
    return meta


def opening_labels(db, meta, uid):
    """Resolve the training labels in the same read transaction as past credits."""
    if uid in meta["runs"]:
        raise ValueError("该场参与过分组学生训练，不能用来验收。")
    seen = [u for u, in db.execute("SELECT uid FROM acts.sessions ORDER BY rowid")]
    if seen[:len(meta["runs"])] != meta["runs"] or uid in seen:
        raise ValueError("动作学生与当前开局库的场次不匹配。")
    if _fingerprint(db,len(meta["mapping"])) != meta["identity"]:
        raise ValueError("动作学生和开局库的建组样例不一致。")
    current = dict(db.execute("SELECT id,action FROM acts.phases"))
    groups, phases = {}, {}
    for stage,old in meta["mapping"].items():
        label = f"{current[int(stage)]:03}"
        key = f"{old:03}"
        if groups.setdefault(key,label) != label:
            raise ValueError("动作组已拆分，需要独立重新训练。")
        phases[f"{int(stage):03}"] = label
    return {"groups":groups, "phases":phases}, seen


def load_check(memory, directory, uid):
    """Determine a frozen phase-to-action mapping before the new combat update."""
    directory = Path(directory)
    meta = json.loads((directory/"manifest.json").read_text("utf-8"))
    with closing(sqlite3.connect(Path(memory).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        attach(db, companion(memory), frozen=True)
        mapping, _ = opening_labels(db, meta, uid)
    models = {}
    for kind in ("groups","phases"):
        src = directory/(kind+".npz")
        if sha256(src.read_bytes()).hexdigest() != meta[kind+"_sha256"]:
            raise ValueError("战后动作学生的权重校验失败。")
        model = MotionStudent(src)
        labels = mapping[kind]
        if (model.meta["catalog"] != _weights(kind,meta) or model.meta["runs"] != meta["runs"]
                or {f"{i:03}" for i in model.classes if i} != set(labels)):
            raise ValueError("战后动作学生的标签与建组记录不一致。")
        models[kind] = model
    return models, mapping, meta


class ChoiceReplay:
    """Recreate the guard's geometry clock after control has been released."""
    def __init__(self, models, guards, plans, *, target):
        from .motion_policy import CONTEXTS, MotionCue
        self.cues = {k:MotionCue(m, target=target) for k,m in models.items()}
        self.guards = {a["frame"]:a for a in guards if a["kind"]!="safety"}
        # Exclude approach, escape, peril and non-strategic movement plans.
        self.plan, self.recorded = {}, {}
        for p in plans:
            if (p["kind"]=="plan" and p.get("choice") and "strategy" in p
                    and p.get("context") in CONTEXTS):
                self.plan[p["frame"]] = p["context"]
                self.recorded[p["frame"]] = p["strategy"].get("cue")
        self.samples = []
        self.error = None
        self.geo = None

    def observe(self, frame, image, recent):
        if not self.plan or self.error is not None:
            return
        from .weapon_geometry import Geometry
        try:
            k = frame["frame"]
            guard = self.guards[k]
            row = None
            if guard["kind"] == "decision":
                if self.geo is None:
                    self.geo = Geometry()
                row = self.geo.observe(frame, image, recent)
                if (row["world"] or {}).get("sample_ns") != guard.get("position_sample_ns"):
                    raise ValueError("坐标采样时间与防御日志不符。")
            else:
                self.geo = None
            sample = current_row(frame, image, row, recent)
            for cue in self.cues.values():
                cue.push(frame,guard,row,image=image,recent=recent,sample=sample)
            if k in self.plan:
                answers = {name:cue.recognize() for name,cue in self.cues.items()}
                self.samples.append(dict(frame=k,episode=frame["episode"],context=self.plan[k],
                                         answers=answers,recorded=self.recorded[k]))
        except (ValueError, KeyError, IndexError, TypeError, cv2.error) as exc:
            self.error = str(exc)


def _cue_results(points, rows, mapping):
    """Keep the group and the exact phase separate, even when both agree."""
    from bisect import bisect_right
    from .motion_policy import combine_votes
    stages = {key:"A"+label for key,label in mapping["phases"].items()}
    starts = [m["start"] for m in rows]
    samples = []
    for point in points:
        i = bisect_right(starts,point["frame"])-1
        m = rows[i] if i>=0 and point["frame"]<rows[i]["end"] else None
        expected = m["action"]["action_before"] if m else None
        phase = m["action"]["phase_before"] if m else None
        item = dict(**point, teacher=expected, teacher_phase=phase, start=m and m["start"])
        for k in ("groups","phases"):
            raw = point["answers"][k]
            item[k] = "A"+mapping[k][raw["label"]] if raw else None
        pick = point["answers"]["phases"]
        item["phase"] = int(pick["label"]) if pick else None
        group = point["answers"]["groups"]
        if group:
            group = dict(group,label=item["groups"])
        combined = combine_votes(group,pick,stages)
        item["combined"] = (combined or {}).get("label")
        item["combined_phase"] = (combined or {}).get("phase")
        if "recorded" in point:
            # The historical transition table is a separate prior, not an
            # observation that should be re-created from this fight's footage.
            recorded = point["recorded"]
            observed = {k:v for k,v in recorded.items() if k!="transitions"} if recorded else None
            item["reproduced"] = combined==observed
        samples.append(item)
    stats = {}
    for k in ("groups","phases","combined"):
        available = [q for q in samples if q[k]]
        judged = [q for q in available if q["teacher"]]
        stats[k] = dict(identified=len(available), agree=sum(x["teacher"]==x[k] for x in judged),
                        disagree=sum(x["teacher"]!=x[k] for x in judged), unknown=len(available)-len(judged),
                        silent=len(samples)-len(available))
        if k in ("phases","combined"):
            key = "phase" if k=="phases" else "combined_phase"
            stats[k]["phase_agree"] = sum(bool(x[key]) and x["teacher_phase"]==x[key] for x in judged)
    stats["combined"]["mismatches"] = sum(x.get("reproduced") is False for x in samples)
    return stats,samples


def evaluate(check, trace, frames, vectors, valid, rows, output, *, resets=None):
    """Use opening IDs, never recalculate them from a post-fight action bank."""
    from types import SimpleNamespace
    models, mapping, meta = check
    if any(f["run_id"] in meta["runs"] for f in frames):
        raise ValueError("训练画面不能用作跨场识别对照。")
    # Predict before any association with the retrospective teacher.
    forecasts = {}
    for kind, model in models.items():
        model.reset()
        forecasts[kind] = recognize(model,frames,vectors,valid,resets=resets)
    segments = {}
    result = dict(training_runs=len(meta["runs"]),training_frames=meta["frames"], trials={})
    phase, action = [], []
    for row in rows:
        q = row["action"]
        phase.append(dict(row, frozen_id=f'{q["phase_before"]:03}' if q["phase_before"] else None))
        action.append(dict(row, frozen_id=q["action_before"][1:] if q["action_before"] else None))
    for kind, (votes,cost) in forecasts.items():
        conversion = mapping[kind]
        # Keep the same first stable instant. Mapping never turns two different
        # consecutive phase guesses into a stable group guess.
        converted = [dict(p, stable=conversion.get(p["stable"])) for p in votes]
        proxy = SimpleNamespace(classes=[0]+sorted({int(k) for k in conversion.values()}))
        stats = assess(proxy,converted,cost,action)
        segments[kind] = stats.pop("segments")
        result["trials"][kind] = {k:stats[k] for k in
            ("classifiable","first_correct","first_wrong","silent","not_trained","no_teacher_id")}
        if kind=="phases":
            exact = assess(models[kind],votes,cost,phase)
            segments["phase_exact"] = exact.pop("segments")
            result["trials"]["phase_exact"] = {k:exact[k] for k in result["trials"][kind]}
    samples = []
    if trace.error is not None or len(trace.samples) != len(trace.plan):
        result["choice_error"] = trace.error or "可复现的选择时刻不完整。"
    else:
        counts,samples = _cue_results(trace.samples,rows,mapping)
        result.update(choices=len(samples), at_choices=counts)
    detail = dict(summary=result, training=meta, samples=samples, segments=segments)
    with (Path(output)/"action-students.json").open("x",encoding="utf-8") as stream:
        json.dump(detail,stream,ensure_ascii=False,allow_nan=False,indent=2)
    return result

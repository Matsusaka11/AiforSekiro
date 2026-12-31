"""Audit real attempts after input has stopped, then commit each decision at most once."""
from collections import deque
from contextlib import closing
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
import sqlite3
from time import perf_counter_ns

from .arena import locate
from .counter_intent import CounterWatch
from .exploration_insights import approach_summary, counter_counts, draw_changes, pressure_counts, reward_changes
from .exploration_learning import (FOLLOW_MS, LEGACY_VERSION, PREVIOUS_VERSION, RIPOSTE_VERSION, VERSION,
                                   SCORING_VERSION, RoundTeacher, combat_return, empty_totals, probabilities)
from .exploration import VERSION as CONTROLLER_VERSION, Warning
from .exploration_policy import (CALM_MS, KEYMAP, OPENING, calm_weights,
                                 calm_window, choice_at)
from .guard_control import FRAME_LIMIT
from .peril_memory import (Catalog, DELAYS, PerilClip, VERSION as PERIL_VERSION, decide, record)
from .pressure import PressureWatch, VERSION as PRESSURE_VERSION
from .exploration_review import active_summary, audit as audit_exploration, follow_up
from .exploration_progress import feedback, uninterrupted
from .guard_latency import checked, distribution, lines
from .position_pairs import past_sample
from .recording import image_at
from .weapon_geometry import Geometry, _world
from . import approach_policy, motion_policy, encounters, battle_coach
from . import release_memory as release


VERSIONS = (LEGACY_VERSION,PREVIOUS_VERSION,RIPOSTE_VERSION,VERSION)


def _overlaps(db):
    """Excluded historical follow-ups, indexed by the same immutable receipt."""
    if not db.execute("PRAGMA table_info(r3_overlaps)").fetchone():
        return {}
    return {(uid,frame):(action,reward) for uid,frame,action,reward in db.execute("""
        SELECT h.uid,h.frame,a.action,a.reward FROM r3_overlaps h
        JOIN attempts a ON a.run_id=h.uid AND a.frame=h.frame
        WHERE a.policy=? AND a.context='pressure' AND a.source='verified_live'
          AND json_type(a.details,'$.strategy') IS NULL""",(VERSION,))}


def _totals(db):
    result = empty_totals()
    for policy, context, action, n, score in db.execute(
            "SELECT policy,context,action,count(*),sum(reward) FROM attempts "
            "WHERE policy IN (?,?,?,?) AND json_extract(details,'$.move_id') IS NULL "
            "AND json_extract(details,'$.strategy.cue.label') IS NULL "
            "GROUP BY policy,context,action", VERSIONS):
        # v1's 'jump' was Space and 'step' was W+Shift. The user confirmed
        # the opposite in-game meaning. Preserve the original receipts and IDs.
        if policy == LEGACY_VERSION and context in ("peril_close","peril_far"):
            action = {"jump": "step", "step": "jump"}.get(action, action)
        if context not in result or action not in result[context]:
            raise ValueError("探索库中有无法识别的操作。")
        result[context][action][0] += n
        result[context][action][1] += score
    for action, score in _overlaps(db).values():
        pair = result["pressure"][action]
        pair[0] -= 1
        pair[1] = round(pair[1]-score,6)
    # The append-only ledger must still replay and deduplicate old runs.
    # Reprice only the old ranged decisions when building the new opening.
    for action, raw in db.execute(
            "SELECT action,details FROM attempts WHERE policy IN (?,?,?,?) "
            "AND context='approach' AND json_extract(details,'$.terms.reach') <> 0 "
            "AND json_extract(details,'$.move_id') IS NULL "
            "AND json_extract(details,'$.strategy.cue.label') IS NULL ORDER BY rowid", VERSIONS):
        row = json.loads(raw)
        result["approach"][action][1] += combat_return(row) - row["reward"]
    for pair in result["approach"].values():
        pair[1] = round(pair[1],6)
    probabilities(result)
    return result


def _perils(db, boss=None):
    book = Catalog(release.perils(boss))
    for raw, in db.execute("SELECT details FROM attempts WHERE policy IN (?,?) "
                           "AND context IN ('peril_close','peril_far') ORDER BY rowid",(RIPOSTE_VERSION,VERSION)):
        trial = json.loads(raw)
        if trial.get("move_id") and record(book,trial)!=trial["move_id"]:
            raise ValueError("无法从已核对的危招操作重建编号。")
    return dict(book)


def load_perils(path):
    path = Path(path)
    boss = release.source(path)
    if not path.exists():
        return release.perils(boss)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        release.check_ledger(db, boss)
        return _perils(db, boss)


def motion_snapshot(path, catalog, *, target=encounters.GENICHIRO, verify=False):
    """Only the action groups learned for this opponent can guide exploration."""
    from .action_validation import bundle
    from .group_credit import snapshot
    boss = release.source(path)
    directory = bundle(catalog)
    if boss is None:
        return snapshot(path, directory, catalog, target=target)
    if Path(catalog).absolute() != encounters.bank(boss) / "motions.sqlite3":
        raise ValueError("个人动作库与封版对手不匹配。")
    current = snapshot(path, directory, catalog, target=target) if directory.is_dir() else None
    return release.opening(boss, path, target, current, verify=verify)


def load(path):
    path = Path(path)
    if not path.exists():
        return empty_totals()
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        release.check_ledger(db, release.source(path))
        return _totals(db)


def _commit(path, rows, source, *, version=VERSION):
    path = Path(path)
    rows = list(rows)
    boss = release.source(path)
    if release.BASE is not None:
        if path.resolve().is_relative_to(release.BASE.resolve()):
            raise ValueError("封版经验不能写入。")
        release.check_new_runs(boss, (row["run_id"] for row in rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            policy TEXT NOT NULL, run_id TEXT NOT NULL, frame INTEGER NOT NULL,
            episode INTEGER NOT NULL, context TEXT NOT NULL, action TEXT NOT NULL,
            reward REAL NOT NULL CHECK (reward BETWEEN -1 AND 1),
            source TEXT NOT NULL, details TEXT NOT NULL, PRIMARY KEY(policy,run_id,frame))""")
        release.check_ledger(db, boss, writing=True)
        initial_changes = db.total_changes  # The base-version marker is not an attempt.
        prior = _totals(db)
        for row in rows:
            if row["exclusion"]:
                continue
            data = json.dumps(row, sort_keys=True, allow_nan=False, separators=(",",":"))
            ident = (version,row["run_id"],row["frame"])
            found = db.execute("SELECT policy,details FROM attempts WHERE run_id=? AND frame=? "
                               "AND policy IN (?,?,?,?)", (*ident[1:],*VERSIONS)).fetchone()
            if found:
                if found != (version,data):
                    raise ValueError("同一帧的收益记录发生变化，本次更新已撤销。")
                continue
            db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?)",
                       (*ident,row["episode"],row["context"],row["action"],row["reward"],source,data))
        current = _totals(db)
        if any(r.get("move_id") for r in rows):
            _perils(db, boss)  # Roll back if another writer changed our numbering.
        return dict(added=db.total_changes - initial_changes, before=probabilities(prior),
                    after=probabilities(current), totals=current)


def _check_draw(plan, weights, saved, draw, *, rules=None, cue=None, digest=None, active_approach=False, practice=None):
    """A delayed peril input must match the draw that scheduled it."""
    group, pick, action = plan.get("context"), plan.get("choice"), plan.get("action")
    ordinary = rules is not None and group in motion_policy.CONTEXTS and bool(pick)
    if "practice" in plan and (not pick or group not in motion_policy.CONTEXTS):
        raise ValueError("不允许在普通选招以外安排实践。")
    if ("strategy" in plan) != ordinary:
        raise ValueError("普通动作策略和出手记录不匹配。")
    if action in ("jump","step") and (saved or group is not None):
        if (not draw or draw.get("choice") != action or draw.get("context") != group
                or draw["source_ns"] != plan.get("chosen_ns")
                or draw["authorization"] != plan["authorization"]
                or draw["segment"] != plan["segment"]
                or draw["probabilities"] != plan.get("probabilities")):
            raise ValueError("危招操作和当初抽到的动作不一致。")
        draw = None
    if action in ("approach","attack","circle","thrust") and pick != action:
        raise ValueError("探索抽到的动作和实际发出的动作不一致。")
    if action=="thrust" and group!="after_mikiri":
        raise ValueError("长按反击缺少对应的识破选择。")
    if not pick or group == "escape":
        return draw
    actual = plan.get("probabilities", {})
    if (group not in OPENING or pick not in OPENING[group] or actual.keys() != OPENING[group].keys()
            or any(not isfinite(v) or v <= 0 for v in actual.values())
            or abs(sum(actual.values())-1.) > 1.e-9):
        raise ValueError("探索抽签缺少有效的选择概率。")
    expected = weights[group]
    far = active_approach and group == "approach"
    if far:
        expected = approach_policy.distribution(expected, plan.get("advance_ms"))
        if (choice_at(expected, plan.get("roll", -1)) != pick
                or (action, plan.get("move")) != (("approach", "W") if pick == "approach" else (None, None))):
            raise ValueError("远距前进或等待的抽签与按键无法复现。")
    if group == "near" and plan.get("calm_ms", 0) >= CALM_MS:
        if (not plan.get("axis") or not plan.get("lock") or plan.get("sweep")
                or plan["calm_ms"] > plan.get("quiet_ms", 0) or plan.get("distance", 99) > 2.05
                or not calm_window(plan.get("score"), plan.get("threat"), plan.get("closing"), plan.get("height"))):
            raise ValueError("提前出刀缺少连续的近身低威胁画面。")
        expected = calm_weights(expected)
    if ordinary:
        calm = group == "near" and plan.get("calm_ms", 0) >= CALM_MS
        expected, info = motion_policy.decide(rules, group, calm, cue.recognize(), digest)
        if plan["strategy"] != info:
            raise ValueError("普通动作编号或阶段无法从当时的画面复现。")
    if group in motion_policy.CONTEXTS and (ordinary or practice is not None or "practice" in plan):
        roll = plan.get("roll",-1)
        expected, instruction = battle_coach.advise(expected,roll,group,plan.get("strategy"),practice)
        if (instruction != plan.get("practice") or battle_coach.choose(expected,roll,instruction) != pick
                or (pick == "wait" and action is not None)
                or (pick != "wait" and action != pick)):
            raise ValueError("普通动作编号、实践方案、抽签或应对方式无法从当时的画面复现。")
    if (saved or ordinary or far or "practice" in plan) and any(abs(v-expected[k]) > 1.e-9
                                                               for k,v in actual.items()):
        raise ValueError("决策中的探索概率与当轮开始前的经验不一致。")
    return plan if group in ("peril_close","peril_far") else draw


def _audit_peril(clip,frame,plan,recent,images,rules,weights,prior,warning):
    """Rebuild each sampled image and position before verifying the matched policy."""
    auth = plan["authorization"]
    sample_ns = plan.get("sample_ns")
    if clip.anchor or plan.get("peril_start"):
        v = height = None
        if sample_ns is not None:
            _,s = past_sample(frame,recent,None)
            if not s or s["sample_ns"]!=sample_ns:
                raise ValueError("无法复现危招观察期间的已确认坐标。")
            v = locate(frame["target_id"],s["wolf_xyz"],s["enemy_xyz"])
            # Online geometry projects the completed sample to the earlier
            # of capture start and image time using the past velocity.
            height = _world(frame,s)["height"]
            if plan.get("height")!=height or (v and plan.get("distance")!=v.distance):
                raise ValueError("危招取样和实战几何计算结果不一致。")
        if clip.anchor:
            clip.push(frame,auth,plan.get("lock"),v.distance if v else None,height,sample_ns,
                      lambda:image_at(images,frame))
    if plan.get("peril_start"):
        group = plan["peril_start"]
        if (group not in DELAYS or plan.get("delay_ms")!=DELAYS[group] or plan.get("warn",0)<.72
                or plan.get("choice") or plan.get("action") or not plan.get("lock")
                or v is None or (v.distance>=2.)!=(group=="peril_far")):
            raise ValueError("无法核对危招预警及起始距离。")
        if (not prior or prior[1]["authorization"]!=auth or prior[1]["result"]=="blocked"
                or prior[0]["segment"]!=frame["segment"]
                or not 0<frame["source_ns"]-prior[0]["source_ns"]<FRAME_LIMIT
                or any(p.get("warn",0)<.72 or warning(image_at(images,f),p.get("lock"))<.72
                       for f,p in (prior,(frame,plan)))):
            raise ValueError("不能从相邻两张原图复现危招预警。")
        clip.begin(frame,group,auth)
    if plan.get("peril") or plan.get("action") in ("jump","step"):
        g,k = plan.get("context"),plan.get("action")
        if (not clip.anchor or g not in DELAYS or plan.get("due_ns")!=clip.end
                or plan.get("chosen_ns")!=frame["source_ns"] or plan.get("choice")!=k
                or k not in ("jump","step")):
            raise ValueError("危招缺少前序预警或实发选择不符。")
        data = clip.finish(clip.anchor["source_ns"],g,frame["source_ns"])
        info,odds = decide(data,rules,weights[g])
        if (plan.get("peril")!=info or plan["probabilities"]!=odds or odds[k]<=0
                or choice_at(odds,plan.get("roll",-1))!=k):
            raise ValueError("危招轨迹、招式编号或动作概率没有通过复核。")
        return True
    # An archived v8 pause discarded the pending clip at the time of capture.
    if plan["result"]=="blocked" or plan["state"] in ("unsafe_step","finisher"):
        clip.clear()
    return False


def reconstruct(frames, states, actions, journal, cfg, *, images, costs=None, guard_rows=None):
    """Recreate one shared-model session using its opening state and recorded inputs."""
    from . import credit_timing, knockdown, reflection_guard
    if images is None or cfg.get("student_type") != reflection_guard.ROLE:
        raise ValueError("评分需要共享防御记录和完整的原始画面。")
    if not cfg["live_input"] or cfg["binding"]!="right-mouse" or cfg.get("replay"):
        raise ValueError("模拟或回放不能写入实战探索库。")
    if (not frames or not states or any(s["run_id"] != frames[0]["run_id"] for s in states)
            or any(x["sample_ns"] >= y["sample_ns"] for x,y in zip(states,states[1:]))
            or any(x["source_ns"] >= y["source_ns"] for x,y in zip(frames,frames[1:]))
            or any(g["timeline"]!="live" or g["result"] in ("failed","simulated") for g in actions)):
        raise ValueError("探索来源、时间线或实发回执异常。")
    plans, keys = audit_exploration(frames, actions, journal, cfg, states=states)
    target = encounters.PRIMARY[encounters.identify(frames)]
    if any(not encounters.same_boss(target,s["target_id"]) for s in states):
        raise ValueError("本场的坐标记录混入其他敌人。")
    guards = {a["frame"]:a for a in actions if a["kind"]!="safety"}
    controller = cfg["exploration"]
    saved = controller.get("teacher")
    first = plans[0]
    if (controller.get("keymap") != KEYMAP or first.get("keymap") != KEYMAP
            or controller.get("version") not in ("exploration-8", CONTROLLER_VERSION)
            or first.get("policy_version") != controller["version"]
            or not saved or saved.get("version") != VERSION or saved.get("frozen")
            or any(p.get("frozen") for p in plans)):
        raise ValueError("当前探索控制器、计分版本或开局记录无法核实。")
    if first.get("attribution") != credit_timing.VERSION or saved.get("attribution") != credit_timing.VERSION:
        raise ValueError("首帧与教师记录的受击归因方式不一致或版本未知。")
    if first.get("scoring") != SCORING_VERSION or saved.get("scoring") != SCORING_VERSION:
        raise ValueError("首帧与教师记录的计分方式不一致或版本未知。")
    if first.get("warning_model") != controller.get("warning_model"):
        raise ValueError("首帧与复盘记录的危字识别模型不一致。")
    for field, version in (("pressure_version", PRESSURE_VERSION), ("peril_version", PERIL_VERSION),
                           ("rise_version", knockdown.VERSION), ("approach_version", approach_policy.VERSION)):
        if controller.get(field) != version or first.get(field) != version:
            raise ValueError(f"首帧与开场策略版本不一致。{field}")
    if "pressure" not in saved["initial"]:
        raise ValueError("缺少本场开局的连续进攻策略。")
    if any("timing" in g or "baseline_suggest" in g for g in actions):
        raise ValueError("不接受外部干预防御时机的记录。")

    extension = controller.get("motion_version")
    digest = controller.get("motion_model")
    checksum = controller.get("motion_snapshot")
    grouped = extension == motion_policy.GROUP_VERSION
    if (extension not in (None,motion_policy.GROUP_VERSION)
            or any(controller.get(k) != first.get(k) for k in ("motion_version","motion_model","motion_snapshot"))
            or bool(checksum) != grouped or bool(digest) != grouped or ("initial_motions" in saved) != grouped):
        raise ValueError("普通动作策略版本或识别器与开场记录不匹配。")
    initial = saved["initial"]
    cue = geometry = motions = None
    verifier = reflection_guard.Verifier(cfg["reflection"],images,frames[0]["run_id"])
    if grouped:
        from .group_credit import restore
        folder = Path(images) / "teacher"
        snap = restore(folder, checksum, digest, frames[0]["run_id"])
        motions = snap["totals"]
        if initial != snap["pooled"] or saved["initial_motions"] != motions:
            raise ValueError("分组快照与教师的开局经验不一致。")
        cue = motion_policy.open_model(folder/motion_policy.MODEL_FILE, digest, frames[0]["run_id"],
                                       labels=snap["labels"],target=target,stages=snap["stages"])
    tc = RoundTeacher(initial,keep_rows=True,target=target,perils=saved["initial_perils"],
                      motions=motions,grouped=grouped,coaching=True,
                      stages=snap["phase_scores"] if grouped else None)
    clip = PerilClip()
    wall_plan = cfg["exploration"].get("wall_plan") or {}
    closeup = bool(wall_plan.get("local") or wall_plan.get("collect_local"))
    warning = Warning(closeup=closeup, expected=controller.get("warning_model"))
    prior = None
    if controller.get("opening") != tc.weights:
        raise ValueError("开场探索概率与战前经验不符。")
    recent = deque(maxlen=96)
    pos = 0
    delayed = []
    draw = None
    watch, pressure, rise = CounterWatch(), PressureWatch(), knockdown.Rise()
    auth = None
    for i,(frame,plan) in enumerate(zip(frames,plans,strict=True)):
        if i and i%5000==0:
            print(f"战后核对操作与评分，已处理 {i:,} / {len(frames):,} 帧。",flush=True)
        cutoff = min(frame["capture_start_ns"],frame["source_ns"])
        while pos < len(states) and states[pos]["sample_ns"] <= cutoff:
            recent.append(states[pos])
            pos += 1
        g = guards[frame["frame"]]
        rise.verify(frame, recent, g, plan, keys.get(frame["frame"], ()), lambda: image_at(images, frame))
        if plan.get("rise"):
            clip.clear()
            watch.clear()
            pressure.clear()
            draw = None
        # Match the controller's order. Skipping a frame cuts the visual track.
        observed = None
        pixels = None
        if g["kind"] == "decision":
            if geometry is None:
                geometry = Geometry()
            pixels = image_at(images,frame)
            observed = geometry.observe(frame,pixels,recent)
            verifier.verify(frame,g,observed,pixels)
            if guard_rows is not None and verifier.student.current is not None:
                guard_rows[i] = verifier.student.current[-1]
        else:
            geometry = None
            verifier.skip()
        if cue is not None:
            cue.push(frame,g,observed,image=pixels,recent=recent)
        if auth != plan["authorization"]:
            watch.clear()
            pressure.clear()
        auth = plan["authorization"]
        signal = None
        chain = None
        tracking = pressure.anchor is not None
        if (watch.context or tracking) and g["result"]!="blocked" and g["request"]!="press":
            counter_pixels = (pixels if watch.context=="after_deflect"
                      and watch.confirmed is None else None)
            view = None
            if plan.get("sample_ns") is not None:
                _, pair = past_sample(frame,recent,None)
                if not pair or pair["sample_ns"]!=plan["sample_ns"]:
                    raise ValueError("反击用到的坐标不能从该帧之前复现。")
                view = locate(frame["target_id"],pair["wolf_xyz"],pair["enemy_xyz"])
            scene = dict(now=frame["source_ns"],segment=frame["segment"],view=view,lock=plan.get("lock"),
                         height=plan["height"],warn=plan["warn"],sample_ns=plan["sample_ns"])
            if tracking:
                chain = pressure.observe(scene,frame["frame"],lambda: pixels,
                                          duplicate=frame.get("duplicate_image",False))
            signal = watch.observe(scene,frame["frame"],counter_pixels,duplicate=frame.get("duplicate_image",False))
        if signal != plan.get("counter"):
            raise ValueError("无法重现反击的视觉或几何证据，探索库未更新。")
        if not plan.get("rise"):
            watch.accept(plan,g,keys.get(frame["frame"],()))
        if (chain!=plan.get("pressure")
                or plan.get("context")=="pressure" and (not chain or chain["phase"]!="ready")
                or chain and chain["phase"] in ("possible","enemy_deflect","yield")
                and plan.get("action") in ("attack","thrust")):
            raise ValueError("进攻回执、橙色火花或追击时机未通过复核。")
        if not plan.get("rise"):
            pressure.accept(plan,g,keys.get(frame["frame"],()))
        then = perf_counter_ns()
        weights = tc.prepare(frame, recent, g)
        begin_cost = perf_counter_ns()-then
        if _audit_peril(clip,frame,plan,recent,images,tc.peril_rules,weights,prior,warning):
            if "strategy" in plan or "practice" in plan:
                raise ValueError("危招不能复用普通动作的评分或实践方案。")
            draw = None
        else:
            if plan.get("peril") or plan.get("context") in DELAYS:
                raise ValueError("未启用对应的危招识别或操作记录缺失。")
            draw = _check_draw(plan, weights, saved, draw, rules=tc.motion_rules, cue=cue, digest=digest,
                               active_approach=True,practice=tc.practice)
        prior = frame,plan
        if plan["result"]=="sent" or plan.get("choice")=="wait" or "advance_ms" in plan:
            _, sample = past_sample(frame,recent,None)
            if not sample or sample["sample_ns"] != plan.get("sample_ns"):
                raise ValueError("无法核对探索决策所用的坐标。")
            if "advance_ms" in plan:
                world = _world(frame, sample)
                view = locate(frame["target_id"], sample["wolf_xyz"], sample["enemy_xyz"])
                if (plan["distance"] != view.distance or plan["closing"] != world["closing"]
                        or plan["height"] != world["height"]):
                    raise ValueError("主动接近使用的相对距离、速度或高度与同期采样不一致。")
        # A release can be timestamped between two image decisions. Make it
        # visible only at the first subsequent decision whose clock has reached it.
        visible = [k for k in delayed if k["end_ns"]<=plan["decision_ns"]]
        delayed = [k for k in delayed if k["end_ns"]>plan["decision_ns"]]
        for k in keys.get(frame["frame"], ()):
            (visible if k["down"] else delayed).append(k)
        then = perf_counter_ns()
        tc.observe(frame, recent, g, plan, visible)
        if costs is not None:
            costs.append(begin_cost+perf_counter_ns()-then)
    result = tc.finish()
    if result != saved:
        raise ValueError("在线教师和战后复核不一致，保留日志，探索库未更新。")
    return result,tc.rows


def learn(run, memory, *, guard_rows=None):
    from .reflection_guard import check_recording, check_positions
    run = Path(run)
    meta, frames, actions, _ = checked(run)
    cfg = meta["guard_test"]
    check_recording(meta)
    if not cfg["live_input"] or Path(memory).resolve() != Path(meta["routing"]["score_store"]).resolve():
        raise ValueError("只允许已确认的实发场次写入本对手的评分库。")
    boss = encounters.check_recording(meta, frames, memory)
    journal = lines(run/"teacher/exploration.jsonl")
    states = lines(run/"teacher/positions.jsonl")
    check_positions(meta, states)
    costs = []
    summary, rows = reconstruct(frames, states, actions, journal, cfg, costs=costs, images=run,
                                guard_rows=guard_rows)
    effects = draw_changes(journal,cfg["exploration"])
    rewards = reward_changes(journal,cfg["exploration"],frames,rows)
    counters = counter_counts(journal)
    pressure_summary = pressure_counts(journal,states) if cfg["exploration"].get("pressure_version") else None
    followups, risk = follow_up(frames, states, actions, journal, rows, FOLLOW_MS)
    active = active_summary(states,actions,journal,normalized=True)
    continuity = uninterrupted(frames,states,actions,journal)
    progress = feedback(frames,journal,rows,summary,verified=True)
    if not progress["verified"] or summary.get("frozen"):
        raise ValueError("教师未能复现本场评分，停止入库。")
    source = "verified_live"
    update = _commit(memory, rows, source, version=summary["version"])
    # The raw ledger is append-only. Its pooled balance includes historic
    # unlabelled choices now reassigned to A IDs in the opening snapshot.
    # Report this run's effective closing balance before post-fight grouping.
    if cfg["exploration"].get("motion_version") == motion_policy.GROUP_VERSION:
        totals = deepcopy(summary["initial"])
        for row in rows:
            if not row["exclusion"] and not row.get("move_id") and not row.get("strategy",{}).get("cue"):
                pair = totals[row["context"]][row["action"]]
                pair[0] += 1
                pair[1] += row["reward"]
        update.update(before=probabilities(summary["initial"]), after=summary["next_weights"],
                      totals=totals, opening_groups=True)
    folder = run / "exploration-learning"
    folder.mkdir(exist_ok=True,parents=True)
    result = dict(source=source,run_id=frames[0]["run_id"],frames=len(frames),
                  decisions=effects,reward_changes=rewards,counters=counters,keymap=cfg["exploration"].get("keymap"),
                  tail_missing_ms=max(0,frames[-1]["source_ns"]-states[-1]["sample_ns"])/1.e6,
                   teacher=summary, memory=update, follow_up=risk, active=active,pressure=pressure_summary,
                   continuity=continuity, feedback=progress,
                   motion_live_cost=cfg["exploration"].get("motion_cost"),
                   motion_choice_cost=cfg["exploration"].get("motion_choice_cost"),
                  counter_live_cost=cfg["exploration"].get("counter_cost"),
                  peril_live_cost=cfg["exploration"].get("peril_cost"),
                  pressure_live_cost=cfg["exploration"].get("pressure_cost"),
                  teacher_replay_cost=distribution(costs),
                  teacher_live_cost=cfg["exploration"].get("teacher_cost"))
    if cfg["exploration"].get("rise_version"):
        from .knockdown import summary as rise_summary
        result["rise"] = rise_summary((q for q in journal if q["kind"] == "plan"),actions,include_cases=True)
    if cfg["exploration"].get("approach_version"):
        result["approach"] = approach_summary(journal,actions,rows,rounds=summary["rounds"])
    if boss != encounters.DEFAULT:
        from .transfer_report import phases
        published = summary["rounds"]
        result["transfer_phases"] = phases(frames,states,actions,journal,published,active)
    if "coaching" in summary:
        (folder/"coaching.json").write_text(json.dumps(summary["coaching"],indent=2,allow_nan=False),
                                           encoding="utf-8")
    (folder/"credits.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows),
                                       encoding="utf-8")
    (folder/"follow-up.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in followups),
                                         encoding="utf-8")
    (folder/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    return result


def describe(weights):
    text = (f"近身基础出刀 {weights['near']['attack']:.1%}，绕行 {weights['near']['circle']:.1%}，"
            f"等待 {weights['near']['wait']:.1%}。远距离接近 {weights['approach']['approach']:.1%}。")
    if "after_mikiri" in weights:
        m = weights["after_mikiri"]
        text += (f"疑似弹反后出刀 {weights['after_deflect']['attack']:.1%}。"
                 f"疑似识破后长按 {m['thrust']:.1%}，短按 {m['attack']:.1%}，等待 {m['wait']:.1%}。")
    if "pressure" in weights:
        text += f"近身持续低威胁 {CALM_MS} 毫秒后，出刀概率为 {calm_weights(weights['near'])['attack']:.1%}。"
        text += f"追击机会中再出刀 {weights['pressure']['attack']:.1%}。"
    return text

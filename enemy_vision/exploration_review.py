"""Teacher-only checks and short outcome windows, after recording has stopped."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from math import hypot

from .arena import locate, margins, TARGET
from .exploration import UNCERTAIN_RED, VERSION as CONTROLLER_VERSION
from .explore_input import buttons
from .exploration_policy import CALM_MS, KEYMAP
from .guard_control import FRAME_LIMIT, MS
from .guard_latency import distribution
from .lock_recovery import LockRecovery
from .recording import identity
from . import approach_policy, encounters, knockdown


def active_summary(states, actions, journal, *, normalized=False):
    """Count each change once on the authorized timeline, irrespective of overlapping trials."""
    guards = {a["frame"]:a for a in actions if a["kind"] != "safety"}
    spans = []
    previous = None
    for p in journal:
        if p["kind"] != "plan":
            continue
        g = guards[p["frame"]]
        if (not g.get("armed") or g["result"] == "blocked" or p["result"] == "blocked"
                or g.get("authorization") != p["authorization"]):
            previous = None
            continue
        now = p["source_ns"]
        if (previous and previous["authorization"] == p["authorization"]
                and 0 < now-previous["source_ns"] < FRAME_LIMIT):
            if spans and spans[-1][1] == previous["source_ns"]:
                spans[-1][1] = now
            else:
                spans.append([previous["source_ns"], now])
        previous = p
    starts = [start for start,_ in spans]
    def covered(start, end):
        k = bisect_right(starts,start)-1
        return k >= 0 and end <= spans[k][1]
    elapsed = sum(b-a for a,b in spans)/1.e9
    counts = dict(attacks=0,guards=0,wolf_loss=0,enemy_loss=0,wolf_at_one=0)
    fractions = dict(wolf=0., enemy=0.)
    before = None
    for s in states:
        if s["coordinate_status"] != "valid":
            continue
        if (before and identity(before)==identity(s)
                and 0 < s["sample_ns"]-before["sample_ns"] <= 25*MS
                and covered(before["sample_ns"],s["sample_ns"])):
            for side in ("wolf","enemy"):
                if s[side+"_max_hp"] != before[side+"_max_hp"]:
                    continue
                first,last = before[side+"_hp"],s[side+"_hp"]
                loss = max(0, first-last)
                counts[side+"_loss"] += loss
                if normalized and s[side+"_max_hp"] > 0:
                    fractions[side] += loss/s[side+"_max_hp"]
                if side == "wolf" and last <= 1 < first:
                    counts["wolf_at_one"] += 1
        before = s
    guard_times = []
    press_latency = []
    for a in guards.values():
        if a["request"]=="press" and a["result"]=="sent" and covered(a["source_ns"],a["send_end_ns"]):
            guard_times.append(a["send_end_ns"])
            press_latency.append(a["send_end_ns"]-a["source_ns"])
    counts["guards"] = len(guard_times)
    enough = guarded = 0
    for k in journal:
        if (k["kind"]!="key" or not k["down"] or k["action"] not in ("attack","thrust") or k["result"]!="sent"
                or not covered(guards[k["frame"]]["source_ns"],k["end_ns"])):
            continue
        counts["attacks"] += 1
        end = k["end_ns"]+300*MS
        if covered(k["end_ns"],end):
            enough += 1
            guarded += int(bisect_right(guard_times,end) > bisect_right(guard_times,k["end_ns"]))
    rates = {k:round(n*60/elapsed,3) if elapsed else None for k,n in counts.items()}
    if normalized:
        rates.update({side+"_max_hp_loss": round(60*v/elapsed, 5) if elapsed else None
                      for side,v in fractions.items()})
    return dict(seconds=round(elapsed,4), counts=counts, per_minute=rates,
                attacks_with_300ms=enough, guard_within_300ms=guarded,
                source_to_guard_receipt=distribution(press_latency))


def peril_response(trial,states,times,j):
    """For review only. Measure the wolf's movement before the first injury.

    A key receipt does not show whether the game actually started the move.
    Exclude knockback, recovery and any data past the audited short window.
    """
    if (trial["context"] not in ("peril_close","peril_far") or trial["exclusion"]
            or "observed_until_ns" not in trial or j<0):
        return None
    start,stop = trial["start_ns"],trial["observed_until_ns"]
    first = states[j]
    if (not 0<=start-times[j]<=25*MS or first["segment"]!=trial["segment"]
            or first["episode"]!=trial["episode"]):
        return None
    x0,y0,z0 = first["wolf_xyz"]
    rise = travel = 0.
    for k in range(j+1,len(times)):
        s = states[k]
        if (times[k]>stop or identity(s)!=identity(first) or times[k]-times[k-1]>25*MS
                or s["wolf_hp"]>first["wolf_hp"]):
            return None
        if s["wolf_hp"]<first["wolf_hp"] or times[k]==stop:
            return dict(injury_ms=round((times[k]-start)/MS,2) if s["wolf_hp"]<first["wolf_hp"] else None,
                        max_rise=round(rise,3),max_horizontal=round(travel,3))
        x,y,z = s["wolf_xyz"]
        rise = max(rise,y-y0)
        travel = max(travel,hypot(x-x0,z-z0))
    return None


def follow_up(frames, states, actions, journal, rows, horizon_ms=1500):
    """Descriptive only. Keep later interventions visible, never assign them to the first button."""
    confirmed = [s for s in states if s["coordinate_status"] == "valid"]
    ts = [s["sample_ns"] for s in confirmed]
    index = {f["frame"]: f for f in frames}
    events = sorted([a["send_start_ns"] for a in actions
                     if a["request"] == "press" and a["result"] == "sent"] +
                    [q["start_ns"] for q in journal if q["kind"] == "key" and q["down"]])
    blocked = [q["source_ns"] for q in journal if q["kind"] == "plan" and q["result"] == "blocked"]
    observations, groups = [], defaultdict(Counter)
    for trial in rows:
        i, start = trial["frame"], trial["start_ns"]
        track = identity(index[i])
        j = bisect_right(ts, start)-1
        end = start+horizon_ms*MS
        item = dict(frame=i, context=trial["context"], action=trial["action"],
                    short_exclusion=trial["exclusion"], status="incomplete")
        observations.append(item)
        stats = groups[item["context"]+"/"+item["action"]]
        stats["tried"] += 1
        if j < 0 or identity(confirmed[j]) != track or start-ts[j] > 25*MS:
            continue
        first = previous = confirmed[j]
        if min(first["wolf_hp"], first["enemy_hp"]) <= 1:
            continue
        response = peril_response(trial,confirmed,ts,j)
        if response is not None:
            item["response"] = response
        for k in range(j+1, len(ts)):
            s = confirmed[k]
            if (identity(s) != track or ts[k]-ts[k-1] > 25*MS
                    or any(s[p+"_max_hp"] != first[p+"_max_hp"] or s[p+"_hp"] > previous[p+"_hp"]
                           for p in ("wolf","enemy"))):
                break
            previous = s
            if ts[k] < end and min(s["wolf_hp"],s["enemy_hp"]) > 1:
                continue
            if bisect_right(blocked, ts[k]) != bisect_left(blocked, index[i]["source_ns"]):
                item["status"] = "control_interrupted"
                break
            item.update(status="observed", duration_ms=round((ts[k]-start)/MS,2),
                        later_input=bisect_right(events,ts[k]) > bisect_right(events,start),
                        wolf_hp_loss=first["wolf_hp"]-s["wolf_hp"],
                        enemy_hp_loss=first["enemy_hp"]-s["enemy_hp"],
                        wolf_at_one=s["wolf_hp"]<=1)
            stats["observed"] += 1
            stats["later_input"] += int(item["later_input"])
            stats["injured"] += int(item["wolf_hp_loss"]>0)
            stats["wolf_at_one"] += int(item["wolf_at_one"])
            stats["damaged_enemy"] += int(item["enemy_hp_loss"]>0)
            break
    return observations, dict(horizon_ms=horizon_ms, groups=dict(groups))


def audit(frames, actions, journal, cfg, *, states=None):
    """Require paired keys and an authorized decision for each down, including partial chords."""
    live = cfg["live_input"]
    current = cfg["exploration"].get("version") == CONTROLLER_VERSION
    if cfg["exploration"].get("keymap") != KEYMAP:
        raise ValueError("无法核对这场探索的按键映射。")

    def chord_for(plan):
        return buttons(plan["action"], plan["move"])
    auto_escape = cfg["exploration"].get("auto_escape", True)
    wall_plan = cfg["exploration"].get("wall_plan")
    rise_version = cfg["exploration"].get("rise_version")
    if rise_version is not None and rise_version != knockdown.VERSION:
        raise ValueError("受击起身版本或按键配置无法识别。")
    approach_version = cfg["exploration"].get("approach_version")
    shared = cfg.get("student_type") == "reflection_guard"
    if shared:
        from .reflection_guard import ARCHIVE_FIELDS, policy_score, verify_config
        verify_config(cfg, encounters.identify(frames), frames[0]["run_id"])
    if approach_version is not None and (approach_version != approach_policy.VERSION
            or (cfg["exploration"].get("frozen")) or cfg["exploration"].get("mode") != "peril"
            or cfg.get("guard_timing") or not frames):
        raise ValueError("主动接近版本或实验配置无法识别。")
    attempts = Counter()
    guide = None
    if wall_plan:
        from .arena_escape import WallGuide
        guide = WallGuide(wall_plan)
        if (any(f["target_id"] not in guide.targets or f.get("run_id") in wall_plan["sources"] for f in frames)
                or (cfg["exploration"].get("frozen"))):
            raise ValueError("脱困参考轨迹使用了本场、错误场地或冻结对照。")
    approach = None
    if approach_version:
        approach = approach_policy.Window(frames[0]["target_id"], guide.local if guide else None)
        needed = {q["sample_ns"] for q in journal if "slope_ready" in q}
        terrain_samples = {s["sample_ns"]:s for s in (states or ()) if s["sample_ns"] in needed} if needed else {}
    if type(auto_escape) is not bool:
        raise ValueError("主动离墙设置无效。")
    expected = "sent" if live else "simulated"
    guards = {a["frame"]: a for a in actions if a["kind"] != "safety"}
    plans, receipts, held = {}, defaultdict(list), []
    guard_edges = [(a["send_start_ns"], "guard", a["request"] == "press")
                   for a in actions if a["result"] in ("sent", "simulated")]
    last = -1
    for row in journal:
        i = row["frame"]
        if row["kind"] == "plan":
            if current and (row.get("state") == "finisher" or row.get("warning_source") == "finisher"
                            or row.get("warn",0) < 0 and row["warn"] != UNCERTAIN_RED):
                raise ValueError("当前探索版本不接受旧版暂停信号。")
            if not plans and row.get("keymap") != KEYMAP:
                raise ValueError("按键配置与首帧记录不一致。")
            if not plans and row.get("auto_escape", True) is not auto_escape:
                raise ValueError("主动离墙设置与首帧记录不一致。")
            if not plans and row.get("wall_plan")!=wall_plan:
                raise ValueError("脱困计划与首帧记录不一致。")
            if not plans and row.get("warning_model") != cfg["exploration"].get("warning_model"):
                raise ValueError("危字识别模型与首帧记录不一致。")
            if not plans and row.get("rise_version") != rise_version:
                raise ValueError("受击起身配置与首帧不一致。")
            if (not plans and row.get("approach_version") != approach_version
                    or plans and "approach_version" in row
                    or not approach and any(k in row for k in ("advance_ms","high_ready","high_approach",
                                                                "slope_ready","slope_approach"))):
                raise ValueError("主动接近配置与首帧或决策不一致。")
            if (row.get("wall") or {}).get("basis") in ("recovery","local"):
                from .arena_escape import recovery_evidence
                if not wall_plan or not wall_plan.get("recovery") or not recovery_evidence(row,wall_plan):
                    raise ValueError("离墙实验缺少持续停滞或锁定点高度异常的证据。")
            if wall_plan and row.get("action")=="escape":
                hint = row.get("wall") or {}
                local = hint.get("basis")=="local"
                if (hint.get("move")!=row.get("move") or row.get("state")!="escape"
                        or hint.get("basis") not in ("roof","trail","history","recovery","local")
                        or (local and (row.get("counter") or row.get("pressure") or not row.get("axis")
                                       or row["warn"]>=.45))
                        or hint.get("basis")=="history" and not wall_plan["sources"]
                        or hint.get("basis")=="roof" and not wall_plan["roof"]
                        or not row.get("lock") or not row.get("risk")
                        or not 0<=row.get("warn",-1)<.72 or row.get("sweep") or row.get("blade_busy") is not False
                        or not 0<=row["score"]<.10 or not 0<=row["threat"]<.45
                        or not .999<hypot(hint["dx"],hint["dz"])<1.001
                        or not local and (not hint["projected_gain"]>0 or not hint["camera_gain"]>=0)):
                    raise ValueError("脱困按键缺少对应的安全检查或落点记录。")
            if not auto_escape and (row.get("action") == "escape" or row.get("state") == "escape"):
                raise ValueError("已关闭主动离墙，却出现了离墙决策。")
            if row.get("action") == "relock" and (
                    row.get("lock") or not row.get("axis") or not row.get("relock")
                    or row.get("choice") or row.get("context") or row.get("move")):
                raise ValueError("重新锁定记录与画面或按键配置不一致。")
            if len(plans) >= len(frames) or i != frames[len(plans)]["frame"]:
                raise ValueError("探索记录缺帧或顺序不符。")
            frame, g = frames[len(plans)], guards[i]
            if (row["guard_seq"] != g["seq"] or row["source_ns"] != frame["source_ns"]
                    or row["segment"] != frame["segment"] or row["start_ns"] < g["decision_ns"]
                    or row["decision_ns"] < row["start_ns"]):
                raise ValueError("探索记录没有对应到原防御决策。")
            sample = row.get("sample_ns")
            if sample is not None and (sample != g["position_sample_ns"]
                                       or sample > min(frame["capture_start_ns"], frame["source_ns"])):
                raise ValueError("探索使用了未来坐标或另一个采样。")
            if row["result"] not in (expected, "idle", "proposal", "blocked"):
                raise ValueError("冒用实发、模拟或无法确认的探索记录。")
            if shared and g["kind"] == "decision" and (
                    not ARCHIVE_FIELDS.isdisjoint(g)
                    or g["result"] != "blocked" and ("score" not in row or row["score"] != policy_score(g))):
                raise ValueError("探索分数与该帧的共享防御分数不一致。")
            if approach:
                ground = None
                if "slope_ready" in row:
                    s = terrain_samples.get(sample)
                    if (not s or identity(s) != identity(frame) or s["coordinate_status"] != "valid"
                            or s["sample_start_ns"] < frame["track_start_ns"] or s["sample_end_ns"] != sample):
                        raise ValueError("高差检查没有同段、同时刻的已确认坐标。")
                    ground = locate(frame["target_id"],s["wolf_xyz"],s["enemy_xyz"])
                approach.verify(frame, g, row, ground)
            rise = row.get("rise")
            if rise or row.get("action") == "rise" or g.get("rise_hit_ns") is not None and g["result"] != "blocked":
                if (not rise_version or not rise or rise["hit_ns"] != g.get("rise_hit_ns")
                        or not frame["track_start_ns"] <= rise["hit_ns"] <= min(frame["source_ns"],frame["capture_start_ns"])
                        or not 0 < rise["loss"] <= rise["max_hp"]
                        or rise["loss"]*100 < knockdown.HIT_PERCENT*rise["max_hp"]
                        or row.get("action") not in (None,"rise") or row.get("move") or row.get("choice")
                        or row.get("context") or row.get("wall") or row.get("peril_start") or g.get("timing")
                        or any(k in row for k in ("strategy","roll","probabilities","peril","movement_check"))):
                    raise ValueError("受击起身与血量、探索选择或防御实验冲突。")
                hit = rise["hit_ns"]
                if rise["attempts"] != attempts[hit]:
                    raise ValueError("受击起身次数与已发出的空格不符。")
                if row.get("action") == "rise":
                    retry = attempts[hit] == 1
                    if (attempts[hit] >= 2 or row["result"] not in (expected,"blocked")
                            or rise["phase"] != ("retry" if retry else "ready")
                            or retry and rise["outcome"] not in ("still","pan_only")
                            or row["state"] != ("rise_retry" if retry else "rise")
                            or frame.get("duplicate_image") or not 0 <= row["warn"] < .72):
                        raise ValueError("受击起身缺少首按或补按依据。")
                    attempts[hit] += int(row["result"] == expected)
            plans[i] = row
            continue
        if row["kind"] != "key" or i not in plans or row["result"] != expected:
            raise ValueError("探索指令没有对应的决策，或实发和模拟混用。")
        plan, g = plans[i], guards[i]
        if (not plan["action"] or plan["action"] != row["action"] or type(row["down"]) is not bool
                or row["start_ns"] < max(last, plan["decision_ns"]) or row["end_ns"] < row["start_ns"]):
            raise ValueError("探索按键时间或动作不匹配。")
        last = row["end_ns"]
        key = row["key"]
        if row["down"]:
            chord = chord_for(plan)
            if (g["result"] != "wait" or g["held_after"] or g.get("student_suggest")
                    or (live and (not g["armed"] or plan["authorization"] != g["authorization"]))
                    or plan.get("sample_ns") is None or plan["result"] not in (expected, "blocked")
                    or (cfg["exploration"]["mode"] == "basic" and plan["action"] in ("jump", "step"))
                    or len(held) >= len(chord) or key != chord[len(held)]
                    or (held and held[0][0] != i)):
                raise ValueError("探索按键缺少授权或与防御冲突。")
            held.append((i, key))
        elif not held or held.pop() != (i, key):
            raise ValueError("探索按键没有依次松开。")
        guard_edges.append((row["start_ns"], key, row["down"]))
        receipts[i].append(row)
    if held or len(plans) != len(frames) or cfg["exploration"]["held_at_end"]:
        raise ValueError("探索记录不完整或结束后有按键未松开。")
    if Counter(p["result"] for p in plans.values()) != cfg["exploration"]["counts"]:
        raise ValueError("探索记录与汇总数量不符。")
    down = set()
    for _, key, pressed in sorted(guard_edges, key=lambda e: e[0]):
        if pressed:
            down.add(key)
        else:
            down.discard(key)
        if "guard" in down and len(down) > 1:
            raise ValueError("防御与探索按键发生重叠。")
    for i, p in plans.items():
        if p["result"] == expected:
            if tuple(q["key"] for q in receipts[i] if q["down"]) != chord_for(p):
                raise ValueError("探索按键组合不完整。")
    return list(plans.values()), receipts


def _after_relock(frames, plans, index, start):
    """Look for a stable dot after a live U receipt. A return is not proof of causation."""
    watch = LockRecovery()
    first = plans[index]
    previous = first["source_ns"]
    for k in range(index+1, len(plans)):
        q = plans[k]
        now = q["source_ns"]
        if (q["segment"] != first["segment"] or q["authorization"] != first["authorization"]
                or q["result"] == "blocked" or not 0 < now-previous < FRAME_LIMIT):
            break
        previous = now
        if now-start > 1000*MS:
            return dict(status="not_seen")
        if min(now, frames[k]["capture_start_ns"]) >= start:
            watch.observe(now, q.get("lock"), frames[k].get("duplicate_image", False))
            if watch.confirmed:
                return dict(status="stable", ms=round((now-start)/MS, 1), frame=q["frame"])
        if now-start == 1000*MS:
            return dict(status="not_seen")
    return dict(status="incomplete")


def _wall_outcomes(rows):
    """Count actual displacement, including early releases but not competing inputs."""
    stats = {}
    for delay in ("350","800"):
        trials = [r["wall_windows"][delay] for r in rows if r.get("wall_windows")]
        measured = [t["observation"] for t in trials if t["observation"]
                    and t["exclusion"] in (None,"cut_short")]
        stats[delay] = dict(attempts=len(trials),measured=len(measured),
                            short=sum(t["exclusion"]=="cut_short" for t in trials),
                            moved=sum(t["along_move"]>=.25 for t in measured),
                            moved_with_view=sum(t["along_move"]>=.25 and t["stable_view"] for t in measured),
                            injured=sum(t["wolf_hp_loss"]>0 for t in measured),
                            excluded=dict(Counter(t["exclusion"] for t in trials
                                                  if t["exclusion"] not in (None,"cut_short"))))
    return stats


def review(frames, states, actions, journal, cfg, *, measure_wall=False):
    plans, receipts = audit(frames, actions, journal, cfg, states=states)
    refill_hold = knockdown.refill_mask(frames,states) if cfg["exploration"].get("rise_version") else set()
    field = cfg["exploration"].get("wall_plan")
    times = [p["source_ns"] for p in plans]
    confirmed = [p for p in states if p.get("coordinate_status") == "valid"]
    samples = [s["sample_ns"] for s in confirmed]
    presses = [a["send_start_ns"] for a in actions
               if a["request"] == "press" and a["result"] == "sent"]

    def observe(j,row,start,horizon,wait):
        p = plans[j]
        end = start+horizon*MS
        left, right = bisect_right(samples, start)-1, bisect_left(samples, end)
        k = bisect_left(times, end)
        if (left < 0 or right >= len(samples) or k >= len(times) or start-samples[left] > 25*MS
                or samples[right]-end > 25*MS or times[k]-end > FRAME_LIMIT):
            row["exclusion"] = "incomplete"
            return
        segment = confirmed[left:right+1]
        future = plans[j+1:k+1]
        if (any(identity(q) != identity(frames[j]) for q in segment)
                or any(q["segment"] != p["segment"] or q["result"] == "blocked"
                       or q["authorization"] != p["authorization"] for q in future)
                or any(y["sample_ns"]-x["sample_ns"] > 25*MS for x, y in zip(segment, segment[1:]))
                or any(b-a >= FRAME_LIMIT for a,b in zip(times[j:k], times[j+1:k+1]))):
            row["exclusion"] = "interruption"
            return
        a, b = segment[0], segment[-1]
        if any(s["wolf_hp"] > a["wolf_hp"] or s["enemy_hp"] > a["enemy_hp"] for s in segment):
            row["exclusion"] = "refill"
            return
        x, _, z = b["wolf_xyz"]
        x0, _, z0 = a["wolf_xyz"]
        row["observation"] = dict(window_ms=horizon, wolf_hp_loss=a["wolf_hp"]-b["wolf_hp"],
                                  enemy_hp_loss=a["enemy_hp"]-b["enemy_hp"],
                                  clearance_change=(round(min(margins(x,z))-min(margins(x0,z0)),4)
                                                    if a.get("target_id",TARGET)==TARGET else None),
                                  lock_frames=sum(bool(q.get("lock")) for q in future),
                                  axis_frames=sum(bool(q.get("axis")) for q in future),
                                  frames=len(future))
        if row.get("wall"):
            if any(q.get("rise") for q in future):
                row["exclusion"] = "knockdown"
                return
            hint = row["wall"]
            # Project actual motion on the commanded direction. A displacement
            # alone is not a confirmed dash or proof of collision avoidance.
            obs = row["observation"]
            obs["along_move"] = round((x-x0)*hint["dx"]+(z-z0)*hint["dz"],4)
            if measure_wall or (field and field.get("local")):
                obs["horizontal_move"] = round(hypot(x-x0,z-z0),4)
            # Do not credit a delayed pre-input capture, duplicates, or pictures
            # after the horizon as evidence for recovery of the camera.
            seen = [q for q,f in zip(future,frames[j+1:k+1],strict=True)
                    if not f.get("duplicate_image") and q["source_ns"]<=end
                    and min(q["source_ns"],f["capture_start_ns"])>=start]
            if len(seen)<5:
                row["exclusion"] = "insufficient_view"
            obs.update(view_samples=len(seen),stable_view=len(seen)>=5
                       and sum(bool(q.get("lock")) for q in seen)>=.8*len(seen)
                       and sum(bool(q.get("axis")) for q in seen)>=.5*len(seen))
        if (bisect_right(presses, end) != bisect_left(presses, start)
                or any(q["result"] == "sent" and q["source_ns"] <= end for q in future)):
            row["exclusion"] = "another_input"
        elif not wait and row["release"] != "duration":
            row["exclusion"] = "cut_short"

    rows = []
    for j, p in enumerate(plans):
        wait = p["choice"] == "wait" and p["result"] == "idle"
        if not (p["action"] or wait):
            continue
        keys = receipts[p["frame"]]
        row = dict(frame=p["frame"], segment=p["segment"], source_ns=p["source_ns"],
                   action="wait" if wait else p["action"], move=p["move"], result=p["result"],
                   distance=p.get("distance"), clearance=p.get("clearance"), back=p.get("back"),
                   observation=None, exclusion=None)
        rows.append(row)
        if p.get("wall") and p["action"]=="escape":
            row["wall"] = p["wall"]
        if p.get("context") == "near" and p.get("calm_ms", 0) >= CALM_MS:
            row["calm_ms"] = p["calm_ms"]
        if not cfg["live_input"] or (not wait and p["result"] != "sent"):
            row["exclusion"] = "no_live_trial"
            continue
        start = p["decision_ns"] if wait else max(k["end_ns"] for k in keys if k["down"])
        if not wait:
            row.update(hold_ms=round((keys[-1]["end_ns"]-start)/MS, 2),
                       release=keys[-1]["reason"], send_end_ns=start)
        if p["action"] == "relock":
            row["relock"] = dict(p["relock"], **_after_relock(frames, plans, j, start))
            row["exclusion"] = "lock_check"
            continue
        if p["action"] == "rise":
            row.update(rise=p["rise"], exclusion="knockdown")
            continue
        if p["frame"] in refill_hold:
            row["exclusion"] = "heavy_refill"
            continue
        horizon = 450 if row["action"] in ("attack", "wait", "jump", "step", "thrust") else 300
        if cfg["exploration"].get("opening"):
            from .exploration_learning import WINDOW_MS
            horizon = WINDOW_MS.get(p.get("context"), horizon)
        observe(j,row,start,horizon,wait)
        if field and (measure_wall or field.get("recovery")) and row.get("wall"):
            # These later observations are diagnostic only. Keep the original
            # trial window and exclusions intact, including short presses.
            windows = row["wall_windows"] = {}
            for delay in (350,800):
                trial = dict(wall=row["wall"],release=row["release"],observation=None,exclusion=None)
                observe(j,trial,start,delay,False)
                windows[str(delay)] = dict(observation=trial["observation"],exclusion=trial["exclusion"])
    counts = Counter(q["action"] for q in rows if q["result"] in ("sent", "simulated"))
    valid = [q for q in rows if q["exclusion"] is None]
    moves = [q for q in valid if q["action"] == "escape"]
    relocks = Counter(q["relock"]["status"] for q in rows if "relock" in q)
    calm = [q for q in rows if "calm_ms" in q]
    # Same wall-risk signal with or without steering. Count observed cues,
    # not inferred lock loss, camera collisions, damage or successful attacks.
    # Historical pauses had no exploration decisions. Keep their original denominator.
    close = [p for p in plans if p.get("risk") and p.get("distance") is not None
             and p["distance"] <= 2.5 and p["result"] != "blocked" and p["state"] != "finisher"]
    wall = dict(frames=len(close), missing_lock=sum(not p.get("lock") for p in close),
                missing_blade=sum(not p.get("axis") for p in close),
                attacks=sum(p["action"] in ("attack","thrust") and p["result"] in ("sent","simulated")
                            for p in close))
    extra = {}
    if cfg["exploration"].get("rise_version"):
        extra["rise"] = knockdown.summary(plans,actions)
    if field:
        extra["wall_guide"] = dict(version=field["version"],sources=field["sources"],
            risk_frames=dict(Counter(q["wall"]["basis"] for q in plans if q.get("wall"))),
            by_source=dict(Counter(q["wall"]["basis"] for q in rows if q.get("wall") and
                                    q["result"] in ("sent","simulated"))),
            observed=len(moves),
            moved=sum(q["observation"].get("along_move",0.)>=.25 for q in moves),
            stable_view=sum(q["observation"]["stable_view"] for q in moves),
            moved_with_view=sum(q["observation"]["stable_view"] and q["observation"]["along_move"]>=.25
                                for q in moves),
            injured=sum(q["observation"]["wolf_hp_loss"]>0 for q in moves),
            excluded=dict(Counter(q["exclusion"] for q in rows if q.get("wall") and q["exclusion"])))
        if field.get("recovery"):
            guide = extra["wall_guide"]
            guide["recovery"] = field["recovery"]
            if cfg["live_input"] and not cfg.get("replay"):
                guide["windows"] = _wall_outcomes(rows)
                guide["recovery_windows"] = _wall_outcomes(
                    [q for q in rows if q.get("wall",{}).get("basis")=="recovery"])
            if field.get("local"):
                from .arena_local import outcome
                area = field["local"]
                guide["local"] = dict(version=area["version"],sources=area["sources"],
                    paths=len(area["paths"]),stalls=len(area["stalls"]),routes=len(area["routes"]),
                    failed_moves=sum(bool(p.get("movement_check",{}).get("stalled")) for p in plans),
                    warnings=dict(Counter(p["warning_source"] for p in plans if p.get("warning_source"))))
                if cfg["live_input"] and not cfg.get("replay"):
                    guide["local_windows"] = _wall_outcomes(
                        [q for q in rows if q.get("wall",{}).get("basis")=="local"])
                    guide["route_feedback"] = dict(Counter(outcome(q) or "unconfirmed" for q in rows
                                                     if q.get("wall") and q["result"]=="sent"))
        if cfg["live_input"] and not cfg.get("replay") and not cfg["exploration"].get("frozen"):
            from .arena_memory import fit
            from .arena_local import Trace
            trace = Trace(plans) if field.get("local") or field.get("collect_local") else None
            extra["footprint"] = fit(field["boss"],frames[0]["run_id"],frames,states,
                                     (g for g in actions if g["kind"]!="safety"),trace=trace)
            if trace and extra["footprint"]:
                extra["footprint"]["local"] = trace.finish(extra["footprint"],rows,states)
    return rows, dict(mode=cfg["exploration"]["mode"], live=cfg["live_input"], **extra,
                      wall_estimate_frames=sum(p.get("clearance") is not None for p in plans),
                      calm=dict(decisions=len(calm), attacks=sum(
                          q["action"] == "attack" and q["result"] in ("sent","simulated") for q in calm)),
                      relock=dict(sent=sum(relocks.values()), stable=relocks["stable"],
                                  not_seen=relocks["not_seen"], incomplete=relocks["incomplete"]),
                      auto_escape=cfg["exploration"].get("auto_escape", True), near_wall=wall,
                      seed=cfg["exploration"]["seed"], actions=dict(counts), trials=len(valid),
                      excluded=dict(Counter(q["exclusion"] for q in rows if q["exclusion"])),
                      escapes=len(moves), increased=sum((q["observation"]["clearance_change"] or 0.) > .1
                                                       for q in moves),
                      compute_ms=distribution([q["decision_ns"]-q["start_ns"] for q in plans
                                               if q["state"] != "disabled"]))

"""After combat only. Separate visible weapon evidence, control, and teacher recall."""
from collections import Counter
import json

from . import encounters as fights

RANGES = (("near","距离 ≤ 2.05"),("middle","2.05 < 距离 ≤ 3.35"),("far","距离 > 3.35"))


def _read(path):
    return json.loads(path.read_text("utf-8-sig"))


def _rate(number, total):
    return round(number/total,5) if total else None


def phases(frames, states, actions, journal, rounds, active):
    """Measure play before and after the first published in-session grades.

    This runs only on already audited receipts, after input has stopped. A
    refill may be the boundary. Never assign an interval straddling it to
    either side, or announce an update on the basis of a refill alone.
    """
    from .exploration_review import active_summary
    limits = {}
    for side in ("wolf","enemy"):
        values = {s[side+"_max_hp"] for s in states if s["coordinate_status"]=="valid"}
        limits[side] = next(iter(values)) if len(values)==1 else None

    def per_bar(summary):
        return {s:_rate(summary["per_minute"][s+"_loss"],hp)
                if hp and hp>0 and summary["seconds"]>0 else None for s,hp in limits.items()}

    first = next((r["episode"] for r in rounds if r["prior_trials"]>0),None)
    result = dict(first_update=first,max_hp=limits,bars_per_minute=per_bar(active),intervals={})
    if first is None:
        return result
    after = {f["frame"] for f in frames if f["episode"]>=first}
    for name,later in (("before",False),("after",True)):
        data = active_summary(
            (s for s in states if (s["episode"]>=first)==later),
            (g for g in actions if g["kind"]!="safety" and (g["frame"] in after)==later),
            [p for p in journal if (p["frame"] in after)==later])
        result["intervals"][name] = dict(seconds=data["seconds"],counts=data["counts"],
                                         bars_per_minute=per_bar(data))
    return result


def tracking(path):
    counts = Counter()
    bands = {key:Counter() for key,_ in RANGES}
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            p = json.loads(line)
            if p["kind"]!="plan":
                continue
            counts["frames"] += 1
            if p["result"]=="blocked" or "axis" not in p:
                continue
            counts["observed"] += 1
            counts["lock"] += bool(p["lock"])
            counts["axis"] += bool(p["axis"])
            counts["pair"] += p.get("distance") is not None
            counts["motion"] += p.get("threat") is not None
            if p["lock"] and p.get("distance") is not None:
                counts["locked_pairs"] += 1
                counts["locked_axis"] += bool(p["axis"])
                distance = p["distance"]
                bucket = bands["near" if distance<=2.05 else "middle" if distance<=3.35 else "far"]
                bucket["frames"] += 1
                bucket["seen"] += bool(p["axis"])
    by_range = {key:dict(frames=b["frames"],seen=b["seen"],rate=_rate(b["seen"],b["frames"]))
                for key,b in bands.items()}
    return dict(counts=dict(counts),by_range=by_range,
                axis_locked=_rate(counts["locked_axis"],counts["locked_pairs"]),
                observed=_rate(counts["observed"],counts["frames"]),
                **{k:_rate(counts[k],counts["observed"]) for k in ("axis","lock","pair","motion")})


def summarize(run, outcome, learning=None):
    """Only a verified live receipt stream can provide behavioral outcomes."""
    meta = _read(run/"session.json")
    cfg = meta["guard_test"]
    from .reflection_guard import check_recording
    check_recording(meta)
    if cfg["policy"]!="weapon_live" or cfg["held_at_end"] or cfg["failures"]:
        raise ValueError("防御权重或按键收尾与迁移试验不一致。")
    target_ids = set()
    count = 0
    with (run/"teacher/frames.jsonl").open(encoding="utf-8-sig") as source:
        for line in source:
            f = json.loads(line)
            if f["run_id"]!=meta["run_id"]:
                raise ValueError("迁移报告的画面场次不一致。")
            target_ids.add(f["target_id"])
            count += 1
    boss = meta.get("boss",fights.DEFAULT)
    if count!=meta["frames"] or not target_ids or not target_ids.issubset(fights.TARGETS[boss]):
        raise ValueError("统计需要单一敌人和完整帧日志。")
    vision = tracking(run/"teacher/exploration.jsonl")
    if vision["counts"].get("frames")!=count:
        raise ValueError("探索记录与帧数不一致。")
    result = dict(run=run.name,run_id=meta["run_id"],boss=boss,frames=count,
                  fps=meta["nominal_fps"],observed_fps=meta["observed_fps"],
                  game_speed=meta.get("game_speed"),model=cfg["model_sha256"],vision=vision,
                  live=cfg["live_input"],active=None,recall=None,choices=None)
    result["reflection"] = cfg["reflection"]
    if outcome:
        if outcome["run_id"]!=meta["run_id"] or outcome["frames"]!=count:
            raise ValueError("动作分组复盘来自其他场次。")
        groups = outcome.get("action_groups")
        if groups:
            result["recall"] = {k:groups.get(k) for k in ("before","after","recognized","usable","new_ids")}
    if learning is not None:
        if (not cfg["live_input"] or learning["source"]!="verified_live" or not learning["feedback"]["verified"]
                or learning["feedback"].get("frozen")
                or learning["run_id"]!=meta["run_id"] or learning["frames"]!=count):
            raise ValueError("不接受模拟或混用的实战结果。")
        result["active"] = learning["active"]
        result["longest"] = learning["continuity"]["longest"]
        result["phases"] = learning.get("transfer_phases")
        result["longest_play"] = max((s for s in learning["continuity"]["spans"]
                                      if s["attacks"] and s["guards"]),
                                     key=lambda s:s["seconds"],default=None)
        feedback = learning["feedback"]
        result["choices"] = dict(confirmed=feedback["confirmed"], comparable=feedback["comparable"],
                                 counts=feedback["counts"],effects=feedback.get("group_effects"))
    return result


def _fmt(x, unit=""):
    if x is None:
        return "暂无"
    if unit=="%":
        return f"{x:.1%}"
    return f"{x:.2f}{unit}"


def describe(data):
    active = data.get("active") or {}
    rate = active.get("per_minute",{})
    delay = active.get("source_to_guard_receipt",{})
    vis = data["vision"]
    longest = data.get("longest_play") or data.get("longest") or {}
    bars = (data.get("phases") or {}).get("bars_per_minute",{})
    def detection(key):
        band = vis.get("by_range",{}).get(key)
        if not band or not band["frames"]:
            return "暂无"
        return f"{_fmt(band['rate'],'%')}（{band['seen']:,} / {band['frames']:,}）"
    return [
        ("可观察画面占全部记录的比例",_fmt(vis["observed"],"%")),
        ("看到锁定点的比例",_fmt(vis["lock"],"%")),
        ("有可用距离的比例",_fmt(vis["pair"],"%")),
        ("锁定且距离有效时检出武器轴的比例",_fmt(vis["axis_locked"],"%")),
        *((label+" 时检出武器轴的比例",detection(key)) for key,label in RANGES),
        ("有效自动交战时长",_fmt(active.get("seconds")," 秒")),
        ("同时有攻防的最长连续交战",_fmt(longest.get("seconds")," 秒")),
        ("最长一段的确认回血次数",str(longest.get("refills","暂无"))),
        ("每分钟攻击按下次数",_fmt(rate.get("attacks"))),
        ("每分钟防御按下次数",_fmt(rate.get("guards"))),
        ("狼每分钟降到 1 点血的次数",_fmt(rate.get("wolf_at_one"))),
        ("狼每分钟损失的血条数",_fmt(bars.get("wolf"))),
        ("敌人每分钟损失的血条数",_fmt(bars.get("enemy"))),
        ("画面到防御按下回执的中位数",_fmt(delay.get("median_ms")," 毫秒")),
        ("画面到防御按下回执的第 95 百分位",_fmt(delay.get("p95_ms")," 毫秒")),
    ]


def render(data):
    title = fights.NAMES[data["boss"]]
    mode = "实战" if data["live"] else "模拟"
    lines = [f"# {title} · {mode}迁移核对","",f"录像 `{data['run']}` 共 {data['frames']:,} 张画面。"
             f"目标帧率 {data['fps']}，实际平均每秒记录 {data['observed_fps']:.1f} 张。"
             f"游戏倍率{str(data['game_speed'])+' 倍' if data['game_speed'] else '未记录'}。",""]
    if data.get("reflection"):
        spec = data["reflection"]
        if spec["mode"]=="specialist":
            lines.extend([f"专属模型负责防御，门槛 {spec['cutoff']}。接近和出招沿用共享分数。", ""])
        elif spec["combat"]:
            lines.extend([f"防御、接近和出招共用一个分数。防御门槛 {spec['cutoff']}。", ""])
        else:
            lines.extend(["特殊任务仅观察。模拟记录不计入实战表现，未向游戏发出按键。", ""])
    lines.extend(["| 观察项 | 本场 |","| --- | ---: |"])
    lines.extend(f"| {name} | {value} |" for name,value in describe(data))
    n = data["vision"]["counts"]
    lines.extend(["",f"剔除被拦截或未运行武器观测的画面后，剩 {n.get('observed',0):,} 帧。"
                 f"其中 {n.get('locked_pairs',0):,} 帧同时有锁定点和有效距离，"
                 f"有 {n.get('locked_axis',0):,} 帧检出武器轴。分段按当时双方水平距离的游戏单位统计，"
                 "只纳入锁定且距离有效的画面。2.05 和 3.35 沿用接近和反击逻辑中的距离分界，"
                 "不能据此推定武器的攻击范围。紫色区域也可能误检，比例只能反映跟踪可用性。"
                 "防御回执只说明系统收到了按键，完美弹反需要另行核对。"])
    if data["recall"]:
        r = data["recall"]
        lines.extend(["",f"开场动作组 {r['before']} 个，结束时 {r['after']} 个。"
                      f"本场可用于分组的片段共 {r['usable']} 段，教师认回已有动作 {r['recognized']} 段。"
                      "同一组可能混入不同招式，分组数量不能当作真实招数。"])
    if data["choices"]:
        c = data["choices"]
        lines.extend(["",f"同招同情境下尝试过不同应对的组合有 {c['comparable']} 个。"
                      f"能从招式得分追到改选和实际结果的记录有 {c['confirmed']} 条。"
                      "改选是否改善战果，需要在后续独立实战中复核。"])
        phases = data.get("phases")
        if phases:
            lines.extend(["","## 本场经验何时开始参与选择","",
                          "血条数用有效自动交战中的累计损血除以该角色满血值计算。"
                          "只计算同段中相隔不超过 25 毫秒的可靠读数，回血不会抵消损失。"
                          "满血值不稳定或没有可核对时长时，保留空缺。"])
            if phases["first_update"] is None:
                lines.extend(["","没有后续轮次用到本场新得分，整场只统计一次。"])
            else:
                lines.extend(["",f"第 {phases['first_update']} 轮开始有本场较早轮次的有效评分。"
                              "两段都可以使用往场经验。跨越分界的短间隔只计入全场。","",
                              "| 本场评分 | 有效秒数 | 攻击按下 | 防御按下 | 狼降到 1 点血 | 狼每分钟损失血条 | 敌人每分钟损失血条 |",
                              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
                for code,name in (("before","生效前"),("after","生效后")):
                    part = phases["intervals"][code]
                    count,bars = part["counts"],part["bars_per_minute"]
                    lines.append(f"| {name} | {_fmt(part['seconds'])} | {count['attacks']} | {count['guards']} | "
                                 f"{count['wolf_at_one']} | {_fmt(bars['wolf'])} | {_fmt(bars['enemy'])} |")
                lines.extend(["","短片段中一次受击就可能大幅改变每分钟损血。两段遇到的招式和距离不同，"
                              "要判断学习收益，还需用独立场次检验。"])
    elif not data["active"]:
        lines.extend(["","本场没有经核对的实发评分，未计入攻击、防御收益或按键延迟。"])
    return "\n".join(lines)+"\n"


def save(run,outcome,*,verified):
    learning = _read(run/"exploration-learning/summary.json") if verified else None
    data = summarize(run,outcome,learning)
    if data["boss"]==fights.DEFAULT:
        raise ValueError("迁移报告只接收其他再战的实战或模拟。")
    folder = run/"combat"
    path = folder/"transfer.md"
    (folder/"transfer.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    path.write_text(render(data),encoding="utf8")
    return path

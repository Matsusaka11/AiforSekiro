"""Render a local, read-only report from an audited set of real actions."""
from bisect import bisect_right
from collections import Counter
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote

from .guard_latency import lines
from .exploration_learning import VERSION
from .peril_memory import publish
from . import motion_policy


GROUPS = {"near":"近身", "approach":"远处", "peril_close":"近处危招", "peril_far":"远处危招",
          "after_deflect":"弹反后", "after_mikiri":"识破后", "pressure":"追击时"}
ACTIONS = {"attack":"出刀", "thrust":"长按试探突刺", "circle":"绕行", "wait":"等待", "approach":"接近",
           "jump":"前跳", "step":"垫步"}
EXCLUDED = {"cut_short":"提前松键", "interrupted":"采集或授权中断", "another_input":"其他操作介入",
            "unstable_approach":"前进或等待的前 150 毫秒内失去有效条件",
            "episode_end":"轮次切换", "state_gap":"状态不连续", "incomplete":"记录结束",
            "already_terminal":"开始时生命过低", "refill":"生命恢复",
            "unreliable_move":"危招画面不足或多个编号相近",
            "recent_injury":"刚受击，恢复状态未知", "immediate_injury":"受击距操作太近",
            "knockdown":"发出操作前已重伤，可能无法行动",
            "heavy_refill":"重伤后原地回血，起身状态未知",
            "overlapping_strikes":"敌人的变化可能来自上一刀"}


def signed(value):
    return f'<b class="{"loss" if value < 0 else "gain" if value > 0 else ""}">{value:+.3f}</b>'


def explain_score(q):
    labels = dict(damage="敌人掉血",posture="敌人架势压力",injury="狼受伤",
                  reach="距离变化",wall="近墙",view="丢失锁定")
    parts = [labels[k]+signed(v) for k,v in q["terms"].items() if v]
    result = "、".join(parts) if parts else "各项均为零"
    if q["terminal"]:
        result += "。狼降到 1 点生命，短期得分固定为 −1"
    elif abs(sum(q["terms"].values()))>1.00001:
        result += "。合计超出范围，短期得分限制在 −1 到 +1"
    return " 计分明细为"+result+"。"


PERIL_MODES = {"distance":"依距离探索", "try_other":"必试另一种",
               "both_hurt":"两种都受击，需核对时机", "learned":"按各自收益选择"}


def peril_text(teacher,attempts):
    observed = [q for q in attempts.values() if q.get("peril")]
    if not observed:
        return ""
    book = teacher["perils"]
    rules = publish(book)
    html = ['<h2>同一类危招，下次会怎么选</h2>',
            '<p>编号按按键前的轨迹分组，不能直接当作招式名称。表内累计值含以前场次。'
            '下方每轮的近危、远危概率只在没有可靠匹配时使用。'
            '受击指短期内狼掉血且当次短期得分为负。点帧号查看这次操作。</p>']
    if not rules:
        return "".join(html)+'<p>本场没有可独立计分的危招样本。</p>'
    html.append('<div class="scroll"><table><thead><tr><th>编号</th><th>本场有效帧</th>'
                '<th>垫步受击 / 次数 · 均分</th><th>前跳受击 / 次数 · 均分</th>'
                '<th>下轮垫步</th><th>下轮前跳</th><th>依据</th></tr></thead><tbody>')
    for move,rule in rules.items():
        links = " ".join(f'<a href="#f{q["frame"]}">{q["frame"]}</a>'
                         for q in observed if q.get("move_id")==move and not q["exclusion"])
        if not links and not any(q["peril"]["match"]==move for q in observed):
            continue
        html.append(f'<tr><td>{escape(move)}</td><td>{links or "无"}</td>')
        for action in ("step","jump"):
            s = book[move]["scores"][action]
            mean = signed(s["sum"]/s["count"]) if s["count"] else "未尝试"
            html.append(f'<td>{s["hurt"]} / {s["count"]} · {mean}</td>')
        p = rule["probabilities"]
        html.append(f'<td>{p["step"]:.1%}</td><td>{p["jump"]:.1%}</td>'
                    f'<td>{PERIL_MODES[rule["mode"]]}</td></tr>')
    return "".join(html)+'</tbody></table></div>'


def ordinary_text(data,attempts):
    teacher = data["teacher"]
    if "initial_motions" not in teacher or not teacher["rounds"]:
        return ""
    groups = {}
    for q in attempts.values():
        cue = q.get("strategy",{}).get("cue")
        if cue:
            groups.setdefault((q["context"],cue["label"],"calm_ms" in q),[]).append(q)
    if not groups:
        return ""
    before = motion_policy.publish(teacher["rounds"][0]["probabilities"],teacher["initial"],
                                   teacher["initial_motions"])
    after = motion_policy.publish(
        teacher["next_weights"], data["memory"]["totals"], teacher["motions"])
    parts = ['<h2>普通编号与应对概率</h2><p>每一行对应一种出手机会。概率包含主动尝试其他打法的影响。'
             '这里列出整组概率。阶段经验与临时实践方案对单次选择的调整见下方记录。</p>'
             '<div class="scroll"><table><thead><tr><th>动作与机会</th><th>选择</th>'
             '<th>历史次数 / 总分</th><th>本场计分 / 尝试</th><th>本场总分</th><th>开场概率</th><th>结束时概率</th>'
             '</tr></thead><tbody>']
    for (group,label,calm),items in sorted(groups.items()):
        a,b = before[group,calm],after[group,calm]
        initial,final = a.get(label,a[None])[0],b.get(label,b[None])[0]
        title = escape(label)+" · "+("近身低威胁" if calm else GROUPS[group])
        history = teacher["initial_motions"].get(group, {}).get(label, {})
        for name in initial:
            count, total = history.get(name, (0, 0.))
            prior = f'{count} / {signed(total)}' if count else "无样本"
            shots = [q for q in items if q["action"] == name]
            scores = [q["reward"] for q in shots if not q["exclusion"]]
            result = signed(sum(scores)) if scores else "无样本"
            parts.append(f'<tr><td><a href="#f{items[0]["frame"]}">{title}</a></td><td>{ACTIONS[name]}</td>'
                         f'<td>{prior}</td><td>{len(scores)} / {len(shots)}</td><td>{result}</td>'
                         f'<td>{initial[name]:.2%}</td><td>{final[name]:.2%}</td></tr>')
    parts.append("</tbody></table></div>")
    return "".join(parts)


def coaching_text(teacher):
    report = teacher.get("coaching")
    if not report:
        return ""
    counts = report["counts"]
    pieces = ['<h2>战中教师提出了哪些尝试</h2>',
              f'<p>提出 {counts.get("issue",0)} 个方案，遇到 {counts.get("draw",0)} 次同类机会。'
              f'按同一随机数核对，实际改选 {counts.get("changed",0)} 次，'
              f'执行建议动作 {counts.get("tried",0)} 次。执行建议也可能是原本就会作出的选择。</p>',
              '<p>只使用当时已完成的观察。比较依据是同一场景、动作组和阶段中近期的得分。'
              '一次尝试结束后仍按原规则观察，不把随后发生的变化直接归因于这次选择。'
              '完整记录见 <a href="coaching.json">战中教师日志</a>。</p>']
    if not counts.get("issue"):
        return "".join(pieces)
    reasons = dict(discontinuity="画面、轮次或授权中断",expired="已到时限",trial="已试过建议动作",
                   budget="已用完两次机会",recovered="先前动作已取得正分",session_end="本场结束")
    by_number = {}
    for event in report["events"]:
        by_number.setdefault(event["number"],[]).append(event)
    pieces.append('<div class="scroll"><table><thead><tr><th>提出时刻与场景</th><th>已经观察到的结果</th>'
                  '<th>下次尝试</th><th>实际决定</th><th>停止原因与复核</th></tr></thead><tbody>')
    for events in by_number.values():
        first = events[0]
        title = f'第 {first["frame"]} 帧 · {GROUPS[first["context"]]}'
        if first["group"]:
            title += ' · '+escape(first["group"])
        if first["phase"]:
            title += f' · 阶段 {first["phase"]:03d}'
        why = "近期有负分" if first["reason"]=="loss" else "连续未取得正分"
        detail = "，".join(f'第 {e["frame"]} 帧{ACTIONS[e["action"]]} {signed(e["reward"])}'
                           for e in first["evidence"])
        plan = f'减少{ACTIONS[first["reduce"]]}，尝试{ACTIONS[first["try_action"]]}'
        draws, results = [], []
        for e in events[1:]:
            if e["event"]=="draw":
                execution = "" if e["executed"] else "（未执行）"
                draws.append(f'第 {e["frame"]} 帧 {ACTIONS[e["original"]]} → {ACTIONS[e["choice"]]}{execution}')
            elif e["event"]=="feedback":
                results.append(f'第 {e["choice_frame"]} 帧的选择得分 {signed(e["reward"])}')
            elif e["event"]=="stop":
                results.append(reasons[e["reason"]])
        pieces.append(f'<tr><td>{title}</td><td>{why}。{detail}</td><td>{plan}</td>'
                      f'<td>{"<br>".join(draws) or "无同类机会"}</td><td>{"<br>".join(results)}</td></tr>')
    return "".join(pieces)+'</tbody></table></div>'


def decision_text(data,attempts):
    effects = data.get("decisions")
    if not effects:
        return peril_text(data["teacher"],attempts)
    html = ['<h2>哪些选择因学习而改变</h2>',
            '<p>每次都保留当时的画面、坐标和随机数。箭头左边是对照选择，右边是实际选择。'
            '两组对照回答的问题不同，次数不能相加。这里只比较单次选择，无法推算另一条战斗路线。</p>']
    for check,desc in ((data.get("reward_changes"),"保留开场经验和每轮有效次数，把本场新得分设为零并去掉临时实践方案"),
                       (effects,"全程沿用开场概率，去掉战中更新和临时实践方案")):
        if not check:
            continue
        html.append(f'<p>{desc}。{check["total"]} 次选择中，<b>{check["changed"]} 次</b>会改变。</p>')
        if not check["changes"]:
            continue
        html.append('<div class="changes">')
        for change in check["changes"]:
            i = change["frame"]
            fixed,actual = ACTIONS[change["fixed"]],ACTIONS[change["actual"]]
            label = f'第 {i} 帧　{fixed} → <b>{actual}</b>'
            if "baseline_probability" in change:
                label += (f'　{actual}概率 {change["baseline_probability"]:.2%}'
                          f' → {change["actual_probability"]:.2%}')
            if i in attempts and attempts[i]["exclusion"]:
                label += '　'+EXCLUDED[attempts[i]["exclusion"]]
            html.append(f'<a href="#f{i}">{label}</a>' if i in attempts else f'<span>{label}</span>')
        html.append('</div>')
    html.append('<h2>反击选择和结果</h2><p>横向橙色亮线和垫步后的位移是两种候选信号。'
                '按计划松开只代表按键完成。需从画面核对游戏是否响应。</p>')
    for group,c in data.get("counters",{}).items():
        html.append(f'<p>{GROUPS[group]}的候选信号出现 {c["confirmed"]} 次，'
                    f'{c["choices"]} 次具备反击条件，实际按下攻击 {c["attacks"]} 次，'
                    f'其中 {c["thrusts"]} 次尝试长按。按计划松开 {c["completed"]} 次，'
                    f'其中长按完成 {c["thrusts_completed"]} 次。选择等待 {c["waits"]} 次。</p>')
    teacher = data["teacher"]
    chain = data.get("pressure")
    if chain is not None:
        html.append(f'<p>狼先出刀，随后疑似被对方弹开 {len(chain["deflections"])} 次。'
                    f'追击时按下攻击 {chain["attacks"]} 次，主动等待 {chain["waits"]} 次。</p>')
        for ev in chain["deflections"]:
            peak = ev.get("posture_event")
            if not peak:
                detail = '确认前 120 毫秒的架势记录不足。'
            elif not peak["drop"]:
                detail = '确认前 120 毫秒未见敌人架势下降。'
            else:
                detail = f'确认前 {peak["before_ms"]:.0f} 毫秒，敌人架势读数瞬间下降 {peak["drop"]}。'
            html.append(f'<p><a href="#f{ev["attack"]}">第 {ev["attack"]} 帧出刀</a>，'
                        f'第 {ev["flash"]} 帧确认亮线，相隔 {ev["age_ms"]:.0f} 毫秒。{detail}</p>')
        if chain["deflections"]:
            html.append('<p>架势的瞬时变化只供战后核对。评分按短期窗口内的净变化计算，火花本身不加减分。</p>')
    if teacher["rounds"]:
        start = teacher["rounds"][0]["probabilities"]
        after = teacher["next_weights"]
        split_text = '追击与首次近身出刀分开统计。' if "pressure" in start else ''
        if any("calm_ms" in q for q in attempts.values()):
            split_text += '表中列出近身基础概率。持续低威胁时提高出刀概率，具体数值见每次选择的记录。'
        peril_note = '危招按编号另列。' if "perils" in teacher else ''
        if "initial_motions" in teacher:
            split_text += '已认出的普通动作单独计分，见普通编号表。'
        html.append('<h2>场景基础概率与得分</h2><p>教师把未分配编号的有效得分加到同一场景、同一选择的历史记录中。'
                    f'{split_text}{peril_note}只有下一轮才会用上已经结算的新概率。</p>'
                    '<div class="scroll"><table><thead><tr><th>场景和选择</th><th>已计分 / 尝试</th>'
                    '<th>正 / 零 / 负</th><th>平均得分</th><th>开场概率</th><th>结算概率</th>'
                    '<th>变化百分点</th></tr></thead><tbody>')
        for group,choices in start.items():
            if group.startswith("peril_") and "perils" in teacher:
                continue
            for action in choices:
                rows = [q for q in attempts.values() if q["context"]==group and q["action"]==action
                        and not q.get("strategy",{}).get("cue")]
                scores = [q["reward"] for q in rows if not q["exclusion"]]
                mean = signed(sum(scores)/len(scores)) if scores else "无样本"
                split = f'{sum(s>0 for s in scores)} / {scores.count(0.)} / {sum(s<0 for s in scores)}'
                html.append(f'<tr><td>{GROUPS[group]}{ACTIONS[action]}</td>'
                            f'<td>{len(scores)} / {len(rows)}</td><td>{split}</td><td>{mean}</td>'
                            f'<td>{start[group][action]:.2%}</td><td>{after[group][action]:.2%}</td>'
                            f'<td>{100*(after[group][action]-start[group][action]):+.2f}</td></tr>')
        html.append('</tbody></table></div>')
    return "".join(html)+ordinary_text(data,attempts)+peril_text(data["teacher"],attempts)


def group_effects_text(info,attempts):
    effects = info.get("group_effects")
    support = info.get("group_support")
    header = ""
    if support and (support["opening"]["pairs"] or support["closing"]["pairs"]):
        before, after = support["opening"], support["closing"]
        header = (f'<h2>同一招试过几种打法</h2><p>开场有 {before["pairs"]} 组动作和情境，'
                  f'其中 {before["single_outcome"]} 组只有一次有效结果。'
                  f'至少两种打法有评分的组合由 {before["comparable"]} 组变为 {after["comparable"]} 组，'
                  f'两种打法各计分至少两次的组合由 {before["repeated"]} 组变为 {after["repeated"]} 组。'
                  f'决定出手时已有不同打法可比较的机会共 {info["counts"].get("group_compared",0)} 次。'
                  '只统计实时认出的选择和开场已有的经验。'
                  '尝试次数仅表示样本覆盖，无法据此断定哪种打法更好。</p>')
    if not effects:
        return header
    counts = info["counts"]
    parts = ["<h2>哪些 A 组得分改变了出手</h2>",
             f'<p>有 {counts["group_prior"]} 次在出手前查到同组、同情境的评分，'
             f'其中 {counts["group_history"]} 次可用到前场记录。'
             '每行单独撤去一项影响，保留相同的画面、尝试次数和随机数。各行可能重合，不能相加。'
             '平均改选次数按所有可能的抽签值计算。只有实发或主动等待且结果完整的记录才能核实。</p>',
             '<div class="scroll"><table><thead><tr><th>撤去的影响</th><th>概率变化</th>'
             '<th>同一抽签值会改选</th><th>其中已核实</th><th>平均改选次数</th></tr></thead><tbody>']
    examples = []
    for key,title in (("without_session","本场 A 组得分"),("without_history","前场 A 组得分"),
                      ("without_scores","所有 A 组得分"),("without_probe","A 组额外探索")):
        row = effects[key]
        parts.append(f'<tr><td>{title}</td><td>{row["affected"]}</td><td>{row["changed"]}</td>'
                     f'<td>{row["confirmed"]}</td><td>{row["expected_changes"]:.2f}</td></tr>')
        for e in row["examples"]:
            result = f'实际得分 {e["reward"]:+.3f}' if e["confirmed"] else '未计入已核实次数'
            label = f'第 {e["frame"]} 帧'
            # A refill can block the button after a choice was drawn. Such
            # choices have no scored attempt or corresponding detail card.
            label = (f'<a href="#f{e["frame"]}">{label}</a>' if e["frame"] in attempts
                     else label+"（仅有选择记录）")
            examples.append(f'<p>{label} '
                            f'{escape(e["move"])} · {GROUPS[e["context"]]}，撤去{title}会选'
                            f'{ACTIONS[e["alternative"]]}。记录中选了{ACTIONS[e["choice"]]}，'
                            f'该选择的概率由 {e["before"]:.1%} 变为 {e["after"]:.1%}，{result}。</p>')
    return header+"".join(parts+["</tbody></table></div>"]+examples)


def progress_text(data,attempts):
    info = data.get("feedback")
    if info is None:
        return ""
    span = data["continuity"]["longest"]
    parts = ["<h2>连续对战与按招学习</h2>"]
    if span:
        parts.append(f'<p>第 {span["first_frame"]} 至 {span["last_frame"]} 帧连续授权 '
                     f'{span["seconds"]:.2f} 秒，跨过 {span["refills"]} 次原地回血。'
                     f'攻击 {span["attacks"]} 次，防御 {span["guards"]} 次。</p>')
    else:
        parts.append("<p>本场没有找到同时包含攻击、防御和确认回血的连续授权片段。</p>")
    counts = info["counts"]
    if counts.get("ordinary_decisions"):
        parts.append(f'<p>普通出手机会 {counts["ordinary_decisions"]} 次，'
                     f'决定前认出动作 {counts["ordinary_recognized"]} 次。'
                     f'有 {counts.get("comparison_draws",0)} 次为较少尝试的动作分配了额外探索机会。'
                     f'按同一抽签值复算，这个调整改变了 {counts.get("comparison_changes",0)} 次选择，'
                     f'其中 {counts.get("comparison_graded",0)} 次有完整评分。'
                     '下方逐轮表列出基础概率。认出编号后，教师会按出手机会单独保存得分。</p>')
    parts.append(group_effects_text(info,attempts))
    parts.append(f'<p>共有 {info["comparable"]} 组招式和出手机会试过不同的应对。'
                 f'固定每次抽签值和尝试次数，只撤去同一招本场的评分，有 {info["confirmed"]} 次'
                 '能核对到学生改选、实际操作和后续结果。'
                 f'另有 {counts.get("unconfirmed",0)} 次缺少完整结果，未计入。'
                 '这项检查无法预知换个操作后游戏会发生什么。</p>')
    for item in info["examples"]:
        q = item["current"]
        prior = "、".join(f'<a href="#f{v["frame"]}">第 {v["episode"]} 轮 {ACTIONS[v["action"]]}'
                         f'，得分 {v["reward"]:+.2f}</a>' for v in item["prior"])
        parts.append(f'<p><b>{escape(item["move"])} · {GROUPS[item["context"]]}</b>　{prior}。'
                     f'第 {q["episode"]} 轮，同一抽签值原会选{ACTIONS[item["without_scores"]]}，'
                     f'<a href="#f{q["frame"]}">第 {q["frame"]} 帧实际{ACTIONS[q["action"]]}</a>。'
                     f'该选择的概率从 {item["baseline_probability"]:.1%} 变为 {item["actual_probability"]:.1%}。'
                     f'评分期内狼损失 {q["wolf_loss"]} 点生命，敌人损失 {q["enemy_loss"]} 点。</p>')
    return "".join(parts)


def rise_text(info, by_frame=None, image_at=None):
    if not info:
        return ""
    labels = (("shifted","镜头和狼都移动"),("still","背景基本未变"),
              ("pan_only","镜头转动但狼几乎未动"),("unknown","证据不足"),("interrupted","观察中断"))
    def describe(counts):
        return "，".join(f"{label} {counts[key]} 次" for key,label in labels if counts.get(key)) or "无记录"
    details = []
    names = dict(labels)
    for case in info.get("cases", ()):
        f = by_frame[case["frame"]]
        images = [image_at(f,"发现掉血")]
        notes = []
        for tap, caption in zip(case["taps"], ("首按","补按")):
            images.append(image_at(by_frame[tap["frame"]], caption+"决策"))
            line = f'{caption}决策画面距掉血 {tap["image_ms"]} 毫秒。{names[tap["outcome"]]}。'
            if "checked_frame" in tap:
                line += f'采样时狼的最大水平位移为 {tap["travel"]:.2f}。'
                images.append(image_at(by_frame[tap["checked_frame"]],caption+"后观察"))
            notes.append(line)
        result = "未按键" if not notes else "补按一次" if len(notes)==2 else "仅首按"
        details.append(f'<details><summary>第 {f["episode"]} 轮　{f["frame"]} 帧　'
                       f'损失 {case["loss"]}/{case["max_hp"]}　{result}</summary>'
                       f'<p>{" ".join(notes)}</p><div class="shots">{"".join(images)}</div></details>')
    return (f'<h2>重伤后的起身尝试</h2><p>单次损失生命上限的 {info["threshold_percent"]}% 或更多时，'
            f'有 {info["hits"]} 次进入保护。首按空格 {info["first"]} 次，补按 {info["retry"]} 次，'
            f'未发出起身按键 {info["no_press"]} 次。保护期间的 {info["ungraded_guards"]} 次防御和起身按键不计入策略评分。</p>'
            f'<p>首按后，{describe(info["after_first"])}。补按后，{describe(info["after_retry"])}。'
            '锁定跟随和受击击退都会改变镜头，以上观察无法证明狼已站起。</p>'
            + ('<details><summary>查看每次重伤与按键前后的画面</summary>'+"".join(details)+"</details>"
               if details else ""))


def approach_text(info, by_frame=None, image_at=None):
    if not info:
        return ""
    walk, wait = info["approach"], info["wait"]
    gaps = info["long_gaps"]
    effect = ""
    if info.get("ramp_checked"):
        effect = (f'保留每轮经验和抽签值，去掉随时间提高前进概率的规则，'
                  f'{info["ramp_checked"]} 次可核对选择中有 {info["ramp_changes"]} 次会从前进变成等待。')
    details = []
    labels = {"view_angle":"视角限制","uncertain":"坐标或锁定不稳","unknown_motion":"武器轨迹不足",
              "threat":"威胁或高度限制","defend":"观察防御机会","wait":"选择等待","cooldown":"动作冷却",
              "rise_check":"观察起身","rise_wait":"等待起身","approach":"判断接近","warning":"危招警戒",
              "near":"观察近身机会","escape_recovery":"观察离墙结果","finisher":"旧版暂停"}
    for gap in sorted(gaps, key=lambda g:-g["seconds"])[:3]:
        duration = sorted(gap["state_seconds"].items(),key=lambda q:-q[1])
        causes = "，".join(f'{labels.get(k,"其他观察")} {t:.2f} 秒' for k,t in duration[:3])
        images = ""
        if image_at and by_frame:
            images = "".join(image_at(by_frame[gap[key]],caption) for key,caption in (
                ("start_frame","开始"),("middle_frame","中间"),("end_frame","结束边界")))
        details.append(f'<details><summary>第 {gap["start_frame"]} 帧起，连续 {gap["seconds"]:.2f} 秒无按键'
                       f'</summary><p>主要状态有{causes}。</p><div class="shots">{images}</div></details>')
    return (f'<h3>主动接近与停顿</h3><p>远处前进 {walk["attempts"]} 次，计分 {walk["scored"]} 次。'
            f'主动等待 {wait["attempts"]} 次，计分 {wait["scored"]} 次。'
            f'其中 {info["high_walks"]} 次前进发生在锁定点偏高时，{info["slope_walks"]} 次通过了额外的地形高差检查。两种情况可能重叠。'
            f'选择前进和选择等待都要检查前 150 毫秒内是否仍可接近。</p>'
            f'<p>自动交战中连续至少 2 秒没有新按键且未按住任何键的时段共 {len(gaps)} 段，'
            f'合计 {info["long_idle_s"]:.2f} 秒。所有无按键时段里，视角限制占 {info["angle_idle_s"]:.2f} 秒。'
            f'倒地观察和主动等待也可能出现在这些时段。</p><p>{effect}</p>{"".join(details)}')


def active_text(active):
    if not active or not active["seconds"]:
        return "没有可连续核对的自动操作时段。"
    counts, rates = active["counts"], active["per_minute"]
    entries = [("attacks","出刀按下"),("guards","防御按下"),("wolf_loss","狼掉血"),
               ("enemy_loss","敌人掉血"),("wolf_at_one","狼降至 1 点生命")]
    table = "".join(f"<tr><td>{label}</td><td>{counts[k]}</td><td>{rates[k]:.2f}</td></tr>"
                    for k,label in entries)
    latency = active["source_to_guard_receipt"]
    delay = (f' 从画面时间到防御按键回执的中位数为 {latency["median_ms"]:.2f} 毫秒，'
             f'第 95 百分位为 {latency["p95_ms"]:.2f} 毫秒。') if latency["count"] else ""
    return (f'<p>有效自动交战合计 {active["seconds"]:.2f} 秒。排除暂停、手动接管和断帧，'
            '同一次掉血只计一次。按下次数按系统回执统计，游戏可能忽略输入。</p>'
            '<table><thead><tr><th>指标</th><th>总计</th><th>每分钟</th></tr></thead>'
            f'<tbody>{table}</tbody></table><p>{active["attacks_with_300ms"]} 次出刀有完整的后续 300 毫秒记录，'
            f'其中 {active["guard_within_300ms"]} 次按下了防御。{delay}</p>')




def render(run, folder=None):
    run = Path(run).resolve()
    folder = Path(folder).resolve() if folder else run/"exploration-learning"
    data = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    frames = lines(run/"teacher/frames.jsonl")
    rows, follow = (lines(folder/f"{name}.jsonl") for name in ("credits","follow-up"))
    if (len(frames) != data["frames"] or any(f["run_id"] != data["run_id"] for f in frames)
            or any(q["run_id"] != data["run_id"] for q in rows)):
        raise ValueError("探索反馈和画面来自不同场次。")
    teacher = data["teacher"]
    if teacher["version"] != VERSION or data["source"] != "verified_live":
        raise ValueError("探索反馈只接收已经核对的实战记录。")
    times = [f["source_ns"] for f in frames]
    by_frame = {f["frame"]: f for f in frames}
    counts = Counter(r["episode"] for r in rows if not r["exclusion"])
    source = "下表显示当时使用的概率。教师已从原始按键和坐标重新计算并逐轮核对。"
    source += f' 画面共 {len(frames):,} 张。'
    if data["tail_missing_ms"]>0:
        source += f' 末尾 {data["tail_missing_ms"]:.1f} 毫秒缺少状态采样。'
    cost = data.get("teacher_live_cost") or data["teacher_replay_cost"]
    label = "实机" if data.get("teacher_live_cost") else "离线复算"
    cost_text = f'{label}教师耗时的第 95 百分位为 {cost["p95_ms"]:.4f} 毫秒。' if cost["count"] else ""
    if teacher.get("attribution"):
        nc = teacher["counts"]
        source += (f' 普通选择有 {nc.get("recent_injury",0)} 次发生在受击后 400 毫秒以内，'
                   f'另有 {nc.get("immediate_injury",0)} 次刚操作 50 毫秒内受击。'
                   '这些结果保留在已排除列表，不计入策略样本。')
        if nc.get("heavy_refill"):
            source += f' 另有 {nc["heavy_refill"]} 次选择紧跟重伤后的练习回血，教师也跳过了评分。'
    watch = data.get("counter_live_cost")
    pressure = data.get("pressure_live_cost")
    if pressure and pressure["count"]:
        cost_text += (f' 出刀后 {pressure["count"]} 帧进行追击检查，'
                      f'第 95 百分位为 {pressure["p95_ms"]:.4f} 毫秒。')
    if watch and watch["count"]:
        cost_text += (f' 实机有 {watch["count"]} 帧单独检查反击信号，'
                      f'这些帧的信号检查耗时第 95 百分位为 {watch["p95_ms"]:.4f} 毫秒。')
    peril = data.get("peril_live_cost")
    for key,caption in (("motion_live_cost","普通动作特征更新"),("motion_choice_cost","含识别的出手选择")):
        timing = data.get(key)
        if timing and timing["count"]:
            cost_text += f' {caption}的实机耗时第 95 百分位为 {timing["p95_ms"]:.4f} 毫秒。'
    if peril and peril["count"]:
        cost_text += (f' 危招观察期共 {peril["count"]} 帧，取样和选择动作的耗时'
                      f'第 95 百分位为 {peril["p95_ms"]:.4f} 毫秒。')
    def display(group, option):
        value = data["memory"]["after"][group][option]
        return f'<article>结算基础概率 · {GROUPS[group]}{ACTIONS[option]}<strong>{value:.2%}</strong></article>'
    cards = (f'<article>有效尝试 / 全部候选<strong>{sum(counts.values())} / {len(rows)}</strong></article>'
             +display("near","attack")+display("approach","approach"))
    rounds = []
    options = [("near","attack"), ("near","circle"), ("approach","approach"),
               ("peril_close","step"), ("peril_far","step"), ("after_deflect","attack"),
               ("after_mikiri","attack"), ("after_mikiri","thrust"), ("pressure","attack")]
    cards += display("pressure","attack")
    extra_headers = '<th>弹反后出刀</th><th>识破后短按</th><th>识破后长按</th><th>追击出刀</th>'
    for rnd in teacher["rounds"]:
        episode = rnd["episode"]
        probs = "".join(f'<td>{rnd["probabilities"][g][a]:.2%}</td>' for g,a in options)
        rounds.append(f'<tr><td>{episode}</td><td>{counts[episode]}</td>{probs}</tr>')
    def image_at(f, title):
        path = run/"student"/f'{f["frame"]:08d}.jpg'
        try:
            link = quote(Path(os.path.relpath(path,folder)).as_posix())
        except ValueError:  # Separate Windows volumes.
            link = path.as_uri()
        return (f'<a href="{link}"><img loading="lazy" src="{link}" alt="第 {f["frame"]} 帧">'
                f'{title} · {f["frame"]} 帧</a>')
    attempts = []
    flares = {p["attack"]:p for p in (data.get("pressure") or {}).get("deflections",[])}
    for q, r in zip(rows, follow, strict=True):
        if q["frame"] != r["frame"] or q["frame"] not in by_frame:
            raise ValueError("尝试与跟踪记录未对齐。")
        f = by_frame[q["frame"]]
        observed = not q["exclusion"]
        result = signed(q["reward"]) if observed else EXCLUDED[q["exclusion"]]
        detail = f'抽到此动作的概率为 {q["probability"]:.2%}。'
        if proof := q.get("injury_timing"):
            delta = proof["delta_ns"]/1e6
            side = "后" if delta > 0 else "前"
            detail += f' 操作{side} {abs(delta):.1f} 毫秒观测到狼损失 {proof["hp_loss"]} 点生命。'
            if outcome := q.get("raw_outcome"):
                detail += f' 原始窗口得分 {outcome["reward"]:+.3f}，仅供复核，不更新策略。'
        if "calm_ms" in q:
            detail += f' 近身时连续 {q["calm_ms"]:.0f} 毫秒未见明显攻势，这次选择提高了出刀概率的基础权重。'
        if q.get("approach_version"):
            detail += f' 本次选择前已连续观察到 {q["advance_ms"]:.0f} 毫秒的远距低威胁画面。'
            if q.get("high_approach"):
                detail += ' 锁定点偏高，已通过远距稳定性检查。'
            if q.get("slope_approach"):
                detail += ' 双方高度不同，脚下和前方一步都能匹配先前的通行记录。'
            if q.get("approach_interruption"):
                detail += f' 第 {q["approach_interruption"]["frame"]} 帧不再符合继续前进的条件。'
            if q.get("contact_before_stop"):
                detail += ' 中断前已确认血量变化，只计入中断前的结果。'
        if "strategy" in q:
            cue = q["strategy"]["cue"]
            if cue:
                detail += f' 第 {cue["frame"]} 帧稳定认出动作 {escape(cue["label"])}。'
            else:
                detail += ' 没有稳定编号，沿用场景经验。'
            if q["strategy"]["mode"] == "compare":
                detail += " 这次为样本较少的选择留了额外探索机会。"
            if cue and cue.get("phase"):
                detail += f' 第 {cue["phase_frame"]} 帧稳定认出阶段 {cue["phase"]:03d}。'
                if q["strategy"].get("phase_weight"):
                    detail += f' 阶段经验在这次选招中占 {q["strategy"]["phase_weight"]:.1%}。'
                if cue.get("transitions"):
                    likely = cue["transitions"][0]
                    detail += (f' 过往连续观察中，随后出现阶段 {likely["phase"]:03d} 的次数为'
                               f' {likely["count"]}/{likely["observed"]}。两次通过的间隔中位数为'
                               f' {likely["passage_interval_ms"]} 毫秒。')
        if q.get("practice"):
            instruction = q["practice"]
            detail += (f' 教师方案 {instruction["number"]} 建议尝试{ACTIONS[instruction["try_action"]]}，'
                       f'原选择为{ACTIONS[instruction["original"]]}。')
        images = [image_at(f,"做出选择")]
        if q["frame"] in flares:
            trigger = flares[q["frame"]]
            images.append(image_at(by_frame[trigger["flash"]],"疑似敌方弹反"))
            detail += f' 出刀后 {trigger["age_ms"]:.0f} 毫秒出现橙色亮线，暂停追击。'
        if "pressure_anchor" in q:
            if "overlap_ns" in q:
                delay = (q["overlap_ns"]-q["start_ns"])/1.e6
                detail += (f' 决定后 {delay:.1f} 毫秒，敌人生命减少 {q["overlap_hp"]} 点，'
                           f'架势余量减少 {q["overlap_posture"]} 点。变化仍在上一刀的观察范围内，这次不计分。')
            images.insert(0,image_at(by_frame[q["pressure_anchor"]],"上一刀"))
        if q.get("peril"):
            info = q["peril"]
            clip = info["clip"]
            samples = clip["samples"]
            label = escape(info["match"] or "无可靠匹配")
            detail += (f' 按键前匹配结果为 {label}，{PERIL_MODES[info["mode"]]}。'
                       f'有效取样 {sum(bool(x) for x in samples)} / {len(samples)}。')
            if observed and q.get("move_id"):
                detail += f' 教师把这次得分记入 {escape(q["move_id"])}。'
            images.insert(0,image_at(by_frame[clip["anchor"]["frame"]],"确认危字"))
        if observed:
            if "distance_before" in q:
                detail += (f' 双方水平距离从 {q["distance_before"]:.2f} 变为 {q["distance_after"]:.2f}。'
                           '距离变化不计分。')
            elif q["context"]=="approach":
                detail += f' 有效距离缩短量 {q["distance_gain"]:+.4f}，含双方位移。'
            detail += explain_score(q)
            if r.get("response"):
                response = r["response"]
                delay = response["injury_ms"]
                when = f'按键回执后 {delay:.0f} 毫秒首次掉血，在此之前' if delay is not None else '短期结算前'
                detail += (f' {when}狼最多升高 {response["max_rise"]:.2f} 个单位，'
                           f'水平位移最大为 {response["max_horizontal"]:.2f} 个单位。')
            detail += (f' 短期得分 {signed(q["short_reward"])}，敌人损失 {q["enemy_hp_loss"]} 点生命，'
                       f'架势读数下降 {q["enemy_posture_drop"]}，狼损失 {q["wolf_hp_loss"]} 点生命。')
            if "guard_cut_ns" in q:
                cut = (q["observed_until_ns"]-q["start_ns"])/1e6
                guard = (q["guard_cut_ns"]-q["start_ns"])/1e6
                detail += (f' 按键后 {cut:.0f} 毫秒提前结算。血量变化已跨游戏更新确认，'
                           f'随后在 {guard:.0f} 毫秒时防御，此后的结果未计入这次出刀。')
            if q.get("follow_end")=="hp_change":
                ms = (q["follow_until_ns"]-q["start_ns"])/1e6
                detail += (f' 约 {ms:.0f} 毫秒时，狼再损失 {q["late_wolf_hp_loss"]} 点生命，'
                           f'敌人再损失 {q["late_enemy_hp_loss"]} 点生命。后续修正 {signed(q["late_adjustment"])}。')
            if "late_posture" in q:
                proof = q["late_posture"]
                event = (proof["sample_ns"]-q["start_ns"])/1e6
                confirm = (proof["confirmed_ns"]-q["start_ns"])/1e6
                detail += (f' 第 {event:.0f} 毫秒敌人架势余量下降 {proof["drop"]} 点，'
                           f'第 {confirm:.0f} 毫秒再次确认。补计 {signed(q["late_adjustment"])}，'
                           '仍按一次尝试统计。')
            for field, caption in (("observed_until_ns","短期结算前"),("follow_until_ns","后续结算前")):
                if field not in q:
                    continue
                j = bisect_right(times,q[field])-1
                if j >= 0 and frames[j]["segment"]==q["segment"] and frames[j]["frame"]!=q["frame"]:
                    images.append(image_at(frames[j],caption))
        if r["status"]=="observed":
            later = "中途有其他自动按键" if r["later_input"] else "中途没有其他自动按键"
            detail += (f' 整段观察 {r["duration_ms"]:.0f} 毫秒，狼损失 {r["wolf_hp_loss"]} 点生命，'
                       f'敌人损失 {r["enemy_hp_loss"]} 点生命。{later}。')
        else:
            detail += " 后续观察不完整。"
        key = "credited" if observed else "excluded"
        opened = " open" if q.get("late_adjustment") else ""
        action = q["action"]
        attempts.append(f'<details class="{key} {action}" id="f{q["frame"]}"{opened}>'
                        f'<summary>第 {q["episode"]} 轮　{q["frame"]} 帧　{GROUPS[q["context"]]}'
                        f'{ACTIONS[action]}　{result}</summary>'
                        f'<p>{detail}</p><div class="shots">{"".join(images)}</div></details>')
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    by_attempt = {r["frame"]:r for r in rows}
    from . import encounters
    actor = encounters.BY_ENTITY.get(frames[0].get("target_id")) if frames else None
    for name,value in dict(NAME=escape(run.name), BOSS=escape(actor.title if actor else "对手"), SOURCE=source,
                           COST=cost_text, CARDS=cards,
                           ACTIVE=progress_text(data,by_attempt)+rise_text(data.get("rise"),by_frame,image_at)
                                  +approach_text(data.get("approach"),by_frame,image_at)+active_text(data.get("active")),
                           DECISIONS=coaching_text(data["teacher"])+decision_text(data,by_attempt), EXTRA_HEADERS=extra_headers,
                           COUNTER_WINDOWS="疑似弹反和识破后的选择分别观察 600 和 800 毫秒。追击单独观察 600 毫秒。",
                           ROUNDS="".join(rounds), ITEMS="".join(attempts) or "本场没有候选尝试。").items():
        template = template.replace("@@"+name+"@@", value)
    page = folder/"index.html"
    page.write_text(template,encoding="utf-8")
    return page

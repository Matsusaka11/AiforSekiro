"""Time-aligned shadow evaluation, independent of the live controller."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from . import guard_forecast as forecast
from .guard_control import FRAME_LIMIT, MS
from .guard_latency import distribution
from .guard_metrics import evaluate, scoring_windows
from .guard_sequence import COOLDOWN_NS, GAP_NS, Pulse
from .recording import identity
from .specialist_guard import Network, OBSERVER_VERSION, OPENING, TRACE, TRACE_DTYPE, VERSION
from .weapon_guard import RELEASE_NS


def predict(examples, network):
    guard = np.full(len(examples.x), np.nan)
    logits = np.full((len(examples.x),forecast.BINS,3), np.nan, np.float32)
    for i, window in examples.windows():
        guard[i], logits[i] = network.predict(window)
    if not np.array_equal(np.isfinite(guard), examples.data["valid"]):
        raise ValueError("专属防御与共享防御没有使用相同的观察。")
    return guard, logits


def average_precision(y, scores):
    """Rank true guard windows first. Equal scores share one threshold, including constant scores."""
    if len(y)==0 or not y.any() or y.all():
        return None
    if not np.isfinite(scores).all():
        raise ValueError("排序评价需要有效的风险分数。")
    order = np.argsort(-scores,kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    positives = np.cumsum(y[order])[ends]
    return float(np.dot(positives/(ends+1), np.diff(np.r_[0,positives]))/positives[-1])


def log_loss(logits, labels, temperature):
    """Average negative log probability of observed conditional outcomes, excluding censored bins."""
    known = labels>=0
    if not known.any():
        return None
    p = forecast.conditional(logits[known], temperature)
    return float(-np.log(p[np.arange(len(p)), labels[known]].clip(1e-30)).mean())


def suggestions(examples, scores, cutoff, *, ready=None, consecutive=False):
    flags = np.zeros(len(scores), bool)
    if cutoff is not None:
        alert = Pulse(cutoff) if consecutive else forecast.Alert(cutoff)
        active = examples.active
        if ready is not None:
            age = ready-examples.data["times"]
            active = active & (age>=0) & (age<=FRAME_LIMIT)
        for i, time in enumerate(examples.data["times"]):
            if examples.data["dispatch"][i] >= 0:
                flags[i] = alert.step(int(time), examples.pulse_linked[i],
                                      float(scores[i]) if active[i] else None)
    return flags


def _misses(examples, flags, dispatch, windows, hits, scores, cutoff):
    """Account for each uncovered HP reference without changing the alert or its threshold."""
    data = examples.data
    times = data["times"]
    high = examples.active & (scores>=cutoff)
    alerts = np.flatnonzero(flags)
    previous = {}
    matched = {h["frame"] for h in hits if h["frame"] is not None}
    counts = dict(no_active_window=0,below_cutoff=0,early=0,previous_matched=0,other_high=0)
    for event,ix,hit in zip(data["events"],windows,hits,strict=True):
        key = tuple(event["track"])
        after = previous.get(key,-1)
        previous[key] = event["end_ns"]
        if event["kind"]!="hp_drop" or hit["frame"] is not None:
            continue
        if not examples.active[ix].any():
            counts["no_active_window"] += 1
            continue
        candidates = ix[high[ix]]
        if not len(candidates):
            counts["below_cutoff"] += 1
            continue
        first = candidates[0]
        k = alerts.searchsorted(first)-1
        if k>=0:
            j = alerts[k]
            # Separate early alerts from ones that already covered the previous change.
            if (0<=dispatch[j]-times[j]<=FRAME_LIMIT
                    and identity(data["rows"][j])==key and examples.pulse_linked[j+1:first+1].all()
                    and (times[first]-times[j]<COOLDOWN_NS
                         or high[j:first].all() and np.all(np.diff(times[j:first+1])<=GAP_NS))):
                if data["rows"][j]["frame"] in matched:
                    counts["previous_matched"] += 1
                    continue
                if after<dispatch[j]<=event["end_ns"]-RELEASE_NS:
                    counts["early"] += 1
                    continue
        counts["other_high"] += 1
    return counts


def measure(examples, flags, dispatch=None, *, scores=None, cutoff=None):
    data = examples.data
    if dispatch is None:
        dispatch, windows = data["dispatch"], data["eligible"]
    else:
        windows = scoring_windows(data, dispatch)
    result = evaluate(data, flags, windows=windows, details=True)
    times = {row["frame"]: int(t) for row,t in zip(data["rows"],dispatch,strict=True)}
    hits = result.pop("events")
    leads = [(event["start_ns"]-times[hit["frame"]])/MS
             for event,hit in zip(data["events"],hits,strict=True)
             if hit["kind"]=="hp_drop" and hit["frame"] is not None]
    result["hp100"] = sum(t >= 100 for t in leads)
    if scores is not None:
        result["missed_hp"] = _misses(examples,flags,dispatch,windows,hits,scores,cutoff)
    return result


def compare(examples, logits, cutoff, temperature):
    """Compare at one decision clock. The audit separately checks actual completion."""
    data = examples.data
    prob = forecast.distribution(logits,temperature)
    scores = forecast.risk(prob,data["dispatch"]-data["times"])
    result = dict(shared=measure(examples, examples.flags & examples.active),
                  scored=int(examples.active.sum()), cutoff=cutoff, temperature=temperature)
    if "forecast_targets" in data:
        known = examples.active & data["guard_mask"]
        labels = examples.labels()[known]
        result.update(ap=average_precision(labels,scores[known]),
                      shared_ap=average_precision(labels,examples.scores[known]),
                      nll=log_loss(logits[examples.active],data["forecast_targets"][examples.active],temperature))
    if cutoff is not None:
        flags = suggestions(examples, scores, cutoff)
        result["same_time"] = measure(examples,flags,scores=scores,cutoff=cutoff)
    return result


def audit(run, meta, examples):
    """Read the opening bytes, never the bank that may have changed after the fight."""
    cfg = meta["guard_test"]
    spec = cfg["reflection"]
    info = cfg["specialist_guard"]
    folder = Path(run)/"teacher"
    archived = info["version"]==OBSERVER_VERSION
    net = Network.load((folder/OPENING).read_bytes(), spec["boss"], spec["marker"],
                       meta.get("game_speed"), meta["run_id"],archived_observer=archived)
    raw = (folder/TRACE).read_bytes()
    indices = np.flatnonzero(examples.data["dispatch"] >= 0)
    expected = dict(version=OBSERVER_VERSION if archived else VERSION,shadow_only=True,uid=examples.uid,model=net.digest,
                    count=len(indices), cutoff=net.info["cutoff"], temperature=net.info["temperature"],
                    trace=sha256(raw).hexdigest())
    if examples.uid != meta["run_id"] or info != expected:
        raise ValueError("专属防御的开场权重、运行身份或记录校验失败。")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        rows = z["rows"]
    data = examples.data
    if (rows.dtype != TRACE_DTYPE or rows.shape != indices.shape
            or not np.array_equal(rows["frame"], [data["rows"][i]["frame"] for i in indices])
            or not np.array_equal(rows["source"], data["times"][indices])
            or np.any(rows["start"] < data["receipts"][indices])
            or np.any(rows["ready"] < rows["start"]) or np.any(rows["end"] < rows["ready"])
            or np.any(rows["end"][:-1] > data["dispatch"][indices[1:]])):
        raise ValueError("专属防御帧号或计时与实战不一致。")
    guard, logits = predict(examples, net)
    prob = forecast.distribution(logits,info["temperature"])
    ready = np.full_like(data["dispatch"], -1)
    ready[indices] = rows["ready"]
    scores = forecast.risk(prob, ready-data["times"])
    flags = suggestions(examples, scores, info["cutoff"], ready=ready)
    if (not np.array_equal(guard[indices],rows["guard"],equal_nan=True)
            or not np.array_equal(prob[indices],rows["prob"],equal_nan=True)
            or not np.array_equal(scores[indices], rows["score"], equal_nan=True)
            or not np.array_equal(flags[indices], rows["suggest"])):
        raise ValueError("从开场权重无法复现专属防御的逐帧时序概率、分数和建议。")
    completion = np.full_like(data["dispatch"], -1)
    completion[indices] = rows["end"]
    stale = (completion-data["times"]) > FRAME_LIMIT
    result = compare(examples, logits, info["cutoff"], info["temperature"])
    if info["cutoff"] is not None:
        result["at_completion"] = measure(examples,flags,completion,scores=scores,cutoff=info["cutoff"])
    result.update(model=net.digest, uid=examples.uid, count=len(indices),
                  elapsed=distribution(rows["end"]-rows["start"]),
                  stale=int((stale & examples.active).sum()), stale_suggestions=int((stale & flags).sum()))
    return result


def controlled(examples, actions, spec):
    """Use actual controller scores and paired send times, never re-threshold a shared score."""
    data = examples.data
    n = len(examples.x)
    scores = np.full(n,np.nan)
    flags = np.zeros(n,bool)
    presses = np.zeros(n,bool)
    receipts = np.full(n,-1,np.int64)
    elapsed = []
    live = spec["binding"]=="right-mouse"
    for i,g in enumerate(a for a in actions if a["kind"]!="safety"):
        if g["kind"]!="decision":
            continue
        elapsed.append(g["forecast"]["ready_ns"]-g["decision_start_ns"])
        if g["student_score"] is not None:
            scores[i] = g["student_score"]
        flags[i] = g["student_suggest"] and examples.active[i]
        if g["request"]=="press" and g["result"]==("sent" if live else "simulated"):
            if not flags[i]:
                raise ValueError("专属防御按键没有对应的有效预警。")
            presses[i] = True
            receipts[i] = g["send_end_ns"]
    known = examples.active & data["guard_mask"]
    card = spec["controller"]
    return dict(shadow_only=False,live=live,model=card["model"],uid=examples.uid,cutoff=spec["cutoff"],
                temperature=card["temperature"],count=len(elapsed),scored=int(examples.active.sum()),
                elapsed=distribution(elapsed),ap=average_precision(examples.labels()[known],scores[known]),
                shared=measure(examples,examples.flags & examples.active),
                at_decision=measure(examples,flags,scores=scores,cutoff=spec["cutoff"]),
                at_receipt=measure(examples,presses,receipts))


def brief(result):
    if "error" in result:
        return f"专属防御未完成核验。{result['error']}"
    if result.get("shadow_only") is False:
        mode = "实际" if result["live"] else "模拟"
        chosen,receipt = result["at_decision"],result["at_receipt"]
        return (f"专属防御{mode}按下 {receipt['suggestions']} 次。{chosen['hp_total']} 次掉血前，"
                f"专属预警 {chosen['hp']} 次，按键回执覆盖 {receipt['hp']} 次，"
                f"同一时刻共享模型预警 {result['shared']['hp']} 次。")
    if result["cutoff"] is None:
        return f"专属防御核对了 {result['scored']} 次有效评分，尚未独立校准，不产生建议。"
    baseline = result["shared"]
    score = result.get("at_completion", result["same_time"])
    timing = "实际完成时间" if "at_completion" in result else "同一决策时间"
    return (f"按{timing}统计，{score['hp_total']} 次掉血前，共享预警 {baseline['hp']} 次，"
            f"专属预警 {score['hp']} 次。每分钟未匹配建议分别为 "
            f"{baseline['unmatched_per_min']:.2f} 和 {score['unmatched_per_min']:.2f}。专属未控制按键。")

"""Replay one frozen specialist with both output heads and both trigger rules. No live input."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import guard_forecast as forecast, specialist_review as review, specialist_samples as samples
from .guard_metrics import evaluate
from .reflection_review import read
from .specialist_guard import Network, OPENING
from .specialist_training import calibrate

RULES = (("timed", False), ("timed", True), ("scalar", False), ("scalar", True))


def scores_for(run, net):
    """Hold the trunk, frame, clock, availability and training population fixed."""
    scalar, logits = review.predict(run, net)
    probabilities = forecast.distribution(logits, net.info["temperature"])
    risk = forecast.risk(probabilities, run.data["dispatch"] - run.data["times"])
    return {"timed": risk, "scalar": scalar}


def _name(head, consecutive):
    return head + ("_two" if consecutive else "_one")


def fit_rules(calibration, net):
    if net.info["calibration"] != calibration.uid or calibration.uid in net.info["train"]:
        raise ValueError("只能在开场权重指定的独立校准场上比较触发方式。")
    scores = scores_for(calibration, net)
    rules = {}
    for head, consecutive in RULES:
        cutoff, metrics = calibrate(calibration, scores[head], consecutive=consecutive)
        if cutoff is None:
            raise ValueError(f"{head} 没有满足未匹配次数限制的有效门槛。")
        rules[_name(head, consecutive)] = dict(cutoff=cutoff, calibration=metrics)
    if (rules["timed_one"]["cutoff"] != net.info["cutoff"]
            or rules["timed_one"]["calibration"] != net.info["metrics"]):
        raise ValueError("未能复现开场专属权重的校准结果。")
    return rules


def _hp(run, flags):
    hits = evaluate(run.data, flags, details=True)["events"]
    return np.array([h["frame"] is not None for h in hits if h["kind"] == "hp_drop"], dtype=bool)


def paired(episodes, a, b):
    """Resample whole practice rounds, keeping a and b paired on each HP change."""
    ids, index = np.unique(episodes, return_inverse=True)
    result = dict(both=int((a & b).sum()), only_a=int((a & ~b).sum()),
                  only_b=int((b & ~a).sum()), neither=int((~a & ~b).sum()), rounds=len(ids))
    if len(ids) >= 2:
        delta = np.bincount(index, weights=a.astype(float) - b)
        n = np.bincount(index)
        rng = np.random.default_rng(17)
        draws = rng.integers(len(ids), size=(4000, len(ids)))
        values = 100 * delta[draws].sum(axis=1) / n[draws].sum(axis=1)
        result["delta_pp"] = round(float(100 * delta.sum() / n.sum()), 2)
        result["round_resample_95_pp"] = np.percentile(values, [2.5, 97.5]).round(2).tolist()
    return result


def compare(run, net, rules):
    if run.uid in net.info["train"] + [net.info["calibration"]]:
        raise ValueError("训练和校准场次不能参与留场对照。")
    scores = scores_for(run, net)
    measures = {"shared_reference": review.measure(run, run.flags & run.active)}
    hits = {}
    # The fifth arm keeps the deployed cutoff for a pure extra-frame delay test.
    for head, consecutive, name, cutoff in [
        (h, c, _name(h, c), rules[_name(h, c)]["cutoff"]) for h, c in RULES
    ] + [("timed", True, "timed_two_fixed", rules["timed_one"]["cutoff"])]:
        alerts = review.suggestions(run, scores[head], cutoff, consecutive=consecutive)
        measures[name] = dict(cutoff=cutoff, **review.measure(run, alerts))
        hits[name] = _hp(run, alerts)
    rounds = [e["track"][2] for e in run.data["events"] if e["kind"] == "hp_drop"]
    pairs = {name: paired(rounds, hits["timed_one"], result)
             for name, result in hits.items() if name != "timed_one"}
    return dict(run=run.data["name"], uid=run.uid, active=int(run.active.sum()),
                results=measures, timed_one_vs=pairs)


def sources_for(sources, info, uid):
    ids = [s[0] for s in sources]
    if (len(set(ids)) != len(ids) or uid not in ids or info["calibration"] not in ids
            or any(u not in ids for u in info["train"])):
        raise ValueError("缺少独立实战的入库顺序或校准依据。")
    i, end = ids.index(info["calibration"]), ids.index(uid)
    if i >= end or any(ids.index(u) >= i for u in info["train"]):
        raise ValueError("训练、校准、留场实战的先后顺序不符。")
    return sources[i], sources[i+1:end+1]


def run_check(path):
    """Use the opening snapshot even if post-fight training has replaced the current model."""
    path = path.resolve()
    meta = read(path / "session.json")
    cfg = meta["guard_test"]
    spec = cfg["reflection"]
    scope = (spec["boss"], spec["marker"], meta["game_speed"])
    uid = meta["run_id"]
    net = Network.load((path / "teacher" / OPENING).read_bytes(), *scope, uid)
    expected = spec.get("controller") or cfg.get("specialist_guard") or {}
    if net.digest != expected.get("model") or net.info["cutoff"] is None:
        raise ValueError("找不到与本场身份匹配并已校准的开场快照。")
    calibration, tests = sources_for(samples.records(*scope), net.info, uid)
    if tests[-1][1].resolve() != path:
        raise ValueError("开场快照不属于登记的实战。")
    rules = fit_rules(samples.load(calibration, *scope), net)
    results = []
    for source in tests:
        run = samples.load(source, *scope)
        result = compare(run, net, rules)
        recording = read(source[1] / "session.json")
        result.update(fps=recording["observed_fps"], speed=recording["game_speed"],
                      guard_owner=recording["guard_test"]["reflection"]["mode"])
        if source[0] == uid:
            actual = read(path / "combat" / "reflection-guard.json")["specialist_guard"]
            if actual.get("model") != net.digest:
                raise ValueError("战后报告与开场权重不一致。")
            if "same_time" in actual:
                for key, value in actual["same_time"].items():
                    if key != "missed_hp" and result["results"]["timed_one"][key] != value:
                        raise ValueError(f"开场时序预测与留场复算不一致。{key}")
        results.append(result)
        del run
    return dict(model=net.digest, train=net.info["train"], calibration=net.info["calibration"],
                temperature=net.info["temperature"], rules=rules, tests=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按开场快照比较时序输出、单值输出及是否连续确认。")
    parser.add_argument("--opening-run", type=Path, required=True)
    print(json.dumps(run_check(parser.parse_args().opening_run), ensure_ascii=False, indent=2))

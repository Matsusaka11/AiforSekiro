"""Causal recognition of teacher motion IDs for replay, display and ordinary attack choices."""
from collections import deque
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .guard_control import MS
from .guard_latency import distribution
from .action_group_features import CHANNELS
from .motion_features import FEATURE_VERSION
from .recording import connected
from .weapon_track import GAP_NS

VERSION = 2
DELAYS_MS = (0, 40, 80, 140, 220, 320, 400, 540, 700)
INPUT_SIZE = CHANNELS*len(DELAYS_MS)
MIN_SCORE, MIN_MARGIN = .35, .10


class CausalWindow:
    def __init__(self):
        self.history = deque()
        self.previous = None

    def step(self, stamp, observed, valid):
        """Accept the current raw visual row, never a smoothed teacher window."""
        now = stamp["source_ns"]
        if self.previous and (now <= self.previous["source_ns"] or stamp["frame"] <= self.previous["frame"]):
            raise ValueError("学生识别需要按时间顺序提供画面。")
        linked = connected(self.previous, stamp) and now-self.previous["source_ns"] < GAP_NS
        if not linked or not valid:
            self.history.clear()
        self.previous = stamp
        if not valid:
            return None, False
        sample = np.asarray(observed, dtype=np.float32)
        if sample.shape != (CHANNELS,) or not np.isfinite(sample).all():
            raise ValueError("需要完整的同帧普通动作特征。")
        self.history.append((now, sample.copy()))
        while self.history[0][0] < now - (DELAYS_MS[-1]+40)*MS:
            self.history.popleft()
        x = np.zeros((len(DELAYS_MS), CHANNELS), dtype=np.float32)
        i = len(self.history)-1
        for j, delay in enumerate(DELAYS_MS):
            target = now - delay*MS
            while i >= 0 and self.history[i][0] > target:
                i -= 1
            if i >= 0 and target-self.history[i][0] <= 40*MS:
                x[j] = self.history[i][1]
        return x.ravel(), linked and len(self.history)>1


class MotionStudent:
    """Plain numeric tree arrays. No pickle or sklearn dependency at inference."""
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as src:
            self.meta = json.loads(str(src["meta"]))
            for field in ("roots", "classes", "features", "thresholds", "left", "right", "leaves"):
                setattr(self, field, src[field])
        meta = self.meta
        n = len(self.features)
        if not str(meta.get("catalog", "")).startswith(("actions/groups/", "actions/phases/")):
            raise ValueError("只接受当前招式库训练的动作分组和阶段识别器。")
        if (meta["version"] != VERSION or meta["feature_version"] != FEATURE_VERSION or
                tuple(meta["delays_ms"]) != DELAYS_MS or meta["channels"] != CHANNELS
                or not n or not len(self.roots) or len(self.classes)<2 or self.classes[0] != 0
                or self.leaves.shape[1:] != (len(self.classes),)
                or any(a.shape != (n,) for a in (self.left, self.right, self.thresholds))
                or np.any(self.roots < 0) or np.any(self.roots >= n)
                or np.any(self.features >= INPUT_SIZE) or not np.isfinite(self.leaves).all()):
            raise ValueError("动作学生的身份、输入或分类器版本不匹配。")
        branches = self.features >= 0
        ids = np.nonzero(branches)[0]
        if any(np.any(a[ids] <= ids) or np.any(a[ids] >= n) for a in (self.left, self.right)):
            raise ValueError("动作学生包含无效决策树分支。")
        if np.any(self.left[~branches] < 0) or np.any(self.left[~branches] >= len(self.leaves)):
            raise ValueError("动作学生包含无效叶节点。")
        self.reset()

    def reset(self):
        """Discard a stream's temporal state without reloading the classifier."""
        self.history, self.last = CausalWindow(), 0

    def predict(self, x):
        ids = self.roots.copy()
        while True:
            split = self.features[ids]
            branch = split >= 0
            if not branch.any():
                break
            nodes = ids[branch]
            ids[branch] = np.where(x[split[branch]] <= self.thresholds[nodes],
                                   self.left[nodes], self.right[nodes])
        return self.leaves[self.left[ids]].mean(axis=0)

    def observe(self, frame, vector, valid):
        x, linked = self.history.step(frame, vector, valid)
        choice, score, margin = 0, 0., 0.
        if x is not None:
            probabilities = self.predict(x)
            k = int(np.argmax(probabilities))
            score = float(probabilities[k])
            margin = score - float(np.partition(probabilities, -2)[-2])
            if score >= MIN_SCORE and margin >= MIN_MARGIN:
                choice = int(self.classes[k])
        stable = f"{choice:03d}" if choice and linked and choice == self.last else None
        self.last = choice
        return dict(frame=frame["frame"], source_ns=frame["source_ns"], segment=frame["segment"],
                    candidate=f"{choice:03d}" if choice else None, stable=stable,
                    score=round(score, 5), margin=round(margin, 5))


def training_mask(frames, valid, extra, guards=None):
    """Reproduce the controller's availability and resets, never use its choices.

    Two early observation-only fights have no controller. The same lock, frame
    continuity and geometry checks apply to those frames without authorization.
    """
    live = np.asarray(valid,dtype=bool) & np.isfinite(extra[:,3])
    resets = np.zeros(len(frames), dtype=bool)
    if guards is not None:
        previous = None
        decisions = (g for g in guards if g["kind"]!="safety")
        for i, (frame, g) in enumerate(zip(frames, decisions, strict=True)):
            if (frame["frame"] != g["frame"] or g.get("run_id",frame["run_id"]) != frame["run_id"]
                    or g.get("source_ns",frame["source_ns"]) != frame["source_ns"]):
                raise ValueError("分组学生的操作时钟与对应画面不一致。")
            live[i] &= g["kind"]=="decision" and g["result"]!="blocked"
            resets[i] = previous != g.get("authorization")
            previous = g.get("authorization")
    return live, resets


def recognize(model, frames, vectors, valid, *, resets=None):
    """Process each frame before moving to the next, even when there is no teacher cut."""
    results, costs = [], []
    for i,(frame, x, ok) in enumerate(zip(frames, vectors, valid, strict=True)):
        if resets is not None and resets[i]:
            model.reset()
        start = perf_counter_ns()
        results.append(model.observe(frame, x, ok))
        costs.append(perf_counter_ns()-start)
    return results, distribution(costs)


def assess(model, predictions, timing, motions, trials=()):
    """Compare only to the fixed pre-fight library. Keep unknown intervals separate."""
    known = {f"{int(i):03d}" for i in model.classes if i}
    details, tags = [], {}
    ids = {p["frame"]:i for i,p in enumerate(predictions)}
    for m in motions:
        label = m["frozen_id"]
        left, right = ids[m["start"]], ids[m["end"]]
        hits = [p for p in predictions[left:right] if p["stable"]]
        if not label:
            category = "unverified"
        elif label not in known:
            category = "not_trained"
        elif not hits:
            category = "silent"
        elif hits[0]["stable"] == label:
            category = "first_correct"
        else:
            category = "first_wrong"
        correct = next((p for p in hits if p["stable"] == label), None)
        carried = bool(hits and hits[0]["frame"] == m["start"] and left and
                       predictions[left-1]["segment"] == hits[0]["segment"] and
                       predictions[left-1]["stable"] == hits[0]["stable"])
        for p in predictions[left:right]:
            tags[p["frame"]] = label
        evidence = m["evidence"]["changes"]
        # This is the gap to a later state change, never a verified hit frame.
        observed_ms = None
        if correct and evidence:
            observed_ms = round((evidence[0]["start_ns"] - correct["source_ns"])/MS, 3)
        details.append(dict(start=m["start"], end=m["end"], teacher_id=label, result=category,
                            carried_from_previous_frame=carried,
                            first_id=hits[0]["stable"] if hits else None,
                            first_stable_frame=hits[0]["frame"] if hits else None,
                            first_correct_frame=correct["frame"] if correct else None,
                            first_change_minus_correct_ms=observed_ms))
    def count(category):
        return sum(r["result"] == category for r in details)
    eligible = [r for r in details if r["result"] not in ("unverified","not_trained")]
    changes = [r["first_change_minus_correct_ms"] for r in eligible
               if r["first_change_minus_correct_ms"] is not None]
    stable = [p for p in predictions if p["stable"]]
    tested = [p for p in stable if tags.get(p["frame"]) in known]
    # Does waiting for an ID suppress a generic defense? Count only actual
    # press requests accepted by the active backend, with no look-ahead.
    presses = [t for t in trials if t["status"] in ("sent", "simulated")]
    unidentified = [t for t in presses if not predictions[ids[t["frame"]]]["stable"]]
    return dict(frames=len(predictions), trained_ids=len(known), classifiable=len(eligible),
                presses=len(presses), presses_without_stable_id=len(unidentified),
                without_id_then_state_change=sum(bool(t["observations"]) for t in unidentified),
                first_correct=count("first_correct"), first_wrong=count("first_wrong"),
                silent=count("silent"), not_trained=count("not_trained"),
                carried_correct=sum(r["result"]=="first_correct" and r["carried_from_previous_frame"]
                                    for r in eligible),
                carried_wrong=sum(r["result"]=="first_wrong" and r["carried_from_previous_frame"]
                                  for r in eligible),
                any_correct=sum(r["first_correct_frame"] is not None for r in eligible),
                no_teacher_id=count("unverified"),
                named_without_teacher_id=sum(r["result"]=="unverified" and r["first_id"] is not None
                                             for r in details),
                stable_frames=len(stable), stable_frames_on_known=len(tested),
                agreeing_frames=sum(tags[p["frame"]] == p["stable"] for p in tested),
                comparable_changes=len(changes), before_change=sum(t>0 for t in changes),
                changes_in_classifiable=sum(m["frozen_id"] in known and bool(m["evidence"]["changes"])
                                            for m in motions),
                min_score=MIN_SCORE, min_margin=MIN_MARGIN, recognition_only_ms=timing,
                verified_contact_frames=0, segments=details)

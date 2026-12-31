"""Use a stable action group to select an ordinary response in this encounter."""
from collections import deque
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path

import numpy as np

from .arena import TARGET
from .encounters import same_boss
from .exploration_policy import OPENING, calm_weights
from .guard_control import FRAME_LIMIT, MS
from .action_group_features import current_row
from .motion_student import CausalWindow, MIN_MARGIN, MIN_SCORE, MotionStudent
from .recording import connected, identity


GROUP_VERSION = "ordinary-swing-3"
MODEL_FILE = "choice-student.npz"
PHASE_FILE = "choice-phases.npz"
SNAPSHOT_FILE = "choice-groups.json"
BASE_MODEL_FILE = "choice-base-student.npz"
BASE_PHASE_FILE = "choice-base-phases.npz"
CONTEXTS = ("near", "pressure", "after_deflect", "after_mikiri")
MAX_AGE_MS = 80
# Interleave comparisons without overriding guard or changing cooldowns.
# Less disruption immediately after a deflection than during pursuit.
PROBE = dict(near=.12, pressure=.15, after_deflect=.08, after_mikiri=.12)


def _classify(model, inputs):
    """Evaluate a short stack of existing CausalWindow vectors in one tree walk."""
    ids = np.tile(model.roots, (len(inputs), 1))
    while True:
        split = model.features[ids]
        rows, cols = np.nonzero(split >= 0)
        if not len(rows):
            break
        nodes = ids[rows, cols]
        ids[rows, cols] = np.where(inputs[rows, split[rows, cols]] <= model.thresholds[nodes],
                                   model.left[nodes], model.right[nodes])
    return model.leaves[model.left[ids]].mean(axis=1)


class MotionCue:
    """Keep only raw causal windows. Run the forest only at a legal choice."""
    def __init__(self, model, labels=None, *, target=TARGET, phases=None, stage_labels=None, transitions=None):
        self.target = target
        self.model = model
        self.labels = labels
        self.phases = phases
        self.stage_labels = stage_labels
        self.transitions = transitions or {}
        self.foundation = None
        self.reset()

    def reset(self):
        self.window = CausalWindow()
        self.recent = deque(maxlen=10)
        self.auth = None

    def push(self, frame, guard, row, *, image, recent, sample=None):
        now = frame["source_ns"]
        if (guard.get("result") == "blocked" or not same_boss(self.target,frame["target_id"])
                or frame.get("duplicate_image") or not row or not row.get("visual")
                or row["frame"] != frame["frame"] or row["source_ns"] != now):
            self.reset()
            return
        if (self.auth != guard.get("authorization") or not connected(self.window.previous, frame)
                or not 0 < now-self.window.previous["source_ns"] < FRAME_LIMIT):
            self.reset()
        self.auth = guard.get("authorization")
        world = row.get("world")
        if world is not None and (world["sample_ns"] != guard.get("position_sample_ns")
                                  or not frame["track_start_ns"] <= world["sample_ns"]
                                  <= min(now, frame["capture_start_ns"])):
            self.reset()
            return
        x = current_row(frame, image, row, recent) if sample is None else sample
        if x is None or row["visual"]["lock"] is None:
            self.reset()
            return
        features, linked = self.window.step(frame, x, True)
        if not linked:
            self.recent.clear()
        self.recent.append((frame["frame"], now, features, world is not None))
        while len(self.recent) > 2 and now-self.recent[1][1] > MAX_AGE_MS*MS:
            self.recent.popleft()

    def display_sample(self, frame, authorization):
        """Copy only the raw row already accepted by this frame's live student."""
        last = self.window.previous
        if (last is None or self.auth != authorization or not self.window.history
                or last["frame"] != frame["frame"] or identity(last) != identity(frame)
                or last["source_ns"] != frame["source_ns"]):
            return None
        stamp, sample = self.window.history[-1]
        return sample.tobytes() if stamp == frame["source_ns"] else None

    def recognize(self):
        if len(self.recent) < 2 or not self.recent[-1][3]:
            return None
        inputs = np.stack([item[2] for item in self.recent])
        answer = self._recognize(inputs)
        if answer is None and self.foundation is not None:
            # Both classifiers see the very same causal windows. Never combine
            # phase and group votes from different catalogs.
            self.foundation.recent = self.recent
            answer = self.foundation._recognize(inputs)
        return answer

    def _recognize(self, inputs):
        group = self._vote(inputs, self.model, self.labels)
        if self.phases is None:
            return group
        phase = self._vote(inputs, self.phases, None)
        return combine_votes(group, phase, self.stage_labels, self.transitions)

    def _vote(self, inputs, model, labels):
        window = self.recent
        votes = _classify(model,inputs)
        # A newer conflicting candidate invalidates a carried label. A missing
        # candidate may bridge a short occlusion, never a loss of control/lock.
        last = None
        for i in range(len(votes)-1, -1, -1):
            v = votes[i]
            j = int(np.argmax(v))
            label = int(model.classes[j])
            score = float(v[j])
            margin = score-float(np.partition(v, -2)[-2])
            if not label or score < MIN_SCORE or margin < MIN_MARGIN:
                continue
            if last is not None:
                if last[0] != label:
                    return None
                if last[1] == i+1:
                    earlier, end = window[i], window[i+1]
                    if self.recent[-1][1]-end[1] > MAX_AGE_MS*MS:
                        return None
                    key = f"{label:03d}"
                    # Compare two raw votes first. A later merger must not
                    # turn two different guesses into a stable observation.
                    return dict(label=labels[key] if labels is not None else key,
                                first_frame=earlier[0], frame=end[0],
                                source_ns=end[1], score=round(min(last[2], score), 5),
                                margin=round(min(last[3], margin), 5))
            last = (label, i, score, margin)
        return None


def combine_votes(group, phase, stage_labels, transitions=None):
    """Use the identical abstention and fallback rules on live and replay votes."""
    if phase is None:
        return group
    key = phase["label"]
    parent = stage_labels[key]
    if group is None:
        # Require stronger support when there is no group vote.
        if phase["score"] < MIN_SCORE+.10:
            return None
        group = dict(phase, label=parent, via_phase=True)
    elif group["label"] != parent:
        return None
    cue = dict(group, phase=int(key), phase_frame=phase["frame"],
               phase_first=phase["first_frame"], phase_source_ns=phase["source_ns"],
               phase_score=phase["score"], phase_margin=phase["margin"])
    if transitions and key in transitions:
        cue["transitions"] = transitions[key]
    return cue


def valid_id(label):
    return (isinstance(label, str) and label.isascii() and label.isdecimal()
            and ((len(label) == 3 and label != "000") or (len(label) > 3 and label[0] != "0")))


def group_id(label):
    return isinstance(label, str) and label.startswith(("A", "B")) and valid_id(label[1:])


def open_model(path, digest, run_id, *, labels, target=TARGET, stages=None, phase_path=None):
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("普通动作识别权重与开场快照不一致。")
    model = MotionStudent(path)
    if run_id in model.meta["runs"]:
        raise ValueError("不能把参与训练的录像当成独立对战。")
    catalog = model.meta.get("catalog", "")
    if (not catalog.startswith("actions/groups/") or not isinstance(labels,dict)
            or set(labels) != {f"{int(k):03d}" for k in model.classes if k}
            or not all(group_id(v) for v in labels.values())):
        raise ValueError("普通动作分组映射与开场学生不一致。")
    if stages is None:
        return MotionCue(model, labels, target=target)
    phase_path = Path(phase_path) if phase_path is not None else path.with_name(PHASE_FILE)
    if sha256(phase_path.read_bytes()).hexdigest() != stages["model"]:
        raise ValueError("阶段识别权重与开场快照不一致。")
    phases = MotionStudent(phase_path)
    stage_labels = stages["labels"]
    if (phases.meta["runs"] != model.meta["runs"] or run_id in phases.meta["runs"]
            or not phases.meta["catalog"].startswith("actions/phases/")
            or phases.meta["catalog"] != stages["catalog"]
            or not isinstance(stage_labels,dict)
            or set(stage_labels) != {f"{int(k):03d}" for k in phases.classes if k}
            or set(stage_labels.values()) != set(labels.values())
            or not set(stages["transitions"]).issubset(stage_labels)):
        raise ValueError("普通动作和阶段识别器的来源或编号无法对应。")
    cue = MotionCue(model, labels, target=target, phases=phases,
                    stage_labels=stage_labels, transitions=stages["transitions"])
    if "foundation" in stages:
        base = stages["foundation"]
        if (not all(s.startswith("A") for s in labels.values())
                or not all(s.startswith("B") for s in base["labels"].values())
                or "foundation" in base["stages"]):
            raise ValueError("封版与个人动作编号不能混用。")
        cue.foundation = open_model(path.with_name(BASE_MODEL_FILE), base["model"], run_id,
                                    labels=base["labels"], stages=base["stages"], target=target,
                                    phase_path=path.with_name(BASE_PHASE_FILE))
        if set(model.meta["runs"]).intersection(cue.foundation.model.meta["runs"]):
            raise ValueError("两层学生的训练来源重复。")
    return cue


def blank(context):
    return {k:[0, 0.] for k in OPENING[context]}


def group_support(book):
    """Count distinct observed responses, independent of any prior or forecast."""
    samples = [tuple(n for n, total in stats.values() if n)
               for by_id in (book or {}).values() for label, stats in by_id.items()
               if group_id(label) and any(n for n, total in stats.values())]
    return dict(pairs=len(samples), outcomes=sum(map(sum, samples)),
                single_outcome=sum(sum(counts) == 1 for counts in samples),
                comparable=sum(len(counts) >= 2 for counts in samples),
                repeated=sum(sum(n >= 2 for n in counts) >= 2 for counts in samples))


def record(book, row, *, zero=False, adjustment=None):
    """Each approved choice contributes exactly one count, including a late correction."""
    info = row["strategy"]
    context = row["context"]
    label = info["cue"]["label"]
    if (context not in CONTEXTS or not (valid_id(label) or group_id(label))
            or row["action"] not in OPENING[context]):
        raise ValueError("普通动作编号或场景无效。")
    pair = book.setdefault(context, {}).setdefault(label, blank(context))[row["action"]]
    if adjustment is None:
        pair[0] += 1
    elif pair[0] <= 0:
        raise ValueError("尚未计分的决策不能追加评分。")
    if not zero:
        pair[1] = round(pair[1] + (row["reward"] if adjustment is None else adjustment), 6)


def _group_distribution(base, context, stats, compare):
    """Start with a bounded exploration budget, then move mass by relative return.

    Two neutral trials shrink sparse returns. The same evidence fraction
    limits the transferable mass to one third on the very first observation.
    Equal returns never change the distribution on account of reward alone.
    """
    n = {a:pair[0] for a,pair in stats.items()}
    low, high = min(n.values()), max(n.values())
    odds = dict(base)
    mode = "local"
    if compare and low < 3 and high > low:
        budget = PROBE[context] * (3 - low) / 3
        rare = [a for a in odds if n[a] == low]
        odds = {a:(1-budget)*p + (budget/len(rare) if a in rare else 0.)
                for a,p in odds.items()}
        mode = "compare"
    value = {a:total/(count+2.) for a,(count,total) in stats.items()}
    best = max(value.values())
    trials = sum(n.values())
    confidence = trials/(trials+2.)
    policy = dict(odds)
    for a, initial in odds.items():
        if value[a] == best:
            continue
        # Transfer only from the original allocation, not from mass received
        # above. Better supported actions share the transfer by advantage.
        transfer = max(0., initial-.015) * min(confidence, 1.-exp(-2.*(best-value[a])))
        gaps = {b:v-value[a] for b,v in value.items() if v > value[a]}
        denominator = sum(gaps.values())
        policy[a] -= transfer
        for b, gap in gaps.items():
            policy[b] += transfer * gap / denominator
    return policy, mode


def distribution(base, context, stats, *, named, compare=True, grouped=False):
    """Keep the aggressive prior, but compare under-sampled actions in repeated situations."""
    names = tuple(OPENING[context])
    if stats.keys() != base.keys() or any(
            type(n) is not int or n < 0 or not isfinite(s) or abs(s) > n+1e-7
            for n, s in stats.values()):
        raise ValueError("普通招式的操作次数或得分无效。")
    counts = {a:stats[a][0] for a in names}
    low, high = min(counts.values()), max(counts.values())
    if not high:
        return dict(base), "opening"
    if named and grouped:
        return _group_distribution(base, context, stats, compare)
    if named:
        # Gradually discount the hand-set aggression only when alternatives
        # have actually been tested. One loss cannot remove an action.
        power = 1./(1.+.5*low)
        values = {a:base[a]**power * exp(4.*stats[a][1]/(2+counts[a])) for a in names}
        total = sum(values.values())
        policy = {a:.03+(1.-len(names)*.03)*values[a]/total for a in names}
    else:
        # Pooled returns are already in base. Never apply their rewards twice.
        policy = dict(base)
    mode = "local" if named else "pooled"
    if compare and low < 3 and high >= (1 if named else 3) and high > low:
        # A finite comparison budget. Stop adding mass after three valid
        # outcomes per action, even in long fights with many repeated attacks.
        probe = min(.30, PROBE[context]*(2 if named else 1))*(3-low)/3.
        rare = [a for a in names if counts[a] == low]
        policy = {a:(1.-probe)*policy[a] + (probe/len(rare) if a in rare else 0.)
                  for a in names}
        mode = "compare"
    return policy, mode


def record_stage(stages, row, adjustment=None):
    """Index the same physical trial by subphase, never as another group credit."""
    cue = row["strategy"]["cue"]
    phase = cue.get("phase")
    if phase is None:
        return
    if type(phase) is not int or phase < 1 or not group_id(cue["label"]):
        raise ValueError("普通动作的阶段编号无效。")
    context = row["context"]
    key = str(phase)
    bucket = stages.setdefault(context, {}).setdefault(cue["label"], {})
    pair = bucket.setdefault(key, blank(context))[row["action"]]
    if adjustment is None:
        pair[0] += 1
    elif not pair[0]:
        raise ValueError("阶段评分尚未开始。")
    pair[1] = round(pair[1] + (row["reward"] if adjustment is None else adjustment), 6)


def publish(weights, totals, book, stages=None):
    """Snapshot of action probabilities only. Never send outcome records to the actor."""
    rules = {}
    for context in CONTEXTS:
        # A reassigned sample is no longer a pooled return. It was still
        # tried, so it must not re-open the global exploration budget.
        pooled = totals[context]
        saved = book.get(context, {})
        if any(group_id(k) for k in saved):
            pooled = {a:[n + sum(s[a][0] for k,s in saved.items() if group_id(k)), total]
                      for a,(n,total) in pooled.items()}
        for calm in ((False, True) if context == "near" else (False,)):
            base = calm_weights(weights[context]) if calm else weights[context]
            table = {None:distribution(base, context, pooled, named=False)}
            for label, stats in saved.items():
                table[label] = distribution(base, context, stats, named=True, grouped=group_id(label))
                parts = (stages or {}).get(context,{}).get(label,{})
                if len(parts) < 2:
                    continue
                for stage, detail in parts.items():
                    # A phase may refine a response only with actual comparative
                    # experience. Blend two estimates from the same prior once.
                    if sum(n>0 for n,_ in detail.values()) < 2:
                        continue
                    n = sum(n for n,_ in detail.values())
                    local, _ = distribution(base,context,detail,named=True,grouped=True,compare=False)
                    scale = min(.4,n/(n+12.))
                    group, mode = table[label]
                    odds = {a:(1.-scale)*p + scale*local[a] for a,p in group.items()}
                    table[label,int(stage)] = odds, mode, scale
            rules[context, calm] = table
    return rules


def score_controls(base, context, initial, current):
    """Post-fight ablations. Leave all counts and the global opening unchanged."""
    initial = initial or blank(context)
    def test(scores):
        changed = {a:[n, round(scores(a,s),6)] for a,(n,s) in current.items()}
        return distribution(base, context, changed, named=True, grouped=True)[0]
    return dict(without_session=test(lambda a,s: initial[a][1]),
                without_history=test(lambda a,s: s-initial[a][1]),
                without_scores=test(lambda a,s: 0.),
                without_probe=distribution(base, context, current, named=True,
                                           grouped=True, compare=False)[0])


def decide(rules, context, calm, cue, digest):
    label = cue["label"] if cue else None
    table = rules[context, calm]
    stage = cue.get("phase") if cue else None
    if (label,stage) in table:
        odds, mode, scale = table[label,stage]
        return odds, dict(mode=mode,cue=cue,model=digest,phase_weight=scale)
    if label and label not in table:
        # An unseen ID inherits the pooled choice, with no local credit yet.
        odds, mode = table[None]
    else:
        odds, mode = table[label]
    return odds, dict(mode=mode, cue=cue, model=digest)

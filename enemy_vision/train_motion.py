"""Fit and verify the action-group recognizer for an opponent's reviewed history."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .motion_features import FEATURE_VERSION
from .motion_student import CausalWindow, CHANNELS, DELAYS_MS, INPUT_SIZE, MotionStudent, VERSION


def examples(frames, vectors, valid, intervals, *, resets=None):
    """Labels may be retrospective. Every input feature must be available by that frame."""
    window = CausalWindow()
    x, y = [], []
    i = 0
    for index,(f, row, ok) in enumerate(zip(frames, vectors, valid, strict=True)):
        if resets is not None and resets[index]:
            window = CausalWindow()
        sample, _ = window.step(f, row, ok)
        if sample is None:
            continue
        while i < len(intervals) and f["frame"] >= intervals[i]["end"]:
            i += 1
        label = 0
        if i < len(intervals) and intervals[i]["start"] <= f["frame"]:
            item = intervals[i]
            if item["segment"] != f["segment"] or item["run_id"] != f["run_id"]:
                raise ValueError("学生标签越过采集段。")
            label = item["label"]
        x.append(sample)
        y.append(label)
    return np.asarray(x, dtype=np.float32).reshape(-1, INPUT_SIZE), np.asarray(y, dtype=np.int32)


def feature_views():
    """Give every tree basic geometry and every appearance channel one whole lag trace.

    Repeating XYZ/visibility takes the place of oversampling the many adjacent
    color bins. A tree still considers only a random subset at each split.
    """
    columns = np.arange(INPUT_SIZE)
    channel = columns % CHANNELS
    shared = (channel < 17) | (channel >= CHANNELS-3)
    for group in range(8):
        yield columns[shared | ((channel-13) % 8 == group)]


def _export(blocks, destination, metadata):
    """Store probabilities only at leaves, with global indices for each tree."""
    roots, features, thresholds, left, right, leaves = [], [], [], [], [], []
    offset, first_leaf = 0, 0
    trees = ((tree, columns) for model, columns in blocks for tree in model.estimators_)
    for estimator, columns in trees:
        tree = estimator.tree_
        roots.append(offset)
        split = tree.feature.astype(np.int16)
        live = split >= 0
        split[live] = columns[split[live]]
        features.append(split)
        thresholds.append(tree.threshold)
        a, b = tree.children_left + offset, tree.children_right + offset
        terminal = tree.children_left < 0
        votes = tree.value[terminal, 0, :]
        votes = votes / votes.sum(axis=1, keepdims=True)
        a[terminal] = np.arange(len(votes)) + first_leaf
        b[terminal] = -1
        leaves.append(votes.astype(np.float32))
        left.append(a.astype(np.int32))
        right.append(b.astype(np.int32))
        first_leaf += len(votes)
        offset += len(a)
    with Path(destination).open("xb") as stream:
        np.savez_compressed(stream, roots=np.asarray(roots, dtype=np.int32), classes=blocks[0][0].classes_,
                            features=np.concatenate(features), thresholds=np.concatenate(thresholds),
                            left=np.concatenate(left), right=np.concatenate(right),
                            leaves=np.concatenate(leaves), meta=json.dumps(metadata, allow_nan=False))


def train(x, y, runs, fingerprint, destination):
    from sklearn.ensemble import ExtraTreesClassifier

    if not len(x) or len(x) != len(y) or np.unique(y).size < 2 or 0 not in y:
        raise ValueError("需要有编号的片段以及未编号画面。")
    if x.shape != (len(y), INPUT_SIZE):
        raise ValueError("学生需要完整的时序特征。")
    blocks = []
    subset = x[::max(1,len(x)//64)]
    expected = []
    for i, columns in enumerate(feature_views()):
        model = ExtraTreesClassifier(n_estimators=8, max_depth=18, min_samples_leaf=3,
                                     class_weight="balanced", random_state=73+7919*i,
                                     n_jobs=4 if len(x)>5000 else 1)
        model.fit(x[:,columns],y)
        blocks.append((model,columns))
        expected.append(model.predict_proba(subset[:,columns]))
    meta = dict(version=VERSION, feature_version=FEATURE_VERSION, channels=CHANNELS, delays_ms=DELAYS_MS,
                runs=runs, catalog=fingerprint, trees=sum(len(m.estimators_) for m,_ in blocks),
                feature_views="shared-geometry-8", frames=len(x),
                frames_per_label={str(k):int(v) for k,v in Counter(y.tolist()).items()})
    _export(blocks, destination, meta)
    student = MotionStudent(destination)
    tested = np.asarray([student.predict(row) for row in subset])
    if not np.allclose(tested, np.mean(expected,axis=0), atol=2e-6):
        raise ValueError("导出的学生与训练模型概率不一致。")
    return meta

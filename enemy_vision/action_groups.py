"""Unsupervised teacher grouping. No outcomes, student decisions or old labels.

Four independently observed examples remain fixed for each recurring phase.
Separate phases can share an action number only with repeated timing evidence.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .action_group_features import RADIUS, SHAPE

SUPPORT = 4
MATCH = .565
MARGIN = .04
ORDER = .075
WEAK = .625
CORE = .48
DIAMETER = .62
MIN_GAP = 1_200_000_000
SPAN = 10
SHIFT = 6
# A limit on unresolved evidence searched at once, not on the ID space.
PENDING_LIMIT = 1024


def reverse(x):
    rev = x[:, ::-1].copy()
    rev[:, :, 5:7] *= -1  # signed enemy velocity, not speed or blade orientation
    return rev


def _part(x, offset):
    center = RADIUS + offset
    clip = x[:, center-SPAN:center+SPAN+1]
    weight = np.sqrt(1 - .75*(np.arange(-SPAN, SPAN+1)/SPAN)**2).astype(np.float32)
    signal = (clip*weight[None, :, None]).reshape(len(x), -1)
    delta = (clip[:, 2:, :12]-clip[:, :-2, :12]).reshape(len(x), -1)
    return np.hstack((signal, delta*.25))/np.linalg.norm(weight)


def _smooth_trace(x):
    """Suppress one-sample jitter within a single normalized swing only."""
    padded = np.pad(x, ((0,0),(1,1),(0,0)), mode="edge")
    return .5*x + .25*padded[:,:-2] + .25*padded[:,2:]


def distances(x, y):
    """Match normalized approach and recovery, allowing small passage offsets."""
    if x.shape[1:] != SHAPE or y.shape[1:] != SHAPE:
        raise ValueError("分组样例的时间窗口或特征维度不符。")
    best = np.full((len(x), len(y)), np.inf, np.float32)
    if not best.size:
        return best
    x, y = _smooth_trace(x), _smooth_trace(y)
    for k in range(-SHIFT, SHIFT+1):
        # For odd shifts there are two centers half a sample apart. Trying
        # both makes the distance invariant to reversing both observations.
        for start in range((-k)//2, -(k//2)+1):
            a = _part(x, start)
            b = _part(y, start+k)
            squared = (np.sum(a*a, axis=1)[:, None] + np.sum(b*b, axis=1)[None, :] - 2*(a @ b.T))
            candidate = np.sqrt(np.maximum(0., squared)) + .006*abs(k)
            np.minimum(best, candidate, out=best)
    return best


def scores(x, bank):
    """One optimistic comparison cannot outweigh two unrelated founders."""
    d = distances(x, bank.reshape(-1, *SHAPE)).reshape(len(x), len(bank), SUPPORT)
    d.sort(axis=2)
    return .40*d[:, :, 0] + .35*d[:, :, 1] + .25*d[:, :, 2]


def _pick(normal, opposite, labels):
    if not len(labels):
        return np.zeros(len(normal), dtype=int), np.full(len(normal), np.inf)
    best = normal.argmin(axis=1)
    score = normal[np.arange(len(normal)), best]
    ok = (score <= MATCH) & (score+ORDER < opposite.min(axis=1))
    if len(labels) > 1:
        ok &= np.partition(normal, 1, axis=1)[:, 1] >= score + MARGIN
    return np.where(ok, labels[best], 0), score


def recognize(windows, known, *, controls=True):
    """Read only the opening snapshot. Always measure direction in both senses."""
    labels = np.array(list(known), dtype=int)
    if not len(windows) or not known:
        zeros = np.zeros(len(windows), dtype=int)
        return zeros, zeros.copy(), np.full(len(windows), np.inf)
    bank = np.stack(list(known.values()))
    pos = scores(windows, bank)
    neg = scores(reverse(windows), bank)
    ids, values = _pick(pos, neg, labels)
    back = _pick(neg, pos, labels)[0] if controls else np.zeros_like(ids)
    return ids, back, values


def _founders(d, opposite, previous, info):
    """Pick a compact neighborhood. A bridge between clusters is insufficient."""
    runs = np.array([item["run_id"] for item in info])
    peaks = np.array([item["peak_ns"] for item in info], dtype=np.int64)
    independent = (runs[:, None] != runs) | (np.abs(peaks[:, None]-peaks) >= MIN_GAP)
    # A weak match normally stays undecided. A distinct, unusually tight set of
    # four can overcome it if every member is separated from its old alternative.
    clear = previous >= WEAK
    compact = np.minimum(.36, np.minimum(previous[:, None], previous)-.15)
    allowed = np.where(clear[:, None] & clear, DIAMETER, compact)
    ordered = d+.04 < np.minimum(opposite, opposite.T)
    compatible = (d <= allowed) & ordered & independent
    near = compatible & (d <= CORE)
    merit = np.sum(near*(.12+CORE-d), axis=1)
    for lead in np.argsort(-merit, kind="stable"):
        if np.sum(near[lead]) < SUPPORT-1:
            continue
        chosen = [int(lead)]
        for j in np.argsort(d[lead], kind="stable"):
            if not near[lead, j] or not compatible[j, chosen].all():
                continue
            batch = chosen + [int(j)]
            if len(batch) == SUPPORT:
                if len({(info[i]["run_id"], info[i]["episode"]) for i in batch}) >= 2:
                    return batch
            else:
                chosen = batch
    return None


@dataclass
class Learned:
    labels: np.ndarray
    seeds: list


def learn(windows, info, known, next_stage):
    """One target at a time. Discover only after recording the frozen decisions."""
    if len(windows) != len(info) or len({i["target_id"] for i in info}) > 1:
        raise ValueError("不同敌人不能共用一批动作样例。")
    if not len(windows):
        return Learned(np.zeros(0, dtype=int), [])
    labels = np.array(list(known), dtype=int)
    bank = np.asarray(list(known.values()), np.float32).reshape(-1, SUPPORT, *SHAPE)
    normal = scores(windows, bank)
    opposite = scores(reverse(windows), bank)
    assigned, previous = _pick(normal, opposite, labels)
    todo = np.flatnonzero(assigned == 0)
    seeds = []
    if len(todo) >= SUPPORT:
        x = windows[todo]
        direct = distances(x, x)
        backward = distances(reverse(x), x)
    while len(todo) >= SUPPORT:
        chosen = _founders(direct, backward, previous[todo], [info[i] for i in todo])
        if chosen is None:
            break
        examples = todo[chosen]
        new = next_stage + len(seeds)
        seeds.append((new, examples))
        labels = np.append(labels, new)
        # Reuse the pairwise matrix for a new template. Previously recognized
        # samples retain their number even if a later template is similar.
        def add(matrix, pairwise):
            sorted_d = np.sort(pairwise[:, chosen], axis=1)
            column = np.zeros(len(windows), np.float32)
            column[todo] = .4*sorted_d[:, 0] + .35*sorted_d[:, 1] + .25*sorted_d[:, 2]
            return np.column_stack((matrix, column))
        normal = add(normal, direct)
        opposite = add(opposite, backward)
        assigned[todo], previous[todo] = _pick(normal[todo], opposite[todo], labels)
        assigned[examples] = new
        keep = assigned[todo] == 0
        todo = todo[keep]
        direct = direct[np.ix_(keep, keep)]
        backward = backward[np.ix_(keep, keep)]
    return Learned(assigned, seeds)


def _chain(row):
    return (row["run_id"], row["episode"], row["segment"], row["target_id"], row["block"])


def _passage(row):
    return row.get("swing",{}).get("passage_ns",row["peak_ns"])


def _links(history):
    """Require consistent order, delay and two-sided frequency in separate rounds."""
    counts = Counter(stage for _, stage in history)
    pairs = defaultdict(list)
    for i, (first, a) in enumerate(history):
        for j in range(i+1, len(history)):
            second, b = history[j]
            elapsed = (_passage(second) - _passage(first))/1e6
            if _chain(first) != _chain(second) or elapsed > 4000:
                break
            if a != b and elapsed > 0:
                pairs[a, b].append((elapsed, i, j))
    links = []
    for (a, b), occurrences in pairs.items():
        if len(occurrences) < 3:
            continue
        offsets = np.sort([r[0] for r in occurrences])
        density = np.searchsorted(offsets, offsets+180, side="right") - np.searchsorted(offsets, offsets-180)
        center = offsets[density.argmax()]
        delay = np.median(offsets[np.abs(offsets-center) <= 180])
        hits = [r for r in occurrences if abs(r[0]-delay) <= 180]
        # Count one-to-one pairs. Three shots in the same burst cannot
        # establish a reliable transition from a single preceding wind-up.
        used, other, rounds = set(), set(), set()
        for _, i, j in sorted(hits, key=lambda r:abs(r[0]-delay)):
            if i not in used and j not in other:
                used.add(i)
                other.add(j)
                rounds.add(_chain(history[i][0])[:2])
        n = len(used)
        if (n >= 3 and len(rounds) >= 2 and n >= .72*min(counts[a], counts[b])
                and n >= .50*max(counts[a], counts[b])):
            links.append(dict(left=a, right=b, delay_ms=round(float(delay)), support=n,
                              left_total=counts[a], right_total=counts[b]))
    return sorted(links, key=lambda e: -e["support"]**2.4 / (e["left_total"]*e["right_total"]))


def combine(history, previous, next_action):
    """Assign stable action IDs. Preserve pre-existing groups, retire aliases only."""
    links = _links(history)
    edges = {(r["left"], r["right"]):r["delay_ms"] for r in links}
    groups = defaultdict(set)
    for stage, label in previous.items():
        groups[label or -stage].add(stage)
    owner = {stage:key for key, members in groups.items() for stage in members}
    for edge in links:
        a, b = owner[edge["left"]], owner[edge["right"]]
        if a == b:
            continue
        # Complete linkage prevents A->B and B->C from inductively joining A
        # with an unrelated C. Mutually reversed orders remain separate.
        proposed = groups[a] | groups[b]
        if not all(((i, j) in edges) != ((j, i) in edges)
                   for i, j in combinations(sorted(proposed), 2)):
            continue
        # Require a consistent timeline, including cycles involving three phases.
        first = min(proposed)
        pos = {i:edges.get((first, i), -edges.get((i, first), 0)) for i in proposed}
        if any(abs(pos[j]-pos[i]-delay) > 180 for (i, j), delay in edges.items()
               if i in proposed and j in proposed):
            continue
        groups[a] = proposed
        del groups[b]
        for stage in proposed:
            owner[stage] = a
    mapping, retired = {}, {}
    for group in sorted(groups.values(), key=min):
        old = sorted({previous[i] for i in group if previous[i]})
        if old:
            action = old[0]
            retired.update({i:action for i in old[1:]})
        else:
            action = next_action
            next_action += 1
        mapping.update({i:action for i in group})
    return mapping, retired, links


def intervals(rows, links):
    """Retrospective [start, end) spans, never used to fill recognition counts.

    Join only consecutive observations with the learned order and delay. A
    repeated strike with the same phase is a separate occurrence. Keep the
    original subintervals even when two movements form one sequence.
    """
    delays = {(x["left"], x["right"]):x["delay_ms"] for x in links}
    spans = []
    prior = None
    for row in rows:
        info = row["action"]
        stage = info["phase_after"]
        action = info["action_after"]
        if not action:
            prior = None
            continue
        part = dict(start=row["start"], peak=row["peak"], end=row["end"], phase=stage,
                    action_before=info["action_before"])
        if row.get("swing"):
            part["swing"] = dict(row["swing"])
        carry = False
        if prior:
            last = prior["action"]
            delay = delays.get((last["phase_after"], stage))
            elapsed = (_passage(row) - _passage(prior))/1e6
            carry = (action == last["action_after"] and info["block"] == last["block"]
                     and all(row[k] == prior[k] for k in ("run_id", "segment", "episode", "target_id"))
                     and delay is not None and abs(elapsed-delay) <= 180
                     and stage not in {p["phase"] for p in spans[-1]["parts"]})
        if carry:
            spans[-1].update(end=row["end"], end_ns=row["end_ns"])
            spans[-1]["parts"].append(part)
        else:
            spans.append(dict(run_id=row["run_id"], segment=row["segment"], episode=row["episode"],
                              target_id=row["target_id"], action=action, start=row["start"], end=row["end"],
                              start_ns=row["start_ns"], end_ns=row["end_ns"], parts=[part]))
        prior = row
    return spans

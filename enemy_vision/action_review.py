"""Post-hoc inventory. Never read this module's output when fitting an action."""
from collections import defaultdict
from itertools import combinations
import json


def inventory(examples, links=None):
    """Count rounds separately from sessions and individual state changes.

    A successful evasion may cause no change. Conversely, a coincident change
    can come from another strike. These counters cannot define attack labels.
    """
    groups = defaultdict(list)
    for name, phase, uid, episode, changes in examples:
        if name:
            groups[name].append((phase, uid, episode, changes))
    edges = {(e["left"], e["right"]) for e in links or ()}
    profiles = {}
    for name, hits in sorted(groups.items()):
        phases = sorted({p for p, _, _, _ in hits})
        supported = None if links is None else all(
            ((a, b) in edges) != ((b, a) in edges) for a, b in combinations(phases, 2))
        profiles[name] = dict(
            parts=len(hits), phases=phases, runs=len({uid for _, uid, _, _ in hits}),
            rounds=len({(uid, ep) for _, uid, ep, _ in hits}),
            changes=sum(changes for _, _, _, changes in hits),
            changed_rounds=len({(uid, ep) for _, uid, ep, n in hits if n}),
            pair_support=supported)
    return dict(profiles=profiles,
                no_change=sum(x["changed_rounds"] == 0 for x in profiles.values()),
                once=sum(x["changed_rounds"] == 1 for x in profiles.values()),
                repeated=sum(x["changed_rounds"] >= 2 for x in profiles.values()),
                review=[name for name, x in profiles.items() if x["pair_support"] is False])


def from_attached(db, groups):
    """Read finalized assignments only. Frozen visits cannot update this view."""
    def stream():
        for p, uid, raw, evidence in db.execute("""
                SELECT s.phase, s.uid, s.info, m.evidence FROM acts.samples s
                JOIN main.motions m ON m.run_id = s.uid AND m.start = s.start
                WHERE s.phase IS NOT NULL ORDER BY s.serial"""):
            changes = json.loads(evidence).get("changes", [])
            yield (groups["phase_actions"][str(p)], p, uid, json.loads(raw)["episode"], len(changes))
    return inventory(stream(), None if groups["frozen"] else groups["links"])

"""Geometry summaries of earlier verified fights. No models, health or inputs at decision time."""
from contextlib import closing
import json
from math import cos, hypot, isfinite, sin, tau
import sqlite3

from . import encounters
from .position_pairs import TOLERANCE_NS
from .recording import identity

VERSION = "arena-trace-3"
# Policy selection belongs to the opening plan, never to a stored footprint.
RECOVERY = "stalled-angle-1"
# Lower support planes of the visited area. Large unvisited recesses can lie on
# either side of this envelope. It must never be used as a collision mesh.
DIRECTIONS = tuple((cos(i*tau/32),sin(i*tau/32)) for i in range(32))
ROOFTOP = {"owl","emma","isshin_ashina","inner_genichiro"}


def supported(boss):
    return boss != encounters.DEFAULT and encounters.BY_KEY[boss].kind not in ("puzzle","dragon")


def _span(bounds):
    return [-round(bounds[i]+bounds[i+16],4) for i in range(16)]


def fit(boss,uid,frames,states,guards,*,trace=None):
    """Post-fight. Use exactly the position each authorized camera frame used."""
    if not supported(boss):
        return None
    return summarize(boss,uid,frames,states,guards,trace=trace)


def summarize(boss,uid,frames,states,guards,*,trace=None):
    """Summarize matched tracks only. This can also measure a held-out calibrated arena."""
    lower = [float("inf")]*len(DIRECTIONS)
    rounds = {}
    low,high,count = float("inf"),-float("inf"),0
    samples = iter(states)
    p = next(samples,None)
    last = None
    for f,g in zip(frames,guards,strict=True):
        if (f["run_id"]!=uid or g["run_id"]!=uid or f["frame"]!=g["frame"]
                or f["target_id"] not in encounters.TARGETS[boss] or g["source_ns"]!=f["source_ns"]
                or f["segment"]!=g["segment"]):
            raise ValueError("场地记录混入其他场次、对手或不同步的决策。")
        stamp = g.get("position_sample_ns")
        if (stamp is None or g["kind"]!="decision" or g["result"]=="blocked" or not g.get("armed")
                or f.get("duplicate_image")):
            if trace is not None and (not g.get("armed") or g["result"]=="blocked"):
                trace.interrupt()
            continue
        while p and p["sample_ns"] < stamp:
            p = next(samples,None)
        if (not p or identity(p)!=identity(f) or p["sample_ns"]!=stamp or p["sample_end_ns"]!=stamp
                or not 0 <= min(f["capture_start_ns"],f["source_ns"])-stamp <= TOLERANCE_NS
                or p["coordinate_status"]!="valid" or not f["track_start_ns"]<=p["sample_start_ns"]<=stamp):
            raise ValueError("场地归纳缺少该帧之前已确认的同段坐标。")
        if last is not None and stamp-last < 60_000_000:
            continue
        x,y,z = p["wolf_xyz"]
        a,b,c = p["enemy_xyz"]
        if not all(map(isfinite,(x,y,z,a,b,c))) or abs(y-b)>3 or not .35<=hypot(a-x,c-z)<=35:
            continue
        if trace is not None:
            trace.observe(f,g,stamp,x,y,z,hypot(a-x,c-z))
        low,high = min(low,y),max(high,y)
        wolf = rounds.get(f["episode"])
        if wolf is None:
            wolf = rounds[f["episode"]] = [float("inf")]*len(DIRECTIONS)
        for i,(dx,dz) in enumerate(DIRECTIONS):
            wolf[i] = min(wolf[i],dx*x+dz*z)
            lower[i] = min(lower[i],wolf[i],dx*a+dz*c)
        count += 1
        last = stamp
    if count < 60 or high-low>16 or max(_span(lower))>175:
        return None
    wolf,repeat = two_visits(rounds.values())
    return dict(version=VERSION,boss=boss,map_id=encounters.BY_KEY[boss].map_id,uid=uid,
                samples=count,bounds=[round(x,4) for x in lower],wolf_bounds=[round(x,4) for x in wolf],
                repeat_bounds=[round(x,4) for x in repeat],
                floor=[round(low,3),round(high,3)])


def two_visits(rounds):
    """Two closest visits per plane, from distinct episodes. A long stall counts once.

    The nearest two visits across fights can be reconstructed from the nearest
    two in each fight without retaining any timestamps or raw coordinates.
    """
    columns = [sorted(values) for values in zip(*(row for row in rounds if row),strict=True)]
    if not columns:
        return [],[]
    return [col[0] for col in columns],([col[1] for col in columns] if len(columns[0])>1 else [])


def _shape(item,minimum):
    b,h = item.get("bounds"),item.get("floor")
    wolf = item.get("wolf_bounds")
    repeat = item.get("repeat_bounds")
    return (isinstance(b,list) and len(b)==len(DIRECTIONS) and isinstance(h,list) and len(h)==2
            and isinstance(wolf,list) and len(wolf)==len(b)
            and isinstance(repeat,list) and (len(repeat)==len(b) or not repeat and minimum==0)
            and all(type(x) in (int,float) and abs(x)<1e5 and isfinite(x) for x in b+wolf+h+repeat)
            and all(r>=w for r,w in zip(repeat,wolf))
            and all(w>=a for w,a in zip(wolf,b)) and min(_span(wolf))>=-.0001
            and 0<=h[1]-h[0]<=16 and min(_span(b))>=minimum and max(_span(b))<=175)


def _valid(item,boss,uid):
    return (isinstance(item,dict) and isinstance(uid,str) and bool(uid)
            and item.get("uid")==uid and item.get("version")==VERSION
            and item.get("boss")==boss and item.get("map_id")==encounters.BY_KEY[boss].map_id
            and type(item.get("samples")) is int and item["samples"]>=60 and _shape(item,0))


def valid_plan(plan):
    if not isinstance(plan,dict):
        return False
    boss,sources = plan.get("boss"),plan.get("sources")
    return (isinstance(boss,str) and boss in encounters.NAMES and supported(boss)
            and plan.get("version")==VERSION and plan.get("map_id")==encounters.BY_KEY[boss].map_id
            and plan.get("roof") is (boss in ROOFTOP)
            and ("collect_local" not in plan or (plan["collect_local"] is True
                                                 and not sources and not plan["roof"]))
            and ("recovery" not in plan or (plan["recovery"]==RECOVERY
                                            and bool(sources) and not plan["roof"]))
            and isinstance(sources,list) and all(isinstance(s,str) and s for s in sources)
            and len(set(sources))==len(sources)
            and (_shape(plan,8) if sources else all(plan.get(k)==[] for k in
                                                      ("bounds","wolf_bounds","repeat_bounds","floor")))
            and ("local" not in plan or _valid_local(plan)))


def _valid_local(plan):
    from .arena_local import valid
    return bool(plan.get("recovery") and valid(plan["local"],plan))


def with_recovery(plan, *, local=False):
    """Opt in only on a supported, previously visited non-rooftop arena."""
    if plan is None:
        return None
    if not valid_plan(plan):
        raise ValueError("离墙实验需要有效的本场历史轨迹。")
    if plan["roof"]:
        return plan
    if not plan["sources"]:
        # Let the very first encounter contribute local knowledge. A cold
        # map must not treat the current fight as a source of landing points.
        return dict(plan,collect_local=True) if local else plan
    field = dict(plan,recovery=RECOVERY)
    if local:
        from .arena_local import opening
        field["local"] = opening(field,_rows(encounters.bank(plan["boss"])))
    return field


def combine(boss,profiles):
    """Freeze an estimate for one map before recording. Sparse traces stay observational."""
    if not supported(boss):
        return None
    plan = dict(version=VERSION,boss=boss,map_id=encounters.BY_KEY[boss].map_id,
                sources=[],bounds=[],wolf_bounds=[],repeat_bounds=[],floor=[],roof=boss in ROOFTOP)
    if not profiles:
        return plan
    if (any(not isinstance(r,dict) or not _valid(r,boss,r.get("uid")) for r in profiles)
            or len({r["uid"] for r in profiles})!=len(profiles)):
        raise ValueError("无法合并不同场地或无效的场地估计。")
    bounds = list(map(min,zip(*(r["bounds"] for r in profiles))))
    wolf,repeat = two_visits(row for r in profiles for row in (r["wolf_bounds"],r["repeat_bounds"]))
    floor = [min(r["floor"][0] for r in profiles),max(r["floor"][1] for r in profiles)]
    if repeat and min(_span(bounds))>=8 and max(_span(bounds))<=175 and floor[1]-floor[0]<=16:
        plan.update(bounds=bounds,wolf_bounds=wolf,repeat_bounds=repeat,floor=floor,
                    sources=[r["uid"] for r in profiles])
    return plan


def _rows(folder):
    path = folder/"motions.sqlite3"
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            return db.execute("SELECT run_id,source,context FROM runs ORDER BY rowid DESC LIMIT 8").fetchall()
    return []


def _recorded(context):
    return (context.get("mode")=="recorded" and context.get("binding")=="right-mouse"
            and context.get("policy")=="weapon_live" and (context.get("exploration") or {}).get("live"))


def _legacy_path(boss,uid):
    # Only a fixed-length real recording id may select an old calibration.
    if not isinstance(uid,str) or len(uid)!=32 or any(c not in "0123456789abcdef" for c in uid):
        return None
    return encounters.ROOT/"arena-guides"/boss/(uid+"."+VERSION+".json")


def prepare(boss):
    """Load registered, per-opponent summaries only. No raw frame I/O on game startup."""
    if not supported(boss):
        return None
    profiles = []
    for uid,_,raw in _rows(encounters.bank(boss)):
        context = json.loads(raw)
        if not _recorded(context):
            continue
        item = context["exploration"].get("footprint")
        if item is None:
            path = _legacy_path(boss,uid)
            if path and path.is_file():
                try:
                    item = json.loads(path.read_bytes())
                except (OSError,ValueError):
                    continue
        if _valid(item,boss,uid):
            profiles.append(item)
    return combine(boss,profiles)

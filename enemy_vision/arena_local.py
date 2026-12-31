"""Per-opponent local terrain estimated from independently reviewed fights.

Only a frozen, bounded set of earlier footsteps and directional outcomes is
loaded in combat. These observations do not certify collision-free paths.
"""
from collections import deque
import json
from math import floor, hypot, isfinite

from . import arena
from .guard_control import MS

VERSION = "footsteps-1"
HEIGHT = .70
REACH = 3.
SEARCH = 4.5
LANDING = 1.5
CLOSE = 2.05
LIMITS = {"paths":4096, "stalls":192, "routes":192}
RESULTS = ("helped", "blocked", "injured", "blind")


def _cell(p, scale):
    return tuple(round(v*scale) for v in p[:3])


def _point(x,y,z):
    return [round(v,3) for v in (x,y,z)]


def _merge(points,scale,limit):
    seen = {}
    for p in points:
        seen.setdefault(_cell(p,scale),p)
        if len(seen)>=limit:
            break
    return list(seen.values())


def valid(data,plan):
    """Validate both a one-run contribution and the opening snapshot."""
    if (not isinstance(data,dict) or data.get("version")!=VERSION
            or data.get("boss")!=plan["boss"] or data.get("map_id")!=plan["map_id"]):
        return False
    ids = data.get("sources")
    if (not isinstance(ids,list) or not all(isinstance(s,str) and s in plan["sources"] for s in ids)
            or len(set(ids))!=len(ids)):
        return False
    from .arena_memory import DIRECTIONS
    low,high = plan["floor"]
    for key,limit in LIMITS.items():
        rows = data.get(key)
        if not isinstance(rows,list) or len(rows)>limit or (rows and not ids):
            return False
        route = key=="routes"
        for p in rows:
            if (not isinstance(p,list) or len(p)!=(6 if route else 3)
                    or not all(type(v) in (int,float) and abs(v)<1e5 and isfinite(v)
                               for v in p[:5 if route else 3])):
                return False
            x,y,z = p[:3]
            if (not low-.1<=y<=high+.1 or any(a*x+b*z<c-.15
                    for (a,b),c in zip(DIRECTIONS,plan["bounds"],strict=True))):
                return False
            if route and (not .999<hypot(*p[3:5])<1.001 or p[5] not in RESULTS):
                return False
    return True


def _combine(plan,items):
    out = dict(version=VERSION,boss=plan["boss"],map_id=plan["map_id"],
               sources=[s for item in items for s in item["sources"]])
    for key,scale in (("paths",4),("stalls",2)):
        out[key] = _merge((p for item in items for p in item[key]),scale,LIMITS[key])
    out["routes"] = [p for item in items for p in item["routes"]][:LIMITS["routes"]]
    if not valid(out,plan):
        raise ValueError("局部地形与开场轨迹不一致。")
    return out


def _path(boss,uid):
    from .arena_memory import _legacy_path
    base = _legacy_path(boss,uid)
    return base.with_name(uid+"."+VERSION+".json") if base else None


def opening(plan,rows):
    """Only use data registered to the same boss and already in the frozen plan."""
    from .arena_memory import _recorded
    items = []
    for uid,_,raw in rows:
        if uid not in plan["sources"]:
            continue
        context = json.loads(raw)
        if not _recorded(context):
            continue
        item = (context["exploration"].get("footprint") or {}).get("local")
        if item is None:
            path = _path(plan["boss"],uid)
            if not path or not path.is_file():
                continue
            try:
                item = json.loads(path.read_bytes())
            except (OSError,ValueError):
                continue
        if valid(item,plan) and item["sources"]==[uid]:
            items.append(item)
    return _combine(plan,items)


def outcome(row):
    """Short independent measurement first. Do not credit a hit or another key."""
    windows = row.get("wall_windows") or {}
    if row.get("result")!="sent" or not row.get("wall") or "350" not in windows:
        return None
    short = windows["350"]
    obs = short.get("observation")
    if not obs or short["exclusion"] not in (None,"cut_short") or obs["view_samples"]<5:
        return None
    later = windows.get("800") or {}
    follow = later.get("observation") if later.get("exclusion") in (None,"cut_short") else None
    if follow and follow["view_samples"]<5:
        follow = None
    if obs["wolf_hp_loss"] or (follow and follow["wolf_hp_loss"]):
        return "injured"
    if obs["along_move"]<.25:
        # A cancelled chord or late start is not proof the way is blocked.
        if (short["exclusion"] or obs["horizontal_move"]>=.4
                or follow and (follow["along_move"]>=.25 or follow["horizontal_move"]>=.4)):
            return None
        return "blocked"
    if not obs["stable_view"] or (follow and not follow["stable_view"]):
        return "blind"
    if obs["along_move"]>=1. and (not follow or follow["along_move"]>=.75):
        return "helped"
    return None


class Trace:
    """Post-fight only. Sample the interior of traversals separately from long stalls."""
    def __init__(self,plans):
        self.plans = {p["frame"]:p for p in plans}
        self.paths = {}
        self.stalls = {}
        self.interrupt()

    def interrupt(self):
        self.track = deque()
        self.anchor = self.group = None
        self.total = self.crowded = self.abnormal = 0

    def observe(self,f,g,now,x,y,z,distance):
        p = self.plans[f["frame"]]
        if p.get("rise") or p.get("sample_ns")!=now or p["result"]=="blocked":
            self.interrupt()
            return
        group = (f["segment"],f["episode"],f["target_id"],g.get("authorization"))
        if self.track:
            t,a,b,c = self.track[-1]
            if (group!=self.group or not 0<now-t<=140*MS or abs(y-b)>.75
                    or hypot(x-a,z-c)>1.75):
                self.interrupt()
        self.group = group
        here = now,x,y,z
        self.track.append(here)
        while now-self.track[0][0]>650*MS:
            self.track.popleft()
        t,a,b,c = self.track[0]
        if now-t>=400*MS and hypot(x-a,z-c)>=1.1 and abs(y-b)<=HEIGHT:
            _,u,v,w = self.track[len(self.track)//2]
            if min(hypot(u-a,w-c),hypot(x-u,z-w))>=.35:
                pt = _point(u,v,w)
                self.paths.setdefault(_cell(pt,4),pt)
        if (not self.anchor or hypot(x-self.anchor[1],z-self.anchor[3])>.4
                or abs(y-self.anchor[2])>HEIGHT):
            self.anchor = here
            self.total = self.crowded = self.abnormal = 0
        lock = p.get("lock")
        odd = not lock or not 150<=lock[1]<=330
        self.total += 1
        self.abnormal += int(odd)
        self.crowded += int(odd or distance<=CLOSE)
        if (now-self.anchor[0]>=2000*MS and self.crowded*2>=self.total
                and self.abnormal*4>=self.total):
            pt = _point(*self.anchor[1:])
            self.stalls.setdefault(_cell(pt,2),pt)

    def finish(self,footprint,rows,states):
        from .arena_memory import DIRECTIONS
        wanted = {}
        for row in rows:
            result = outcome(row)
            if result:
                wanted[self.plans[row["frame"]]["sample_ns"]] = row,result
        routes = []
        for p in states:
            pair = wanted.get(p["sample_ns"])
            if not pair or p["coordinate_status"]!="valid":
                continue
            row,result = pair
            hint = row["wall"]
            x,y,z = p["wolf_xyz"]
            # A dash can start between two samples retained in the footprint.
            if (not footprint["floor"][0]-.1<=y<=footprint["floor"][1]+.1
                    or p["segment"]!=row["segment"]):
                continue
            if any(a*x+b*z<c-.15 for (a,b),c in zip(DIRECTIONS,footprint["bounds"],strict=True)):
                continue
            v = arena.locate(p["target_id"],p["wolf_xyz"],p["enemy_xyz"])
            f,s = arena.MOVES[row["move"]]
            if (not v or p["run_id"]!=footprint["uid"] or p["sample_ns"]!=p["sample_end_ns"]
                    or abs(f*v.fx+s*v.fz-hint["dx"])>.0001
                    or abs(f*v.fz-s*v.fx-hint["dz"])>.0001):
                raise ValueError("离墙方向与按键前的坐标或目标不一致。")
            routes.append([*_point(x,y,z),hint["dx"],hint["dz"],result])
        item = dict(sources=[footprint["uid"]],paths=list(reversed(self.paths.values())),
                    stalls=list(reversed(self.stalls.values())),routes=routes[::-1])
        return _combine(dict(footprint,sources=item["sources"]),[item])


def evidence(row,plan):
    """Check the recorded through-path, height and endpoint before accepting a local hint."""
    h = row["wall"]
    target = h.get("path")
    if (target not in plan["local"]["paths"] or h.get("move") not in ("WA","WD","A","D","W")
            or not all(type(v) in (float,int) and isfinite(v) for v in
                       (h.get("height"),h.get("dx"),h.get("dz"),row.get("x"),row.get("z")))
            or not .999<hypot(h["dx"],h["dz"])<1.001
            or abs(target[1]-h["height"])>HEIGHT+.001
            or not 0<=h.get("nearest",-1)<=SEARCH
            or row["distance"]>(SEARCH if h.get("blocked") is True else CLOSE)
            or not (h["nearest"]>=1.5 or h.get("known") is True or h.get("blocked") is True)):
        return False
    from .arena_memory import DIRECTIONS
    x,z = row["x"],row["z"]
    u,w = x+REACH*h["dx"],z+REACH*h["dz"]
    err = hypot(u-target[0],w-target[2])
    def margin(a,b):
        return min(i*a+j*b-c for (i,j),c in zip(DIRECTIONS,plan["bounds"],strict=True))
    return (err<=LANDING+.001 and abs(err-h.get("error",-1))<=.001
            and h.get("landing",0)>=.25 and abs(margin(u,w)-h["landing"])<=.001
            and h.get("margin",0)>=.25 and abs(margin(x,z)-h["margin"])<=.001)


class LocalGuide:
    """Search a small world-space neighbourhood only when the camera is crowded."""
    def __init__(self,data):
        self.index = {}
        for label in LIMITS:
            for p in data[label]:
                cell = (label,floor(p[0]/SEARCH),floor(p[2]/SEARCH))
                self.index.setdefault(cell,[]).append(p)
        self.reset()

    def reset(self):
        self.pending = None
        self.last_key = -10**18
        self.failed = deque(maxlen=4)
        self.feedback = None

    def accept(self,record,keys,v):
        # This is called only after the input interlock returns. Never turn
        # a suggestion, simulation or partial chord into a movement outcome.
        if record["result"] in ("sent","simulated"):
            self.last_key = record["source_ns"]
            self.pending = None
            if (record["result"]=="sent" and record["action"] in ("escape","circle","approach")
                    and v and record.get("move") in arena.MOVES):
                from .explore_input import buttons
                downs = [k for k in keys if k["frame"]==record["frame"] and k["down"]
                         and k["result"]=="sent"]
                if tuple(k["key"] for k in downs)==buttons(record["action"],record["move"]):
                    a,b = arena.MOVES[record["move"]]
                    self.pending = (downs[-1]["end_ns"],record["frame"],v.x,v.y,v.z,
                                    a*v.fx+b*v.fz,a*v.fz-b*v.fx,record["action"])
        if self.pending and any(not k["down"] and k["frame"]==self.pending[1]
                                and k["reason"]!="duration" for k in keys):
            self.pending = None

    def observe(self,sample,v):
        self.feedback = None
        if not self.pending or sample-self.pending[0]<350*MS:
            return
        start,frame,x,y,z,dx,dz,action = self.pending
        self.pending = None
        if sample-start>430*MS or abs(v.y-y)>HEIGHT:
            return
        along = (v.x-x)*dx+(v.z-z)*dz
        stuck = along<.25 and hypot(v.x-x,v.z-z)<.4
        self.feedback = dict(frame=frame,action=action,along=round(along,3),stalled=stuck,
                             elapsed_ms=int((sample-start)//MS))
        if stuck:
            self.failed.append((sample,x,y,z,dx,dz))

    def nearby(self,key,v):
        i,j = floor(v.x/SEARCH),floor(v.z/SEARCH)
        for a in (i-1,i,i+1):
            for b in (j-1,j,j+1):
                for p in self.index.get((key,a,b),()):
                    if abs(p[1]-v.y)<=HEIGHT and hypot(v.x-p[0],v.z-p[2])<=SEARCH:
                        yield p

    def ground_points(self, x, y, z):
        """Nearby through-paths at this elevation, in the frozen map for this fight."""
        i, j = floor(x/SEARCH), floor(z/SEARCH)
        for a in (i-1,i,i+1):
            for b in (j-1,j,j+1):
                for u, h, w in self.index.get(("paths",a,b),()):
                    if abs(h-y) <= .22 and (x-u)**2 + (z-w)**2 <= 1.05**2:
                        yield u, w

    def failed_near(self,now,v):
        for stamp,x,y,z,dx,dz in self.failed:
            if (0<=now-stamp<8000*MS and abs(v.y-y)<=HEIGHT and hypot(v.x-x,v.z-z)<=.9):
                yield dx,dz

    def preference(self,now,v,dx,dz):
        # Match headings in the world, not keys relative to a turning camera.
        if any(dx*a+dz*b>.9 for a,b in self.failed_near(now,v)):
            return None
        weight = 0.
        for x,_,z,a,b,tag in self.nearby("routes",v):
            if hypot(x-v.x,z-v.z)<=1. and dx*a+dz*b>.9:
                weight += {"helped":.55,"blocked":-1.25,"injured":-.75,"blind":-.40}[tag]
        return max(-2.,min(.85,weight))

    def propose(self,now,v,planes,avoid):
        # A tall enemy on open ground can put the reticle high even from
        # afar. Only measured failed movement permits a more distant probe.
        blocked = any(self.failed_near(now,v))
        if v.distance>(SEARCH if blocked else CLOSE):
            return None
        paths = list(self.nearby("paths",v))
        if not paths:
            return None
        nearest = min(hypot(v.x-x,v.z-z) for x,_,z in paths)
        stops = list(self.nearby("stalls",v))
        known = any(hypot(v.x-x,v.z-z)<=.8 for x,_,z in stops)
        if nearest<1.5 and not known and not blocked:
            return None
        # An interior sidestep need not increase distance from the *global*
        # boundary. Require a recorded, same-height through-path at its end.
        best = None
        for move in ("WA","WD","A","D","W"):
            f,s = arena.MOVES[move]
            if f==1. and v.distance<2.8 or f>0 and v.distance<.95:
                continue
            dx,dz = v.fx*f+v.fz*s,v.fz*f-v.fx*s
            if avoid and dx*avoid[0]+dz*avoid[1]>.9:
                continue
            x,z = v.x+REACH*dx,v.z+REACH*dz
            landing = min(a*x+b*z-c for (a,b),c in planes)
            if landing<.25:
                continue
            target = min(paths,key=lambda p:hypot(x-p[0],z-p[2]))
            offset = hypot(x-target[0],z-target[2])
            if offset>LANDING:
                continue
            stop = min((hypot(x-a,z-b) for a,_,b in stops),default=SEARCH)
            if stop<=.4:
                continue
            preference = self.preference(now,v,dx,dz)
            if preference is None or preference<=-2.:
                continue
            score = preference-offset-max(0.,.8-stop)
            if best is None or score>best[0]:
                best = score,dict(basis="local",move=move,dx=round(dx,5),dz=round(dz,5),
                    path=target.copy(),height=round(v.y,3),landing=round(landing,3),
                    error=round(offset,3),nearest=round(nearest,3),known=known,
                    blocked=blocked,preference=round(preference,3))
        return best[1] if best else None

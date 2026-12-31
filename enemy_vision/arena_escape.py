"""Causal relief for a crowded locked camera outside the original rooftop.

A visited area is evidence for a direction, not a measured distance to a wall.
Keep it separate from contact prediction, training rewards and peril landings.
"""
from collections import deque
from math import hypot, isfinite

from . import arena, encounters
from .arena_local import LocalGuide
from .arena_memory import DIRECTIONS, valid_plan
from .guard_control import MS, FRAME_LIMIT
from .position_pairs import TOLERANCE_NS


RETRY_MS = 1800
WINDOW_MS = 6000
STABLE_MS = 90
STALL_MS = 1200
STALL_RADIUS = .40
MIN_OBSERVATIONS = 12


def recovery_evidence(row,plan=None):
    """Check the recorded gate, allowing for rounded margins and whole milliseconds."""
    h = row["wall"]
    lock = row.get("lock")
    count = h.get("samples",0)
    pressure = (lock and len(lock)==2 and abs(lock[0]-480)<=100
            and (65<lock[1]<150 or 330<lock[1]<370)
            and h.get("high_angle") is True and h.get("stalled") is True
            and h.get("stalled_ms",0)>=STALL_MS
            and STALL_MS-100<=h.get("window_ms",0)<=STALL_MS
            and count>=MIN_OBSERVATIONS and count/2<=h.get("compressed",0)<=count
            and .35<=row.get("distance",0)<=7)
    if not pressure:
        return False
    if h.get("basis")=="local":
        from .arena_local import evidence
        return bool(plan and plan.get("local") and evidence(row,plan))
    return -3.25<=h.get("margin",0)<=-.5 and h.get("behind",0)<=-.8


class WallGuide:
    def __init__(self,plan):
        if not valid_plan(plan):
            raise ValueError("脱困计划与本场对手或地图不符。")
        self.plan = plan
        self.targets = encounters.TARGETS[plan["boss"]]
        self.planes = tuple(zip(DIRECTIONS,plan["bounds"],strict=True)) if plan["bounds"] else ()
        self.local = LocalGuide(plan["local"]) if plan.get("local") else None
        # Only the rate limiter outlives a dropped sample, segment or authorization.
        # Never carry coordinates, headings or permission into a new segment.
        self.attempts = deque(maxlen=2)
        self.reset()

    def reset(self):
        if self.local:
            self.local.reset()
        self.trail = deque(maxlen=90)
        self.pressure = deque() if self.plan.get("recovery") else None
        self.compressed = 0
        self.last = self.anchor = self.since = self.pending = self.sample = None
        self.anchor_distance = None
        self.avoid_until = self.crowded_until = 0
        self.avoid = None

    def _track(self,now,v):
        """Remember actual footing on this segment, never a future landing."""
        if self.last is not None:
            t,x,y,z,who = self.last
            if (not 0 < now-t < FRAME_LIMIT or who!=v.target
                    or hypot(v.x-x,v.z-z)>1.75 or abs(v.y-y)>1.25):
                self.reset()
        self.last = now,v.x,v.y,v.z,v.target
        while self.trail and now-self.trail[0][0]>4500*MS:
            self.trail.popleft()
        if not self.trail or now-self.trail[-1][0]>=60*MS:
            self.trail.append(self.last)
        if not self.anchor or hypot(v.x-self.anchor[1],v.z-self.anchor[3])>STALL_RADIUS:
            self.anchor = self.last
            self.anchor_distance = v.distance
            if self.pressure is not None:
                self.pressure.clear()
                self.compressed = 0
        if self.pending and now-self.pending[0]>=350*MS:
            t,x,z,dx,dz,_ = self.pending
            if not self.local and now-t<=500*MS and (v.x-x)*dx+(v.z-z)*dz<.25:
                self.avoid,self.avoid_until = (dx,dz),now+2800*MS
            self.pending = None
        return now-self.anchor[0]>=200*MS

    def _pressure(self,now,v,lock):
        # Position is still valid during a lost lock. Loss contributes to the
        # history but never authorizes a move on the current frame.
        squeezed = not lock or not 150<=lock[1]<=330 or v.distance<=2.05
        self.pressure.append((now,bool(squeezed)))
        self.compressed += int(squeezed)
        while self.pressure and now-self.pressure[0][0]>STALL_MS*MS:
            self.compressed -= self.pressure.popleft()[1]

    def _stalled(self):
        history = self.pressure
        return (history is not None and len(history)>=MIN_OBSERVATIONS
                and history[-1][0]-self.anchor[0]>=STALL_MS*MS
                and history[-1][0]-history[0][0]>=(STALL_MS-100)*MS
                and self.compressed*2>=len(history))

    def _trail(self,v):
        # A long, mostly backwards displacement followed by a stall. A single
        # large opponent standing in front of Wolf in open ground is insufficient.
        for _,x,y,z,_ in reversed(self.trail):
            dx,dz = x-v.x,z-v.z
            length = hypot(dx,dz)
            if length<3.2:
                continue
            if (length>5 or abs(y-v.y)>.85 or dx*v.fx+dz*v.fz<.72*length):
                return None
            return dx/length,dz/length
        return None

    def _edge(self,v,camera):
        if self.plan["roof"]:
            # Verify the actual height and both actors against the known
            # footprint, even for another boss on the same castle map.
            roof = arena.locate(arena.TARGET,(v.x,v.y,v.z),
                                (v.x+v.distance*v.fx,v.enemy_y,v.z+v.distance*v.fz),v.velocity)
            if roof:
                if roof.risk():
                    return "roof",tuple(zip(arena.NORMALS,arena.BOUNDS)),roof.clearance,roof.back,roof.forecast
                return None
        if not self.planes:
            return None
        low,high = self.plan["floor"]
        if not low-.7<=v.y<=high+.7:
            return None
        vx,_,vz = v.velocity or (0.,0.,0.)
        step = min(.25,1.2/max(.01,hypot(vx,vz)))
        d,b,future = 1e9,1e9,1e9
        rear = None
        for i,((nx,nz),lower) in enumerate(self.planes):
            gap = nx*v.x+nz*v.z-lower
            d = min(d,gap)
            behind = gap-arena.BACK*(nx*v.fx+nz*v.fz)
            if behind<b:
                b,rear = behind,i
            future = min(future,gap+step*(vx*nx+vz*nz))
        # Confirm this particular side on two different rounds. A normal
        # camera requires closer agreement than a visibly compressed one.
        tolerance = arena.ESCAPE_STEP if camera else .5
        if not (rear is not None and -3.25<=d<2.9 and b<.15 and d-b>.65
                and (d<1.4 or b<-.25 or future<1.)):
            return None
        if self.plan["repeat_bounds"][rear]-self.plan["bounds"][rear]<=tolerance:
            return "history",self.planes,d,b,future
        # Only relax agreement between two visits. Keep the original floor,
        # range, direction, threat, lock and input gates.
        if camera and d<-.50 and b<-.80 and self._stalled():
            return "recovery",self.planes,d,b,future
        return None

    def observe(self,now,v,lock,sample_ns,duplicate):
        """Output a tentative direction. Only Explorer can clear the input gates."""
        if self.local:
            self.local.feedback = None
        if (not v or v.target not in self.targets or v.y is None or v.enemy_y is None
                or sample_ns is None or not 0<=now-sample_ns<=TOLERANCE_NS or duplicate
                or self.sample is not None and sample_ns<=self.sample):
            self.since = None
            return None
        stopped = self._track(now,v)
        self.sample = sample_ns
        if self.local:
            self.local.observe(sample_ns,v)
        if self.pressure is not None:
            self._pressure(now,v,lock)
        if not lock or not all(map(isfinite,lock)) or abs(lock[0]-480)>100 or not 65<lock[1]<370:
            self.since = None
            return None
        # A tall boss often puts the reticle above row 150 even in the open.
        # Require independent spatial evidence and a sustained squeeze.
        close = v.distance<=2.65
        if close:
            self.crowded_until = now+900*MS
        camera = lock[1]<150 or lock[1]>330
        stopped_ms = (now-self.anchor[0])//MS
        closed = self.anchor_distance-v.distance
        edge = self._edge(v,camera)
        if edge:
            basis,planes,d,b,future = edge
            moving_back = future < d-.38
            if basis!="roof" and not (v.distance<=7 and
                    ((stopped and (camera or now<self.crowded_until)) or (close and moving_back))):
                self.since = None
                return None
        elif self.local and camera and v.distance<=7 and self._stalled():
            # The old global edge cannot represent a recess inside its outline.
            # Require additional near-height evidence before considering a move.
            low,high = self.plan["floor"]
            margin = min(a*v.x+b*v.z-c for (a,b),c in self.planes)
            if not low-.7<=v.y<=high+.7 or margin<.25:
                self.since = None
                return None
            hint = self.local.propose(now,v,self.planes,self.avoid if now<self.avoid_until else None)
            if not hint:
                self.since = None
                return None
            hint.update(margin=round(margin,3),high_angle=True,stalled=True,stalled_ms=stopped_ms,
                        samples=len(self.pressure),compressed=self.compressed,
                        window_ms=(now-self.pressure[0][0])//MS)
            return hint
        # A hit can knock Wolf backwards even in the middle of an open field.
        # Look for the enemy *continuing* to close after Wolf came to a halt.
        elif (not self.planes and not self.plan["roof"] and stopped_ms>=500 and camera and close
              and (closed>=.75 or (stopped_ms>=1000 and v.distance<=1.6))
              and (normal:=self._trail(v))):
            basis,planes,d,b,future = "trail",((normal,normal[0]*v.x+normal[1]*v.z),),0.,0.,0.
            b = -arena.BACK*(normal[0]*v.fx+normal[1]*v.fz)
        else:
            self.since = None
            return None
        pick = self._choose(now,v,basis,planes,d,b)
        if not pick:
            self.since = None
            return None
        _,move,gain,room,dx,dz = pick
        hint = dict(basis=basis,move=move,dx=round(dx,5),dz=round(dz,5),
                    margin=round(d,3) if basis!="trail" else None,
                    behind=round(b,3) if basis!="trail" else None,
                    projected_gain=round(gain,3),camera_gain=round(room,3),
                    stalled=stopped,stalled_ms=stopped_ms,closed=round(closed,3),high_angle=camera)
        if basis=="recovery":
            hint.update(window_ms=(now-self.pressure[0][0])//MS,
                        samples=len(self.pressure),compressed=self.compressed)
        return hint

    def _choose(self,now,v,basis,planes,d,b):
        # Do not backstep into unobserved ground or pass through a close boss.
        best = None
        for move in ("WA","WD","W","A","D"):
            forward,right = arena.MOVES[move]
            if (forward==1. and v.distance<2.8) or (forward>0 and v.distance<.95):
                continue
            dx,dz = v.fx*forward+v.fz*right,v.fz*forward-v.fx*right
            # A turn of the camera can change the button for the same blocked course.
            if self.avoid and now<self.avoid_until and dx*self.avoid[0]+dz*self.avoid[1]>.90:
                continue
            x,z = v.x+arena.ESCAPE_STEP*dx,v.z+arena.ESCAPE_STEP*dz
            if basis=="trail" and not any(abs(y-v.y)<.65 and hypot(x-a,z-c)<1.23
                                          for _,a,y,c,_ in self.trail):
                continue
            gap,back = 1e9,1e9
            for (nx,nz),lower in planes:
                value = nx*x+nz*z-lower
                gap = min(gap,value)
                back = min(back,value-arena.BACK*(nx*v.fx+nz*v.fz))
            gain,room = gap-d,back-b
            if gain<.22 or room<0:
                continue
            score = gain+.6*room
            if self.local:
                preference = self.local.preference(now,v,dx,dz)
                if preference is None or preference<=-2.:
                    continue
                score += preference
            if forward>0 and v.distance<1.8:
                score -= .3
            if best is None or score>best[0]:
                best = score,move,gain,room,dx,dz
        return best

    def ready(self,now,hint,available):
        # A long unsafe interval contributes no credit to the quiet window.
        while self.attempts and now-self.attempts[0]>=WINDOW_MS*MS:
            self.attempts.popleft()
        if (not available or not hint or len(self.attempts)>=2
                or self.attempts and now-self.attempts[-1]<RETRY_MS*MS):
            self.since = None
            return False
        if not self.since or self.since[1:]!=(hint["basis"],hint["move"]):
            self.since = now,hint["basis"],hint["move"]
        return now-self.since[0]>=STABLE_MS*MS

    def holding(self,now,v,move):
        # Starting to move can clear the "stalled" flag. Finish a short press
        # only on a fresh pair and while its world direction remains consistent.
        if not self.pending or self.last is None or self.last[0]!=now or move!=self.pending[-1]:
            return False
        forward,right = arena.MOVES[move]
        dx,dz = v.fx*forward+v.fz*right,v.fz*forward-v.fx*right
        return dx*self.pending[3]+dz*self.pending[4]>.75

    def start(self,now,v,hint):
        self.pending = now,v.x,v.z,hint["dx"],hint["dz"],hint["move"]
        self.attempts.append(now)
        self.since = None

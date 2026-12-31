"""Match only prefixes visible before a peril response. No manual move labels.

The actor gets a set of numbered templates and conditional distributions.
Damage, posture and future frames are available only in the teacher ledger.
"""
from copy import deepcopy
from math import cos, exp, hypot, sin

import cv2
import numpy as np

from .guard_control import FRAME_LIMIT, MS
from .motion_features import _pose
from .weapon_track import candidates


VERSION = "peril-prefix-1"
DELAYS = {"peril_close":700, "peril_far":400}
STEP_MS = 80
ACTIONS = ("jump","step")


def observe_patch(image,lock,distance,height):
    """Body gradients, purple blade axis in the lock frame and relative position."""
    if image.shape[:2] != (540,960):
        image = cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA)
    x,y = lock
    scale = min(320.,max(80.,1400./(3.8+distance)))
    # Leave out both HUDs and the warning glyph above the torso.
    left,right = max(0,round(x-.33*scale)),min(960,round(x+.33*scale))
    top,bottom = max(78,round(y-.06*scale)),min(438,round(y+.52*scale))
    if right-left<45 or bottom-top<45:
        return None
    small = cv2.resize(image[top:bottom,left:right],(64,64),interpolation=cv2.INTER_AREA)
    body = _pose(small).reshape(4,4,8).reshape(2,2,2,2,8).sum(axis=(1,3)).ravel()
    norm = float(np.linalg.norm(body))
    if norm < 1.e-5:
        return None
    pose = np.rint(body*(255./norm)).astype(int).tolist()
    b = max(candidates(image),key=lambda k:k.quality*k.length**.5/(1+hypot(k.x-x,k.y-y)/180),
            default=None)
    blade = None
    if b and b.quality>=.15 and hypot(b.x-x,b.y-y)<scale:
        blade = [round(v,3) for v in ((b.x-x)/scale,(b.y-y)/scale,
                                       cos(2*b.angle),sin(2*b.angle),b.length/scale)]
    return [round(distance,3),round(height,3),blade,pose]


class PerilClip:
    """Collect at most one usable sample per time bin, before the input deadline."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.anchor = None
        self.samples = []

    def begin(self,stamp,group,authorization):
        now = stamp["source_ns"]
        self.anchor = dict(frame=stamp["frame"],source_ns=now,segment=stamp["segment"],
                           target=stamp["target_id"],authorization=authorization,context=group)
        self.end = now + DELAYS[group]*MS
        self.last = now
        self.samples = [None]*((DELAYS[group]+STEP_MS-1)//STEP_MS)

    def push(self,stamp,authorization,lock,distance,height,sample_ns,pixels):
        if not self.anchor:
            return
        now = stamp["source_ns"]
        a = self.anchor
        if (not 0<now-self.last<FRAME_LIMIT or stamp["segment"]!=a["segment"]
                or stamp["target_id"]!=a["target"] or authorization!=a["authorization"]):
            self.clear()
            return
        self.last = now
        if (now>=self.end or not lock or distance is None or height is None or sample_ns is None
                or sample_ns>min(now,stamp["capture_start_ns"]) or stamp.get("duplicate_image")):
            return
        i = (now-a["source_ns"])//(STEP_MS*MS)
        if self.samples[i] is not None:
            return
        feature = observe_patch(pixels(),lock,distance,height)
        if feature is not None:
            self.samples[i] = dict(frame=stamp["frame"],source_ns=now,sample_ns=sample_ns,feature=feature)

    def finish(self,origin,context,now):
        a = self.anchor
        if not a or origin!=a["source_ns"] or context!=a["context"] or not self.end<=now<=self.end+90*MS:
            raise ValueError("危招取样与预警时间不一致。")
        result = dict(anchor=a,samples=self.samples)
        self.clear()
        return result


def template(clip):
    points = [s["feature"] if s else None for s in clip["samples"]]
    if (sum(p is not None for p in points)<.7*len(points)
            or not any(points[:2]) or not any(points[-2:])):
        return None
    return dict(target=clip["anchor"]["target"],context=clip["anchor"]["context"],points=points)


def difference(a,b):
    """Lower is closer. An occluded blade is not an observed sweep."""
    if (a["context"]!=b["context"] or a["target"]!=b["target"]
            or len(a["points"])!=len(b["points"])):
        return None
    pairs = [(p,q) for p,q in zip(a["points"],b["points"]) if p and q]
    if len(pairs)<.6*len(a["points"]):
        return None
    body = np.array([p[3] for p,q in pairs],dtype=np.float32)
    body -= np.array([q[3] for p,q in pairs],dtype=np.float32)
    pose = float(np.linalg.norm(body,axis=1).mean())/255.
    errors = []
    for p,q in pairs:
        dist = abs(p[0]-q[0])
        high = abs(p[1]-q[1])
        x,y = p[2],q[2]
        if x and y:
            motion = (hypot(x[0]-y[0],x[1]-y[1])+.18*hypot(x[2]-y[2],x[3]-y[3])
                      +.35*abs(x[4]-y[4]))
        elif x or y:
            motion = min(.6,.10+1.2*(x or y)[4])
        else:
            motion = 0.
        errors.append(.7*dist+.45*high+motion)
    return round(sum(errors)/len(errors)+.6*pose,5)


# Provisional development thresholds, not a calibrated confidence score.
MAX_DIFFERENCE = .42
MARGIN = .075


def _packed(pattern):
    # [present, radius, height, blade visible, 5 blade measurements, 32 pose bins]
    return np.asarray([[1,p[0],p[1],int(bool(p[2])),*(p[2] or [0]*5),*p[3]]
                       if p else [0]*41 for p in pattern["points"]],dtype=np.float64)


def _group(pattern):
    return pattern["target"],pattern["context"],len(pattern["points"])


class Catalog(dict):
    """Append-only templates with a separate, non-serialized numerical index.

    Only scores may change in place. A round gets a fixed-length view of each
    template array, so a new class cannot affect a decision in that same round.
    """
    def __init__(self,items=(),*,source=None):
        super().__init__(items)
        self.groups = {}
        if isinstance(source,Catalog):
            self.groups = {k:(names.copy(),data[:len(names)]) for k,(names,data) in source.groups.items()}
        else:
            for name,item in self.items():
                self._append(name,item["template"])

    def __deepcopy__(self,memo):
        return Catalog(deepcopy(dict(self),memo))

    def __setitem__(self,name,item):
        if name in self:
            raise ValueError("危招编号不允许替换原始轨迹。")
        self._append(name,item["template"])
        super().__setitem__(name,item)

    def _append(self,name,pattern):
        key = _group(pattern)
        if key not in self.groups:
            self.groups[key] = ([],np.empty((8,key[-1],41)))
        names,data = self.groups[key]
        if len(names)==len(data):
            data = np.concatenate((data,np.empty_like(data)))
            self.groups[key] = names,data
        data[len(names)] = _packed(pattern)
        names.append(name)

    def nearest(self,pattern):
        group = self.groups.get(_group(pattern))
        if not group:
            return ()
        names,data = group
        if len(names)<12:
            return names
        p = _packed(pattern)
        q = data[:len(names)]
        # A vectorized version of difference(). Recheck the closest two
        # with the original scalar implementation before applying thresholds.
        valid = (p[:,0]*q[:,:,0])>0
        size = valid.sum(axis=1)
        delta = q-p
        body = delta[:,:,9:]
        pose = np.sqrt(np.einsum("ijk,ijk->ij",body,body))/255.
        seen = p[:,3]+q[:,:,3]
        x,y,co,si,length = np.moveaxis(delta[:,:,4:9],2,0)
        blade = np.where(seen==2, np.hypot(x,y)+.18*np.hypot(co,si)+.35*np.abs(length),
                         np.where(seen==1,np.minimum(.6,.10+1.2*np.abs(length)),0.))
        errors = .7*np.abs(delta[:,:,1])+.45*np.abs(delta[:,:,2])+blade+.6*pose
        scores = (errors*valid).sum(axis=1)/np.maximum(1,size)
        scores[size<.6*len(p)] = np.inf
        first = np.argpartition(scores,1)[:2]
        return [names[i] for i in first if np.isfinite(scores[i])]


def identify(pattern,catalog):
    if not pattern:
        return "insufficient",None,None
    hits = []
    names = catalog.nearest(pattern) if isinstance(catalog,Catalog) else catalog
    for name in names:
        d = difference(pattern,catalog[name]["template"])
        if d is not None:
            hits.append((d,name))
    hits.sort()
    if not hits or hits[0][0]>MAX_DIFFERENCE:
        return "new",None,hits[0][0] if hits else None
    d,name = hits[0]
    if len(hits)>1 and hits[1][0]-d<MARGIN:
        return "ambiguous",None,d
    return "matched",name,d


def publish(book):
    """Only past templates and the next round's policy leave the teacher."""
    out = {}
    for name,item in book.items():
        scores = item["scores"]
        unseen = [a for a in ACTIONS if scores[a]["count"]==0]
        if len(unseen)==1 and any(q["hurt"] for q in scores.values()):
            mode = "try_other"
            probabilities = {a:float(a in unseen) for a in ACTIONS}
        else:
            # Neither choice has worked yet. Preserve that ambiguity and
            # enough exploration to investigate a timing/recognition error.
            both_hurt = all(q["count"] and q["hurt"]==q["count"] for q in scores.values())
            mode = "both_hurt" if both_hurt else "learned"
            odds = {a:exp(4*s["sum"]/(s["count"]+1.5)) for a,s in scores.items()}
            floor = .35 if both_hurt else .05
            probabilities = {a:floor+(1.-2*floor)*odds[a]/sum(odds.values()) for a in ACTIONS}
        out[name] = dict(template=item["template"],mode=mode,probabilities=probabilities)
    return Catalog(out,source=book)


def decide(clip,published,fallback):
    status,move,error = identify(template(clip),published)
    policy = published.get(move)
    info = dict(clip=clip,status=status,match=move,error=error,
                mode=policy["mode"] if policy else "distance")
    return info,policy["probabilities"] if policy else fallback


def record(book,entry,*,zero=False):
    """Update from a scored receipt. Do not use the outcome to choose its group."""
    pattern = template(entry["peril"]["clip"])
    status,move,_ = identify(pattern,book)
    if entry["peril"]["match"] and entry["peril"]["match"]!=move:
        return None
    if status=="new":
        move = f"P{len(book)+1:03d}"
        book[move] = dict(template=deepcopy(pattern),
                          scores={a:dict(count=0,hurt=0,sum=0.) for a in ACTIONS})
    if not move:
        return None
    if entry.get("move_id",move)!=move:
        raise ValueError("危招样本与经验库中的招式编号不一致。")
    score = book[move]["scores"][entry["action"]]
    score["count"] += 1
    if not zero:
        score["hurt"] += int(entry["wolf_hp_loss"]>0 and entry["short_reward"]<0)
        score["sum"] = round(score["sum"]+entry["reward"],6)
    return move

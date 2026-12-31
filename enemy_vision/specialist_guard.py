"""Frozen enemy weights. The optional observer has no input backend or learning imports."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import time
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

from . import encounters, guard_forecast as forecast, reflection_guard as shared
from .guard_control import FRAME_LIMIT
from .guard_sequence import LAGS_MS, temporal_state, VERSION as FEATURES
from .recording import identity
from .weapon_guard import RELEASE_NS

VERSION = "enemy-guard-3"
OBSERVER_VERSION = "enemy-guard-2"
WIDTH = shared.SHAPES[0][0]
SHAPES = shared.SHAPES + ((32, 3*forecast.BINS),)
TRACE_DTYPE = np.dtype([("frame","i8"), ("source","i8"), ("start","i8"),
                        ("ready","i8"), ("end","i8"), ("score","f8"), ("suggest","?"),
                        ("guard","f8"), ("prob","f4",(forecast.OUTPUTS,))])
OPENING = "guard-opening.npz"
TRACE = "guard-shadow.npz"
LOAD_ERRORS = (ValueError, TypeError, KeyError, IndexError, OSError, EOFError, BadZipFile,
               ZlibError, OverflowError, RuntimeError)


def scope(boss, marker, speed):
    if (boss not in encounters.BY_KEY or marker not in shared.MARKERS
            or not shared.supports_combat(boss)
            or speed is not None and (type(speed) not in (int,float) or not math.isfinite(speed) or speed<=0)):
        raise ValueError("专属防御需要有效的常规再战、标色和倍率。")
    return dict(version=VERSION, activation="explicit-calibrated", boss=boss, targets=list(encounters.TARGETS[boss]),
                marker=marker, speed=speed, shared=shared.WEIGHT_SHA256, features=FEATURES,
                lags=list(LAGS_MS), source=forecast.SOURCE, calibration=forecast.CALIBRATION,
                bins=forecast.BINS, bin_ns=forecast.BIN_NS, hold_ns=RELEASE_NS,
                trigger="first-event-overlap-1")


def location(boss, marker, speed):
    """Personal file only. Leave the old source install intact across upgrades."""
    from . import release_memory as release
    scope(boss, marker, speed)
    rate = "unspecified" if speed is None else float(speed).hex()
    path = encounters.bank(boss)/f"{VERSION}-{marker}-{rate}.npz"
    encounters.check_destination(boss,path)
    if release.BASE is None and (boss, marker, speed) == release.EMMA_SCOPE:
        personal = path.with_name("personal-" + path.name)
        if personal.exists() or personal.is_symlink() or release.legacy_expert(encounters.ROOT) is not None:
            encounters.check_destination(boss,personal)
            return personal
    return path


def forward(layers, x):
    """A batch of the deployed windows -> auxiliary scalar and six conditional logits triples."""
    state = temporal_state(layers, x)
    (w,b),(we,be) = layers[4:]
    guard = 1./(1.+np.exp(np.clip(-(state @ w+b),-80,80)))
    return guard[:,0,0], (state @ we+be).reshape(-1,forecast.BINS,3)


def _checksum(info, layers):
    h = sha256(json.dumps(info,sort_keys=True,allow_nan=False,separators=(",",":")).encode())
    for w,b in layers:
        h.update(w.tobytes())
        h.update(b.tobytes())
    return h.hexdigest()


def encode(info, layers):
    arrays = {f"{key}{i}":a for i,pair in enumerate(layers) for key,a in zip("wb",pair,strict=True)}
    raw = BytesIO()
    np.savez_compressed(raw, meta=json.dumps(info,allow_nan=False), checksum=_checksum(info,layers), **arrays)
    return raw.getvalue()


@dataclass(frozen=True)
class Network:
    info: dict
    layers: tuple
    digest: str

    @classmethod
    def load(cls, raw, boss, marker, speed, uid=None, *, archived_observer=False):
        with np.load(BytesIO(raw), allow_pickle=False) as src:
            info = json.loads(str(src["meta"]))
            checksum = str(src["checksum"])
            layers = tuple((src[f"w{i}"],src[f"b{i}"]) for i in range(len(SHAPES)))
        expected = scope(boss,marker,speed)
        if archived_observer:
            expected.pop("activation")
            expected.update(version=OBSERVER_VERSION,shadow_only=True)
        if (not isinstance(info,dict) or info.get("scope") != expected
                or _checksum(info,layers)!=checksum):
            raise ValueError("专属防御的版本、输入、对手或权重不匹配。")
        train, calibration, cut = info["train"], info["calibration"], info["cutoff"]
        temperature = info.get("temperature")
        if type(temperature) not in (float,int) or not .65<=temperature<=1.85:
            raise ValueError("专属防御的概率校准参数无效。")
        if not isinstance(train,list) or not train:
            raise ValueError("专属防御缺少训练来源。")
        ids = train+([calibration] if calibration is not None else [])
        if (not all(isinstance(s,str) and s for s in ids)
                or len(set(ids)) != len(ids) or uid in ids or (cut is None)!=(calibration is None)
                or cut is not None and (type(cut) not in (float,int) or not 0<cut<=1)):
            raise ValueError("专属训练、校准或待测场次重复，或门槛无效。")
        for (w,b),(m,n) in zip(layers,SHAPES,strict=True):
            if (w.shape!=(m,n) or b.shape!=(n,) or
                    any(a.dtype!=np.float32 or not np.isfinite(a).all() for a in (w,b))):
                raise ValueError("专属防御网络层尺寸或数值异常。")
            w.flags.writeable = b.flags.writeable = False
        return cls(info,layers,sha256(raw).hexdigest())

    def predict(self, window):
        if window is None:
            return None
        if window.shape != (len(LAGS_MS),WIDTH) or window.dtype != np.float32:
            raise ValueError("专属防御输入维度有误。")
        guard, logits = forward(self.layers,window[None])
        if not 0<=guard[0]<=1 or not np.isfinite(logits).all():
            raise ValueError("专属防御分数无效。")
        return float(guard[0]), logits[0]

    def forecast(self, window):
        predicted = self.predict(window)
        if predicted is None:
            return None, None
        scalar, logits = predicted
        return scalar, forecast.distribution(logits,self.info["temperature"])


def permitted(frame, guard):
    return (guard["kind"]=="decision" and guard["result"] not in ("blocked", "failed")
            and (guard.get("armed") is True or guard["binding"]=="simulate")
            and not guard["guard_abstention"]
            and frame["capture_end_ns"]<=guard["decision_ns"]
            and 0<=guard["decision_ns"]-frame["source_ns"]<=FRAME_LIMIT)


def _observer_model(boss, marker, speed):
    """Score a personal candidate as soon as one exists, even before it can drive."""
    from .release_memory import expert
    path = location(boss, marker, speed)
    return path.read_bytes() if path.is_file() else expert(boss, marker, speed)


def readiness(boss, marker, speed):
    try:
        raw = _observer_model(boss, marker, speed)
        if raw is None:
            return "仅共享防御"
        model = Network.load(raw, boss, marker, speed)
        return "专属旁路只评分" if model.info["cutoff"] is None else "专属旁路已校准"
    except LOAD_ERRORS:
        return "专属包未通过校验，仅共享防御"


def open_shadow(output, spec, speed, uid):
    """Missing or damaged optional artifacts must never interrupt a shared fight."""
    if not spec["combat"] or spec["mode"]!="shared":
        return None
    boss, marker = spec["boss"], spec["marker"]
    try:
        raw = _observer_model(boss,marker,speed)
        if raw is None:
            return None
        model = Network.load(raw,boss,marker,speed,uid)
        with (Path(output)/"teacher"/OPENING).open("xb") as f:
            f.write(raw)
        mode = "只评分" if model.info["cutoff"] is None else "记录防御建议"
        print(f"{encounters.title(boss)}专属防御已载入，{mode}，按键仍由共享网络控制。",flush=True)
        return Shadow(model,uid)
    except LOAD_ERRORS as exc:
        print(f"专属防御未载入（{type(exc).__name__}），继续使用共享防御。",flush=True)
        return None


class Shadow:
    """Called after defense AND exploration. Only a numeric trace reaches the post-fight review."""
    def __init__(self, net, uid, *, clock=time.perf_counter_ns):
        self.net, self.uid, self.clock = net, uid, clock
        self.trace = []
        self.error = None
        cut = net.info["cutoff"]
        self.alert = forecast.Alert(cut) if cut is not None else None
        self.auth = None

    def observe(self, frame, guard, window):
        if self.error is not None:
            return
        try:
            if (frame["run_id"]!=self.uid or frame["target_id"] not in self.net.info["scope"]["targets"]
                    or frame["frame"]!=guard["frame"] or frame["source_ns"]!=guard["source_ns"]):
                raise ValueError("专属防御帧与当前场次不符。")
            if guard["kind"]!="decision":
                self.auth = None
                return
            started = self.clock()
            scalar,prob = self.net.forecast(window)
            missing = prob is None
            if missing:
                scalar = np.nan
                prob = np.full(forecast.OUTPUTS, np.nan, np.float32)
            key = (identity(frame), guard.get("authorization"))
            linked = guard["guard_continuous"] and self.auth==key
            self.auth = key
            ready = self.clock()
            age = ready-frame["source_ns"]
            score = float(forecast.risk(prob,age))
            valid = not missing and permitted(frame,guard) and 0<=age<=FRAME_LIMIT
            suggested = (self.alert is not None and
                         self.alert.step(frame["source_ns"],linked,score if valid else None))
            ended = self.clock()
            self.trace.append((frame["frame"],frame["source_ns"],started,ready,ended,
                               score,bool(suggested),scalar,prob))
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__

    def finish(self, run):
        info = dict(version=VERSION, shadow_only=True, uid=self.uid, model=self.net.digest,
                    count=len(self.trace), cutoff=self.net.info["cutoff"],
                    temperature=self.net.info["temperature"])
        if self.error is None:
            try:
                values = np.asarray(self.trace,dtype=TRACE_DTYPE)
                with (Path(run)/"teacher"/TRACE).open("xb") as f:
                    np.savez_compressed(f,rows=values)
                info["trace"] = sha256((Path(run)/"teacher"/TRACE).read_bytes()).hexdigest()
            except LOAD_ERRORS as exc:
                self.error = str(exc) or type(exc).__name__
        if self.error is not None:
            info["error"] = self.error
        return info

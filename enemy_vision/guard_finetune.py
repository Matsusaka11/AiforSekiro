"""Post-fight training only. Every opponent starts from the same verified parent."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json

import numpy as np

from . import guard_forecast as forecast, reflection_guard as shared, specialist_review as review
from .guard_sequence import LAGS_MS, MS
from .specialist_guard import SHAPES, WIDTH, forward

PARENT = shared.EXPORT.parents[2]/"teacher-audit/20261229-battle-prediction/fp32/mixed"
MAX_TRAIN_RUNS = 4
MAX_ROWS = 65_536
SEED = 17
EPOCHS = 12
LR_MIN, LR_MAX = .0001, .001
FALLBACK = .00025
# 600 ms future, 100 ms to verify a posture-only change, 440 ms history + 40 ms tolerance.
PURGE_NS = forecast.HORIZON + (100+LAGS_MS[0]+40)*MS


def initial_layers(boss):
    """Copy all five deployed layers and restore the matching joint student's event head."""
    base = shared.SharedStudent(boss)
    with np.load(shared.EXPORT, allow_pickle=False) as src:
        meta = json.loads(str(src["meta"]))
    raw = (PARENT/"student.npz").read_bytes()
    cal = (PARENT/"calibration.json").read_bytes()
    if (sha256(raw).hexdigest()!=forecast.SOURCE or meta["source_sha256"]!=forecast.SOURCE
            or sha256(cal).hexdigest()!=forecast.CALIBRATION or meta["calibration_sha256"]!=forecast.CALIBRATION
            or json.loads(cal)["temperature"]!=forecast.TEMPERATURE):
        raise ValueError("时序预测层与当前冻结的共享防御来源不一致。")
    layers = tuple((w[0].copy(), b[0,0].copy()) for w,b in base.layers)
    with np.load(BytesIO(raw),allow_pickle=False) as src:
        if not (np.array_equal(src["guard.weight"].T,layers[-1][0])
                and np.array_equal(src["guard.bias"],layers[-1][1])
                and np.array_equal(src["temporal.12.weight"].T,layers[-2][0])):
            raise ValueError("恢复的时序预测层无法与共享防御对齐。")
        head = src["event.weight"].T.copy(),src["event.bias"].copy()
    return layers+(head,)


@dataclass
class Rows:
    x: np.ndarray
    guard: np.ndarray
    mask: np.ndarray
    future: np.ndarray
    age: np.ndarray
    train: np.ndarray
    monitor: np.ndarray


def partition(run, ids):
    """Last fifth of training time only. Require several distinct contacts for LR feedback."""
    times = run.data["times"][ids]
    start = times[0] + (times[-1]-times[0])*4//5
    learn = times < start-PURGE_NS
    monitor = times >= start
    known = run.data["guard_mask"][ids]
    pos = run.labels()[ids]
    available = np.zeros(len(run.x),bool)
    available[ids[known & monitor]] = True
    events = sum(available[window].any() for window in run.data["eligible"])
    if (events<5 or any(not (part & known & pos).any() or not (part & known & ~pos).any()
                       for part in (learn,monitor))):
        return np.ones(len(ids),bool),np.zeros(len(ids),bool)
    return learn, monitor


def training_rows(runs, count):
    """Bound peak storage. Sample uniformly before looking up the targets."""
    if not 1<=count<=MAX_TRAIN_RUNS:
        raise ValueError("专属防御训练场数超出范围。")
    per_run = MAX_ROWS//count
    used = 0
    for j,run in zip(range(count),runs,strict=True):
        ids = np.flatnonzero(run.active)
        if not len(ids):
            raise ValueError("本场没有可用的授权决策。")
        if len(ids)>per_run:
            ids = ids[np.linspace(0,len(ids)-1,per_run,dtype=int)]
        learn, watch = partition(run,ids)
        keep = learn | watch
        ids = ids[keep]
        if j==0:
            size = len(ids)+(count-1)*per_run
            x = np.empty((size,len(LAGS_MS),WIDTH),np.float32)
            guard = np.empty(size,np.float32)
            future = np.empty((size,forecast.BINS),np.int64)
            age = np.empty(size,np.int64)
            monitor, mask = np.empty(size,bool), np.empty(size,bool)
        dest = slice(used, used+len(ids))
        guard[dest] = run.labels()[ids]
        mask[dest] = run.data["guard_mask"][ids]
        future[dest] = run.data["forecast_targets"][ids]
        age[dest] = (run.data["dispatch"]-run.data["times"])[ids]
        monitor[dest] = watch[keep]
        selected = np.zeros(len(run.x),bool)
        selected[ids] = True
        for i,window in run.windows():
            if selected[i]:
                x[used] = window
                used += 1
        if used!=dest.stop:
            raise ValueError("训练所用输入与授权决策无法对齐。")
    train = np.flatnonzero(~monitor[:used] & (mask[:used] | (future[:used]>=0).any(1)))
    observed = guard[train][mask[train]]
    if not (0<observed.sum()<len(observed) and (future[train]>0).any()):
        raise ValueError("还需观察到可确认时段的交锋和无交锋画面。")
    return Rows(x[:used],guard[:used],mask[:used],future[:used],age[:used],
                train,np.flatnonzero(monitor[:used] & mask[:used]))


@dataclass
class Schedule:
    """Use progress over constant-risk AP. A transient regression cannot cause a rate spike."""
    smooth: float | None = None
    best: float = 0.

    def step(self, ap, prevalence):
        if ap is None or not 0<prevalence<1:
            return FALLBACK
        skill = min(1.,max(0.,(ap-prevalence)/(1.-prevalence)))
        self.smooth = skill if self.smooth is None else (self.smooth+skill)/2
        self.best = max(self.best,self.smooth)
        return LR_MIN+(LR_MAX-LR_MIN)*(1.-self.best)**2


def _torch_forward(layers, x):
    """Match temporal_state including the last, overlapping three-position convolution."""
    import torch
    from torch.nn.functional import silu

    h = silu(layers[0](x))
    for k in (1,2):
        h = torch.cat((h[:,:-2],h[:,1:-1],h[:,2:]),dim=-1)
        if k==2:
            h = h[:,(0,2,4,7)]
        h = silu(layers[k](h))
    state = silu(layers[3](h.transpose(1,2).flatten(1)))
    return layers[4](state).flatten(),layers[5](state).reshape(-1,forecast.BINS,3)


def _checked_export(net, x):
    import torch
    layers = tuple((m.weight.detach().numpy().T.copy(),m.bias.detach().numpy().copy()) for m in net)
    with torch.no_grad():
        guard, logits = _torch_forward(net,x)
    p, z = forward(layers,x.numpy())
    if (not np.allclose(p,guard.sigmoid().numpy(),atol=2e-6,rtol=2e-5)
            or not np.allclose(z,logits.numpy(),atol=2e-5,rtol=2e-5)):
        raise ValueError("导出后的防御分数或时序预测与训练网络不一致。")
    return layers


def _monitor(net, inputs, rows):
    import torch
    ids = rows.monitor
    if not len(ids):
        return None
    with torch.no_grad():
        logits = torch.cat([_torch_forward(net,inputs[batch])[1] for batch in
                            torch.from_numpy(ids).split(512)]).numpy()
    prob = forecast.distribution(logits,forecast.TEMPERATURE)
    return review.average_precision(rows.guard[ids], forecast.risk(prob,rows.age[ids]))


def _train(parent, rows, epochs, fixed):
    import torch
    from torch import nn
    from torch.nn import functional as F

    inputs, guard, mask, future = (torch.from_numpy(a) for a in (rows.x,rows.guard,rows.mask,rows.future))
    net = nn.ModuleList(nn.Linear(m,n) for m,n in SHAPES)
    with torch.no_grad():
        for layer,(w,b) in zip(net,parent,strict=True):
            layer.weight.copy_(torch.from_numpy(w.T.copy()))
            layer.bias.copy_(torch.from_numpy(b))
    check = inputs[rows.train[:64]]
    _checked_export(net,check)
    watch = rows.monitor
    baseline = float(rows.guard[watch].mean()) if len(watch) else None
    ap = _monitor(net,inputs,rows)
    schedule = Schedule()
    start = schedule.step(ap,baseline)
    rate = start if fixed is None else fixed
    optimizer = torch.optim.AdamW(net.parameters(),lr=rate)
    rates, aps = [], [ap]
    chosen, best, best_ap = 0, parent, ap
    train = torch.from_numpy(rows.train)
    for epoch in range(1,epochs+1):
        rates.append(rate)
        optimizer.param_groups[0]["lr"] = rate
        for ix in train[torch.randperm(len(train))].split(512):
            optimizer.zero_grad(set_to_none=True)
            p,z = _torch_forward(net,inputs[ix])
            # Conditional first event is primary. The inherited guard head is auxiliary.
            targets = future[ix]
            nll = F.cross_entropy(z.flatten(0,1),targets.flatten(),ignore_index=-1,reduction="sum")
            aux = F.binary_cross_entropy_with_logits(p,guard[ix],reduction="none")
            loss = (nll + .2*(aux*mask[ix]*(1+3*guard[ix])).sum())/len(ix)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        ap = _monitor(net,inputs,rows)
        aps.append(ap)
        if ap is None or ap>best_ap:
            chosen, best, best_ap = epoch, _checked_export(net,check), ap
        if fixed is None:
            rate = schedule.step(ap,baseline)
    stats = dict(rows=len(train), positives=int(rows.guard[rows.train].sum()),
                 monitor_rows=len(watch), monitor_prevalence=baseline, monitor_ap=aps,
                 lr_policy="fixed" if fixed is not None else "adaptive" if len(watch) else "fallback",
                 rates=rates, selected_epoch=chosen)
    return best, stats


def fit(parent, rows, *, seed=SEED, epochs=EPOCHS, fixed=None):
    """Train private copies and restore the caller's CPU thread count and RNG."""
    import torch

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return _train(parent,rows,epochs,fixed)
    finally:
        torch.set_num_threads(threads)

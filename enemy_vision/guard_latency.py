"""Read and validate live receipts and summarize elapsed time."""
import json

import numpy as np

from .guard_control import MS
from .guard_report import _frames, audit


def lines(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream]


def distribution(deltas_ns):
    v = np.asarray(deltas_ns, dtype=np.int64)
    if not v.size:
        return dict(count=0, median_ms=None, p95_ms=None, max_ms=None)
    median,p95,p99 = np.percentile(v,[50,95,99])/MS
    return dict(count=len(v),median_ms=round(float(median),4),p95_ms=round(float(p95),4),
                p99_ms=round(float(p99),4),max_ms=int(v.max())/MS,
                negative=int((v<0).sum()),over_one_frame=int((v*60>1_000_000_000).sum()),
                over_two_frames=int((v*60>2_000_000_000).sum()))


def checked(run):
    meta, frames = _frames(run)
    cfg = meta.get('guard_test',{})
    if (not cfg or cfg.get('replay') is not False or meta.get('nominal_fps')!=60
            or meta.get('status') not in ('finished','interrupted')
            or meta.get('clock')!='perf_counter_ns'
            or type(cfg.get('live_input')) is not bool
            or cfg['live_input'] != (cfg.get('binding')!='simulate')):
        raise ValueError('需要有操作日志和同一计时基准的 60 Hz 实机录制。')
    path = run/'teacher/actions.jsonl'
    result = audit(meta,frames,path,replay=False)
    return meta,frames,lines(path),result

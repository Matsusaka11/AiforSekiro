"""Train an enemy-specific observer only after the fight and its shared-guard audit."""
import argparse
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from . import encounters, guard_finetune as tune, guard_forecast as forecast, reflection_guard as shared
from . import specialist_samples as samples, specialist_review as review
from .guard_metrics import evaluate
from .specialist_guard import LOAD_ERRORS, Network, encode, location, scope
from .teacher_stream import busy_for_maintenance

UNMATCHED_PER_MIN = 6.
TRAINING_ERRORS = LOAD_ERRORS + (ImportError, sqlite3.Error)


def split(sources, *, test_last=False):
    """The most recent independent run sets the threshold. A test run never sets it."""
    if not sources or test_last and len(sources)<3:
        raise ValueError("训练至少要一场有效实战，留场测试至少需要三场。")
    if len({s[0] for s in sources}) != len(sources):
        raise ValueError("重复场次不能用于训练或评分。")
    test = sources[-1] if test_last else None
    former = sources[:-1] if test_last else sources
    if len(former)==1:
        return former, None, test
    return former[-tune.MAX_TRAIN_RUNS-1:-1], former[-1], test


def calibrate(run, scores, *, consecutive=False):
    """Choose on the calibration run alone. A silent model cannot qualify."""
    # A live review may have imported suggestions before the post-fight trainer.
    # Keep the default call compatible with that already running session.
    options = {"consecutive": True} if consecutive else {}
    best = None
    for k in range(1,101):
        flags = review.suggestions(run,scores,k/100,**options)
        result = evaluate(run.data,flags)
        if result["unmatched_per_min"]>UNMATCHED_PER_MIN or not result["matched"]:
            continue
        rank = (result["hp"],result["matched"],-result["unmatched"],k)
        if best is None or rank > best[0]:
            best = rank, result
    return (None, None) if best is None else (best[0][-1]/100,best[1])


def calibration_values(run, net):
    """Use only the calibration run to fit probability temperature and choose a single-alert cutoff."""
    _, logits = review.predict(run,net)
    mask = run.active
    labels = run.data["forecast_targets"][mask]
    if not (labels>0).any():
        return {}
    losses = [(review.log_loss(logits[mask],labels,k/100),k/100) for k in range(65,186,5)]
    loss,temperature = min(losses)
    scores = forecast.risk(forecast.distribution(logits,temperature),run.data["dispatch"]-run.data["times"])
    cut,metrics = calibrate(run,scores)
    if cut is None:
        return {}
    return dict(calibration=run.uid,temperature=temperature,cutoff=cut,metrics=metrics,calibration_nll=loss)


def build(boss, marker, speed, train, calibration, fetch, *, seed=tune.SEED, compare_lr=False):
    """Lock all fits and calibrations before opening the held-out game."""
    identity = scope(boss,marker,speed)
    sources = [s[0] for s in train]
    if (not sources or len(set(sources))!=len(sources) or calibration and calibration[0] in sources
            or compare_lr and calibration is None):
        raise ValueError("训练和校准必须使用独立的实战。")
    parent = tune.initial_layers(boss)
    rows = tune.training_rows((fetch(s) for s in train),len(train))
    layers,stats = tune.fit(parent,rows,seed=seed)
    variants = [("自适应" if len(rows.monitor) else "小样本固定",layers,stats)]
    if compare_lr:
        if not len(rows.monitor):
            raise ValueError("缺少独立的训练监测片段，暂时无法对照学习率。")
        for title,rate in (("固定初值",stats["rates"][0]),("固定均值",float(np.mean(stats["rates"])))):
            variants.append((title,*tune.fit(parent,rows,seed=seed,fixed=rate)))
    del rows
    data = fetch(calibration) if calibration else None
    baseline = None
    if compare_lr:
        # Both controls must see exactly the same calibration observations as the candidate.
        baseline = Network(dict(temperature=forecast.TEMPERATURE,cutoff=None),parent,forecast.SOURCE)
        baseline.info.update(calibration_values(data,baseline))
    packages = []
    for title,weights,history in variants:
        info = dict(scope=identity, train=sources, seed=seed, epochs=tune.EPOCHS, **history,
                    calibration=None, temperature=forecast.TEMPERATURE, cutoff=None)
        if data is not None:
            net = Network.load(encode(info,weights),boss,marker,speed,data.uid)
            info.update(calibration_values(data,net))
        packages.append((title,encode(info,weights)))
    return packages,baseline


def _test(data, net, title):
    scalar,logits = review.predict(data,net)
    info = net.info
    result = review.compare(data,logits,info["cutoff"],info["temperature"])
    if "rates" in info:
        rates = info["rates"]
        title += f"，学习率 {rates[0]:.6f} → {rates[-1]:.6f}，保留第 {info['selected_epoch']} 轮"
    elif not np.array_equal(scalar,data.scores,equal_nan=True):
        raise ValueError("冻结副本无法重现共享分数。")
    print(title+"。"+review.brief(result),flush=True)
    if result.get("ap") is not None:
        detail = f"预警排序 AP {result['ap']:.4f}，时段负对数损失 {result['nll']:.4f}。"
        if "same_time" in result:
            score = result["same_time"]
            missed = score["missed_hp"]
            detail += (f"提前至少 100 毫秒覆盖 {score['hp100']} 次掉血。"
                       f"漏掉的掉血中有 {missed['below_cutoff']} 次分数未达标，{missed['early']} 次提醒过早。")
        print(detail,flush=True)
    return result


def _idle():
    if busy_for_maintenance(encounters.ROOT/"teacher-live"):
        raise ValueError("已有实战在等待或录制，暂缓更新专属防御。")


def prepare(boss, marker, speed, *, publish=False, test_last=False, latest=None, compare_lr=False, seed=tune.SEED):
    """Fit offline or during the owner's post-battle review, never on a simulation."""
    _idle()
    if compare_lr and not test_last:
        raise ValueError("学习率对照需要独立留场。")
    path = location(boss,marker,speed)
    sources = samples.records(boss,marker,speed)
    train, calibration, test = split(sources,test_last=test_last)
    if latest is not None and sources[-1][0] != latest.uid:
        raise ValueError("本场尚未通过实战核对，不能加入训练。")

    def fetch(source):
        if latest is not None and source[0]==latest.uid:
            return latest
        return samples.load(source,boss,marker,speed)

    packages,baseline = build(boss,marker,speed,train,calibration,fetch,seed=seed,compare_lr=compare_lr)
    nets = [(title,Network.load(raw,boss,marker,speed,test[0] if test else None)) for title,raw in packages]
    raw,net = packages[0][1],nets[0][1]
    if baseline is not None:
        nets.insert(0,("只恢复时间预测并校准，未微调",baseline))
    if test:
        data = fetch(test)
        print(f"{encounters.title(boss)}留场回放，{test[1].name}，种子 {seed}。",flush=True)
        for title,candidate in nets:
            _test(data,candidate,title)
    if publish:
        _idle()
        if calibration and net.info["cutoff"] is None:
            raise ValueError("校准时没有满足要求的门槛，保留原专属防御。")
        if samples.records(boss,marker,speed) != sources:
            raise ValueError("训练过程中实战库发生变化，保留原专属防御。")
        encounters.check_destination(boss,path)
        with TemporaryDirectory(dir=path.parent) as folder:
            candidate = Path(folder)/path.name
            candidate.write_bytes(raw)
            Network.load(candidate.read_bytes(),boss,marker,speed)
            candidate.replace(path)
        mode = "只评分" if net.info["cutoff"] is None else "已校准，使用 --specialist 时会自动接管防御"
        print(f"下场{encounters.title(boss)}专属防御{mode}。",flush=True)
    return net


def after_battle(run, defense, examples):
    """Called only after verified live receipts, saved review and release of all input."""
    spec = defense["spec"]
    if (spec["binding"] != "right-mouse" or not spec["combat"] or not defense["active"]
            or defense["uid"] != examples.uid or not (examples.labels() & examples.active).any()):
        return
    _idle()
    boss, marker, speed = spec["boss"], spec["marker"], defense["speed"]
    sources = samples.records(boss,marker,speed)
    if not sources or sources[-1] != (examples.uid,Path(run).resolve()):
        raise ValueError("专属防御只接受本次刚完成的同对手实战。")
    samples.cache_verified(run, examples)
    print(f"正在准备下场{encounters.title(boss)}的专属防御，保留共享权重。",flush=True)
    return prepare(boss,marker,speed,publish=True,latest=examples)


def main():
    parser = argparse.ArgumentParser(description="用同一对手经过核对的实战训练专属防御旁路",allow_abbrev=False)
    parser.add_argument("--boss",required=True,choices=encounters.NAMES)
    parser.add_argument("--marker",required=True,choices=shared.MARKERS)
    parser.add_argument("--speed",type=float)
    parser.add_argument("--test-last",action="store_true",help="保留最后一场，只在更早场次训练和校准")
    parser.add_argument("--prepare",action="store_true",help="将候选包放入该对手的独立目录，下场只观察")
    parser.add_argument("--compare-lr",action="store_true",help="在同一留场对照自适应学习率和两种固定学习率")
    parser.add_argument("--seed",type=int,default=tune.SEED,help="战后微调时的样本顺序种子")
    args = parser.parse_args()
    if not (args.test_last or args.prepare):
        parser.error("请指定 --test-last 或 --prepare。")
    try:
        prepare(args.boss,args.marker,args.speed,publish=args.prepare,test_last=args.test_last,
                compare_lr=args.compare_lr,seed=args.seed)
    except TRAINING_ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

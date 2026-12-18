"""
CEEMDAN 预处理对照

  field  三孔：逐层 CEEMDAN 取趋势（末 2 个 IMF），
         再用主配置（λs=0, λc=0.1）训练，seeds 0-2；拟合指标对原始读数和对趋势分别计算
  syn    合成 S1–S5：同样预处理后训练主配置，seeds 0-2；测点上 u/v/a 对解析真值的 RMSE
CEEMDAN 参数：trials=100, epsilon=0.005, noise_seed=0（与网络种子无关，预处理数据对各种子相同）
输出：results/revision/ceemdan/<name>.json（field 另存 .pt）
用法：python3 revision/run_ceemdan.py [workers] [field,syn]
"""
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / 'revision'))
from run_experiments import load_hole, load_layout, metrics  # noqa: E402

OUT = Path(os.environ.get('REV_OUT', SRC.parent / 'results' / 'revision' / 'ceemdan'))
EPOCHS = int(os.environ.get('REV_EPOCHS', 15000))
HOLES = ['ZK2', 'ZK3', 'ZK4']
SCS = ['S1', 'S2', 'S3', 'S4']
SEEDS = range(3)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
log = logging.getLogger('ceemdan')


def ceemdan_trend(u: np.ndarray) -> tuple[np.ndarray, float, int]:
    """返回 (趋势, 噪声能量比, IMF 数)"""
    from PyEMD import CEEMDAN
    c = CEEMDAN(trials=100, epsilon=0.005)
    c.noise_seed(0)
    imfs = c(u.astype(np.float64))
    n = len(imfs)
    if n >= 3:
        trend, noise = imfs[-2:].sum(0), imfs[:-2].sum(0)
    elif n == 2:
        trend, noise = imfs[1], imfs[0]
    else:
        trend, noise = imfs[0], np.zeros_like(u)
    e_tot = float(np.sum(imfs ** 2))
    return trend, float(np.sum(noise ** 2) / (e_tot + 1e-15)), n


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    info = {}
    for d, g in df.groupby('depth'):
        g = g.sort_values('t_days')
        if len(g) < 10:
            continue
        trend, ratio, n = ceemdan_trend(g['disp'].values)
        out.loc[g.index, 'disp'] = trend
        info[float(d)] = {'noise_energy_ratio': ratio, 'n_imfs': n}
    return out, info


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def run_job(job: dict) -> str:
    import torch
    torch.set_num_threads(2)
    from train_v2 import ConfigV2, train, predict, creep_params

    if job['kind'] == 'field':
        raw = load_hole(job['hole'])
    else:
        from synthetic import make_synthetic, SCENARIOS
        raw, _ = make_synthetic(load_layout(SCENARIOS[job['sc']]['template']), job['sc'], seed=job['seed'])
    den, info = preprocess(raw)
    cfg = ConfigV2(epochs=EPOCHS, warmup=min(1000, EPOCHS // 15), rampup=min(2000, EPOCHS // 7),
                   seed=job['seed'], lambda_strain=0.0, lambda_creep=0.1, use_strain=False, use_creep=True)
    model, norm, tinfo = train(den, cfg)
    p = predict(model, norm, raw['depth'].values.astype(np.float32), raw['t_days'].values.astype(np.float32))
    ratios = [v['noise_energy_ratio'] for v in info.values()]
    res = {'job': job, 'norm': norm, 'train_time': tinfo['train_time'],
           'ceemdan': {'per_depth': info, 'mean_noise_energy_ratio': float(np.mean(ratios))},
           'fit_vs_raw': metrics(p['u'], raw['disp'].values),
           'fit_vs_trend': metrics(p['u'], den['disp'].values),
           'trend_vs_raw': metrics(den['disp'].values, raw['disp'].values)}
    if job['kind'] == 'field':
        res['creep_params'] = creep_params(model, norm, np.sort(raw['depth'].unique()).astype(np.float32))
        torch.save(model.state_dict(), OUT / f"{job['name']}.pt")
    else:
        res['obs_points'] = {k: rmse(p[k], raw[f'true_{k}'].values) for k in ('u', 'v', 'a')}
    (OUT / f"{job['name']}.json").write_text(json.dumps(res, indent=1, default=float))
    return f"{job['name']} {tinfo['train_time']:.0f}s R2raw={res['fit_vs_raw']['r2']:.3f}"


def build_jobs(kinds: set) -> list[dict]:
    jobs = []
    if 'field' in kinds:
        jobs += [{'name': f'ceemdan_{h}_s{s}', 'kind': 'field', 'hole': h, 'seed': s} for h in HOLES for s in SEEDS]
    if 'syn' in kinds:
        jobs += [{'name': f'ceemdan_{sc}_s{s}', 'kind': 'syn', 'sc': sc, 'seed': s} for sc in SCS for s in SEEDS]
    return jobs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    kinds = set(sys.argv[2].split(',')) if len(sys.argv) > 2 else {'field', 'syn'}
    jobs = [j for j in build_jobs(kinds) if not (OUT / f"{j['name']}.json").exists()]
    log.info('待运行 %d 个任务，%d 进程', len(jobs), workers)
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, j): j['name'] for j in jobs}
        for f in as_completed(futs):
            try:
                log.info('完成 %s', f.result())
            except Exception as exc:  # 记录失败任务，不中断其余任务
                failed.append(futs[f])
                log.error('失败 %s: %r', futs[f], exc)
    log.info('全部结束，失败 %d 个: %s', len(failed), failed)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()

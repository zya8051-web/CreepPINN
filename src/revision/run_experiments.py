"""
修订稿实测数据实验批量运行（可断点续跑：已有结果的任务自动跳过）

任务组：
  main      λs=0, λc=0.1, seeds 0-4             —— 新默认模型（Table 1）
  dataonly  无物理约束 BaselinePINN, seeds 0-4   —— 消融 Exp-A
  strain    λs=0.01, λc=0, seeds 0-2             —— 消融：仅应变光滑项
  both      λs=0.01, λc=0.1, seeds 0-2           —— 消融：原稿配置（v2 形式）
  lc        λs=0, λc∈{0.01,1}, seed 0             —— λ_creep 敏感性
  tho       main 配置, 留出最后 15% 时间, seed 0  —— 时间外推
  lodo      main 配置, 逐个留出 3 个深度, seed 0  —— 深度插值
  lodo5     同 lodo，seeds 1-4
输出：results/revision/runs/<job>.json 与 <job>.pt
现场组需要 data/field/<孔号>.csv（不随代码公开，见 README）
用法：python revision/run_experiments.py [workers] [组名,...]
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
OUT = Path(os.environ.get('REV_OUT', SRC.parent / 'results' / 'revision' / 'runs'))
EPOCHS = int(os.environ.get('REV_EPOCHS', 15000))  # 仅冒烟测试时调小
HOLES = ['ZK2', 'ZK3', 'ZK4']
LODO_DEPTHS = {'ZK2': [10, 20, 26], 'ZK3': [9, 15, 19], 'ZK4': [7, 13, 19]}
THO_FRAC = 0.15

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
log = logging.getLogger('runs')


from data_io import load_hole, load_layout  # noqa: E402,F401


def build_jobs() -> list[dict]:
    jobs = []
    for h in HOLES:
        jobs += [{'name': f'main_{h}_s{s}', 'group': 'main', 'hole': h, 'seed': s,
                  'ls': 0.0, 'lc': 0.1} for s in range(5)]
        jobs += [{'name': f'dataonly_{h}_s{s}', 'group': 'dataonly', 'hole': h, 'seed': s,
                  'ls': 0.0, 'lc': 0.0} for s in range(5)]
        jobs += [{'name': f'strain_{h}_s{s}', 'group': 'strain', 'hole': h, 'seed': s,
                  'ls': 0.01, 'lc': 0.0} for s in range(3)]
        jobs += [{'name': f'both_{h}_s{s}', 'group': 'both', 'hole': h, 'seed': s,
                  'ls': 0.01, 'lc': 0.1} for s in range(3)]
        jobs += [{'name': f'lc{lc:g}_{h}_s0', 'group': 'lc', 'hole': h, 'seed': 0,
                  'ls': 0.0, 'lc': lc} for lc in (0.01, 1.0)]
        jobs.append({'name': f'tho_{h}_s0', 'group': 'tho', 'hole': h, 'seed': 0,
                     'ls': 0.0, 'lc': 0.1, 'holdout': 'time'})
        jobs += [{'name': f'lodo{d}_{h}_s0', 'group': 'lodo', 'hole': h, 'seed': 0,
                  'ls': 0.0, 'lc': 0.1, 'holdout': 'depth', 'depth': d} for d in LODO_DEPTHS[h]]
        # 深度留出 seed 1-4，与 lodo 组的 seed 0 合成五种子
        jobs += [{'name': f'lodo{d}_{h}_s{s}', 'group': 'lodo5', 'hole': h, 'seed': s,
                  'ls': 0.0, 'lc': 0.1, 'holdout': 'depth', 'depth': d}
                 for d in LODO_DEPTHS[h] for s in range(1, 5)]
    return jobs


def split(df: pd.DataFrame, job: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    kind = job.get('holdout')
    if kind == 'time':
        t_cut = df['t_days'].max() * (1 - THO_FRAC)
        test = df['t_days'] > t_cut
    elif kind == 'depth':
        test = df['depth'] == job['depth']
    else:
        return df, df.iloc[0:0]
    return df[~test].reset_index(drop=True), df[test].reset_index(drop=True)


def metrics(u_pred: np.ndarray, u_obs: np.ndarray) -> dict:
    if len(u_obs) == 0:
        return {}
    err = u_pred - u_obs
    ss = np.sum((u_obs - u_obs.mean()) ** 2)
    return {'r2': float(1 - np.sum(err ** 2) / ss) if ss > 0 else float('nan'),
            'rmse': float(np.sqrt(np.mean(err ** 2))),
            'mae': float(np.mean(np.abs(err))),
            'range': float(u_obs.max() - u_obs.min())}


def run_job(job: dict) -> str:
    import torch
    torch.set_num_threads(2)
    from train_v2 import ConfigV2, train, predict, creep_params, creep_fit_ratio

    df = load_hole(job['hole'])
    tr, te = split(df, job)
    cfg = ConfigV2(epochs=EPOCHS, warmup=min(1000, EPOCHS // 15), rampup=min(2000, EPOCHS // 7),
                   seed=job['seed'], lambda_strain=job['ls'], lambda_creep=job['lc'],
                   use_strain=job['ls'] > 0, use_creep=job['lc'] > 0)
    model, norm, info = train(tr, cfg)

    def pred(d: pd.DataFrame) -> np.ndarray:
        return predict(model, norm, d['depth'].values.astype(np.float32),
                       d['t_days'].values.astype(np.float32))['u']

    depths = np.sort(df['depth'].unique()).astype(np.float32)
    res = {'job': job, 'norm': norm, 'train_time': info['train_time'],
           'loss_hist': info['loss_hist'],
           'train_metrics': metrics(pred(tr), tr['disp'].values),
           'test_metrics': metrics(pred(te), te['disp'].values) if len(te) else {},
           'creep_params': creep_params(model, norm, depths),
           'creep_fit_ratio': creep_fit_ratio(model, norm, tr)}
    torch.save(model.state_dict(), OUT / f"{job['name']}.pt")
    (OUT / f"{job['name']}.json").write_text(json.dumps(res, indent=1, default=float))
    return f"{job['name']} {info['train_time']:.0f}s R2={res['train_metrics']['r2']:.3f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    groups = set(sys.argv[2].split(',')) if len(sys.argv) > 2 else None
    jobs = [j for j in build_jobs() if (groups is None or j['group'] in groups)
            and not (OUT / f"{j['name']}.json").exists()]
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

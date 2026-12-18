"""
检验原稿论点"高 R² 不等于好的运动学分析"：合成数据上 dataonly 与主模型（λs=0, λc=0.1）的导数误差
场景 S1/S2 × seed 0-2 × {dataonly, main}；误差相对真值，在观测点与稠密网格（0.2 m × 1 d）上计算
输出：results/revision/dataonly_syn/<name>.json
用法：python revision/run_dataonly_syn.py [workers]
"""
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / 'revision'))
from run_experiments import load_hole, load_layout, metrics  # noqa: E402

OUT = Path(os.environ.get('REV_OUT', SRC.parent / 'results' / 'revision' / 'dataonly_syn'))
EPOCHS = int(os.environ.get('REV_EPOCHS', 15000))
MODELS = {'dataonly': (0.0, 0.0), 'main': (0.0, 0.1)}

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
log = logging.getLogger('dataonly_syn')


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def run_job(job: dict) -> str:
    import torch
    torch.set_num_threads(2)
    from synthetic import make_synthetic, true_fields, SCENARIOS
    from train_v2 import ConfigV2, train, predict

    sc = SCENARIOS[job['sc']]
    df, _ = make_synthetic(load_layout(sc['template']), job['sc'], seed=job['seed'])
    ls, lc = MODELS[job['model']]
    cfg = ConfigV2(epochs=EPOCHS, warmup=min(1000, EPOCHS // 15), rampup=min(2000, EPOCHS // 7),
                   seed=job['seed'], lambda_strain=ls, lambda_creep=lc,
                   use_strain=ls > 0, use_creep=lc > 0)
    model, norm, info = train(df, cfg)

    z_obs, t_obs = df['depth'].values.astype(np.float32), df['t_days'].values.astype(np.float32)
    p_obs = predict(model, norm, z_obs, t_obs)
    zg = np.arange(df['depth'].min(), df['depth'].max() + 1e-6, 0.2, dtype=np.float32)
    tg = np.arange(0, df['t_days'].max() + 1e-6, 1.0, dtype=np.float32)
    Z, T = (a.ravel() for a in np.meshgrid(zg, tg, indexing='ij'))
    p_grid = predict(model, norm, Z, T)
    tru_grid = true_fields(Z.astype(float), T.astype(float), sc['slips'], sc.get('extras'))

    from synthetic import true_params
    from train_v2 import creep_params
    depths = np.sort(df['depth'].unique()).astype(np.float32)
    res = {'job': job, 'train_time': info['train_time'],
           'fit_vs_obs': metrics(p_obs['u'], df['disp'].values),
           'obs_points': {k: rmse(p_obs[k], df[f'true_{k}'].values) for k in ('u', 'v', 'a', 'eps')},
           'grid': {k: rmse(p_grid[k], tru_grid[k]) for k in ('u', 'v', 'a', 'eps')},
           'params_est': creep_params(model, norm, depths),
           'params_true': {k: v.tolist() for k, v in true_params(depths.astype(float), sc['slips']).items()}}
    (OUT / f"{job['name']}.json").write_text(json.dumps(res, indent=1, default=float))
    g = res['grid']
    return (f"{job['name']} {info['train_time']:.0f}s R2={res['fit_vs_obs']['r2']:.4f} "
            f"grid u={g['u']:.2f} v={g['v']:.3f} a={g['a']:.3f} eps={g['eps']:.2f}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    scs = sys.argv[2].split(',') if len(sys.argv) > 2 else ['S1', 'S2']
    jobs = [{'name': f'{m}_{sc}_s{s}', 'model': m, 'sc': sc, 'seed': s}
            for sc in scs for s in range(3) for m in MODELS]
    jobs = [j for j in jobs if not (OUT / f"{j['name']}.json").exists()]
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

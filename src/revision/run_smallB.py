"""
小型 B：剪切中心相对测层位置 × 带宽对层间梯度重构的影响
几何：中心 19.0 m（18/20 m 中点）或 18.5 m（偏离中点）× 带宽 1.0 或 0.5 m；时间尺度固定 t½=20 d
其余与 S3 相同（ZK2 日期与缺测、噪声模型、C=60 mm、r=0.002 1/d）；3 种子 × {dataonly, main}
新场景只在本脚本内注册，不改 synthetic.py；输出逐点预测供 eval_smallB.py 使用
输出：results/revision/smallB/<name>.json 与 <name>.npz
用法：python3 revision/run_smallB.py [workers]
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
import synthetic                                  # noqa: E402
from run_experiments import load_hole, load_layout, metrics    # noqa: E402

OUT = Path(os.environ.get('REV_OUT', SRC.parent / 'results' / 'revision' / 'smallB'))
EPOCHS = int(os.environ.get('REV_EPOCHS', 15000))
MODELS = {'dataonly': (0.0, 0.0), 'main': (0.0, 0.1)}
D20 = float(np.log(2) / 20.0)
GEOMS = {'c190w10': (19.0, 1.0), 'c190w05': (19.0, 0.5), 'c185w10': (18.5, 1.0), 'c185w05': (18.5, 0.5)}
DZ_GRID = 0.05   # 窄带需要细网格

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
log = logging.getLogger('smallB')


def register() -> None:
    """在本进程的 synthetic.SCENARIOS 中注册四组几何（子进程导入本模块时同样执行）"""
    for k, (zc, w) in GEOMS.items():
        synthetic.SCENARIOS[k] = {'template': 'ZK2', 'slips': [(zc, w, 60.0, 0.002, D20)], 'extras': []}


register()


def run_job(job: dict) -> str:
    import torch
    torch.set_num_threads(2)
    from train_v2 import ConfigV2, train, predict

    sc = synthetic.SCENARIOS[job['sc']]
    df, _ = synthetic.make_synthetic(load_layout(sc['template']), job['sc'], seed=job['seed'])
    ls, lc = MODELS[job['model']]
    cfg = ConfigV2(epochs=EPOCHS, warmup=min(1000, EPOCHS // 15), rampup=min(2000, EPOCHS // 7),
                   seed=job['seed'], lambda_strain=ls, lambda_creep=lc,
                   use_strain=ls > 0, use_creep=lc > 0)
    model, norm, info = train(df, cfg)

    zg = np.arange(df['depth'].min(), df['depth'].max() + 1e-6, DZ_GRID, dtype=np.float32)
    tg = np.arange(0, df['t_days'].max() + 1e-6, 1.0, dtype=np.float32)
    Z, T = (a.ravel() for a in np.meshgrid(zg, tg, indexing='ij'))
    p = predict(model, norm, Z, T)
    np.savez_compressed(OUT / f"{job['name']}.npz", z=zg, t=tg,
                        **{k: p[k].reshape(len(zg), len(tg)).astype(np.float32) for k in ('u', 'eps')})
    p_obs = predict(model, norm, df['depth'].values.astype(np.float32), df['t_days'].values.astype(np.float32))
    res = {'job': job, 'geom': GEOMS.get(job['sc']), 'train_time': info['train_time'],
           'fit_vs_obs': metrics(p_obs['u'], df['disp'].values)}
    (OUT / f"{job['name']}.json").write_text(json.dumps(res, indent=1, default=float))
    return f"{job['name']} {info['train_time']:.0f}s R2={res['fit_vs_obs']['r2']:.4f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = [{'name': f'{m}_{g}_s{s}', 'model': m, 'sc': g, 'seed': s}
            for g in GEOMS for s in range(3) for m in MODELS]
    jobs = [j for j in jobs if not (OUT / f"{j['name']}.npz").exists()]
    # 先跑慢的 main，减少尾部空转
    jobs.sort(key=lambda j: j['model'] != 'main')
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

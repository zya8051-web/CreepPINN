"""
现场导数波动指标

定义：
  - 逐层按时间排序，读数前向差分得 v_fd、a_fd（实际日期间隔，末点复制前一点）
  - 降幅 = 1 − std(方法导数) / std(FD 导数)，逐层计算后对 15 层等权平均
  - mid  ：取每层中间 50% 的有效观测
  - full ：取全部有实际前向差分的观测（v 去掉末 1 点，a 去掉末 2 点）
  - HF 抑制：速度去均值后 FFT，>0.1 cycles/day 能量占比；1 − 平均占比(方法)/平均占比(FD)
对象：存档网络（main/dataonly/strain/both/lc/ceemdan）及常规方法（sg/spline/ls_eq6）
输出：results/revision/field_denoise.json；打印每孔每组 mean ± sd
用法：python3 revision/field_denoise.py [组名,...]（默认全部）
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / 'revision'))
from run_experiments import load_hole                # noqa: E402
from analyze_runs import RUNS                        # noqa: E402
from pinn_creep import BaselinePINN                  # noqa: E402
from pinn_creep_v2 import CreepPINNv2                # noqa: E402
import torch                                         # noqa: E402
from baselines import derivatives, _fd               # noqa: E402
from train_v2 import predict                         # noqa: E402

log = logging.getLogger('field_denoise')
RES = SRC.parent / 'results' / 'revision'
HOLES = ['ZK2', 'ZK3', 'ZK4']
GROUPS = ['main', 'dataonly', 'strain', 'both', 'lc0.01', 'lc1', 'ceemdan']
F_HF = 0.1


def fd_by_depth(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    v = np.full(len(df), np.nan)
    a = np.full(len(df), np.nan)
    for _, g in df.groupby('depth'):
        g = g.sort_values('t_days')
        vv, aa = _fd(g['t_days'].values.astype(float), g['disp'].values.astype(float))
        v[g.index], a[g.index] = vv, aa
    return v, a


def hf_ratio(x: np.ndarray, dt: float) -> float:
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x), d=dt)
    return float(spec[f > F_HF].sum() / (spec.sum() + 1e-15))


def reduction(s_m: float, s_f: float) -> float:
    return (1 - s_m / s_f) * 100 if s_f > 1e-10 else 0.0


def metrics(df: pd.DataFrame, v: np.ndarray, a: np.ndarray, v_fd: np.ndarray, a_fd: np.ndarray) -> dict:
    per = {}
    hf_m, hf_f = [], []
    for d, g in df.groupby('depth'):
        idx = g.sort_values('t_days').index.values
        n = len(idx)
        s, e = n // 4, 3 * n // 4
        if e - s < 3:
            continue
        mid = idx[s:e]
        per[float(d)] = {
            'v_mid': reduction(np.std(v[mid]), np.std(v_fd[mid])),
            'a_mid': reduction(np.std(a[mid]), np.std(a_fd[mid])),
            'v_full': reduction(np.std(v[idx[:-1]]), np.std(v_fd[idx[:-1]])),
            'a_full': reduction(np.std(a[idx[:-2]]), np.std(a_fd[idx[:-2]])),
        }
        if n >= 10:
            dt = float(np.mean(np.diff(g.sort_values('t_days')['t_days'].values)))
            hf_m.append(hf_ratio(v[idx], dt))
            hf_f.append(hf_ratio(v_fd[idx], dt))
    out = {k: float(np.mean([p[k] for p in per.values()])) for k in ('v_mid', 'a_mid', 'v_full', 'a_full')}
    out.update({f'{k}_range': [float(min(p[k] for p in per.values())), float(max(p[k] for p in per.values()))]
                for k in ('v_mid', 'a_mid')})
    out['hf_ratio_method'] = float(np.mean(hf_m))
    out['hf_ratio_fd'] = float(np.mean(hf_f))
    out['hf_suppression'] = reduction(out['hf_ratio_method'], out['hf_ratio_fd'])
    out['per_depth'] = per
    return out


def run_stems(group: str, hole: str) -> list[Path]:
    base = RES / 'ceemdan' if group == 'ceemdan' else RUNS
    # 组名含小数点（lc0.01），不能用 with_suffix，按字符串去掉 .pt
    return sorted(p.parent / p.name[:-3] for p in base.glob(f'{group}_{hole}_s*.pt'))


def load_any(stem: Path):
    res = json.loads(Path(f'{stem}.json').read_text())
    if 'ls' not in res['job']:                      # ceemdan 任务：主配置
        res['job'] = {**res['job'], 'ls': 0.0, 'lc': 0.1}
    # analyze_runs.load_model 用 with_suffix，组名 lc0.01 会被截断，这里按字符串拼路径
    job, norm = res['job'], res['norm']
    model = BaselinePINN(64, 6) if job['ls'] == 0 and job['lc'] == 0 else CreepPINNv2(norm, norm['duration'])
    model.load_state_dict(torch.load(f'{stem}.pt', map_location='cpu', weights_only=True))
    return model.eval(), res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    out = {}
    for h in HOLES:
        df = load_hole(h)
        v_fd, a_fd = fd_by_depth(df)
        z, t = df['depth'].values.astype(np.float32), df['t_days'].values.astype(np.float32)
        out[h] = {}
        for m in ('sg', 'spline', 'ls_eq6'):
            v, a = derivatives(df, m)
            out[h][m] = [metrics(df, v, a, v_fd, a_fd)]
        for grp in GROUPS if len(sys.argv) < 2 else sys.argv[1].split(','):
            runs = []
            for stem in run_stems(grp, h):
                model, res = load_any(stem)
                p = predict(model, res['norm'], z, t)
                r = metrics(df, p['v'], p['a'], v_fd, a_fd)
                r['seed'] = res['job']['seed']
                cp = res.get('creep_params') or {}
                if cp.get('B_mm_day'):
                    r['B_range'] = [float(min(cp['B_mm_day'])), float(max(cp['B_mm_day']))]
                runs.append(r)
            if runs:
                out[h][grp] = runs
    (RES / 'field_denoise.json').write_text(json.dumps(out, indent=1))
    keys = ('v_mid', 'a_mid', 'v_full', 'a_full', 'hf_suppression')
    print('hole grp        n  ' + '  '.join(f'{k:>14s}' for k in keys))
    for h, d in out.items():
        for g, runs in d.items():
            cells = '  '.join(f'{np.mean([r[k] for r in runs]):6.1f}±{np.std([r[k] for r in runs], ddof=1) if len(runs) > 1 else 0:5.1f}'
                              for k in keys)
            print(f'{h}  {g:9s} {len(runs):2d}  {cells}')


if __name__ == '__main__':
    main()

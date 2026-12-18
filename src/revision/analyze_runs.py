"""
汇总 run_experiments.py 的结果，生成修订稿表格数据。

滑面识别规则（修订稿统一，写入 Methods）：
  1. 应变剖面 = 时间平均 |ε(z,t)|（PINN：0.2 m × 1 d 网格；FD：相邻测点差分，置于中点）
  2. 峰值：突出度 ≥ p × 剖面最大值（默认 p=0.2），相邻峰间距 ≥ 2 m
  3. 匹配：已知滑面与识别峰一对一、取最近者，|Δz| ≤ 2 m 记为命中
  recall = 命中数/已知数；precision = 命中数/识别峰数
随机基线：在孔深范围内随机放置同样数量的峰（间距 ≥ 2 m），蒙特卡洛 20000 次
输出：results/revision/summary.json 与 summary.md
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / 'revision'))
from pinn_creep import BaselinePINN          # noqa: E402
from pinn_creep_v2 import CreepPINNv2        # noqa: E402
from train_v2 import predict, creep_fit_ratio  # noqa: E402
from run_experiments import load_hole        # noqa: E402

RUNS = Path(os.environ.get('REV_OUT', SRC.parent / 'results' / 'revision' / 'runs'))
OUT = RUNS.parent
KNOWN = {'ZK2': [20.0], 'ZK3': [13.0, 15.0, 19.0], 'ZK4': [13.0, 19.0]}
TOL, MIN_SEP, DZ = 2.0, 2.0, 0.2
PROMS = [0.1, 0.2, 0.3]
RULES = ['greedy', 'maxcard']


def detect(z: np.ndarray, prof: np.ndarray, prom: float) -> list[float]:
    dz = z[1] - z[0]
    pk, _ = find_peaks(prof, prominence=prom * prof.max(), distance=max(1, int(round(MIN_SEP / dz))))
    return z[pk].tolist()


def _pairs_greedy(known: list[float], found: list[float]) -> list[tuple[int, int]]:
    """全局最近者优先的一对一配对（原规则）"""
    cand = sorted((abs(k - f), i, j) for i, k in enumerate(known) for j, f in enumerate(found))
    used_k, used_f, pairs = set(), set(), []
    for d, i, j in cand:
        if d <= TOL and i not in used_k and j not in used_f:
            used_k.add(i)
            used_f.add(j)
            pairs.append((i, j))
    return pairs


def _pairs_maxcard(known: list[float], found: list[float]) -> list[tuple[int, int]]:
    """先最大化一对一命中数，再最小化总偏差（穷举；参照 ≤3 个、峰 ≤10 个时开销可忽略）"""
    from itertools import permutations
    best, best_key = [], (0, 0.0)
    slots = list(range(len(found))) + [None] * len(known)   # None 表示该参照不配
    for perm in set(permutations(slots, len(known))):
        pairs = [(i, j) for i, j in enumerate(perm) if j is not None and abs(known[i] - found[j]) <= TOL]
        key = (len(pairs), -sum(abs(known[i] - found[j]) for i, j in pairs))
        if key > best_key:
            best, best_key = pairs, key
    return best


def match(known: list[float], found: list[float], rule: str = 'greedy') -> dict:
    pairs = (_pairs_greedy if rule == 'greedy' else _pairs_maxcard)(known, found)
    errs = [abs(known[i] - found[j]) for i, j in pairs]
    n = len(pairs)
    matched_f = {j for _, j in pairs}
    return {'found': found, 'hits': n, 'recall': n / len(known),
            'precision': n / len(found) if found else 0.0,
            'mean_err': float(np.mean(errs)) if errs else float('nan'),
            'pairs': [[known[i], found[j]] for i, j in pairs],
            'missed': [k for i, k in enumerate(known) if i not in {p[0] for p in pairs}],
            'unmatched_peaks': [f for j, f in enumerate(found) if j not in matched_f]}


def match_all(known: list[float], found: list[float]) -> dict:
    return {rule: match(known, found, rule) for rule in RULES}


def pinn_profile(model, norm: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """在实测日期上求时间平均（与 FD 剖面同一组日期口径）"""
    z = np.arange(df['depth'].min(), df['depth'].max() + 1e-6, DZ).astype(np.float32)
    t = np.sort(df['t_days'].unique()).astype(np.float32)
    Z, T = np.meshgrid(z, t, indexing='ij')
    eps = predict(model, norm, Z.ravel(), T.ravel())['eps'].reshape(Z.shape)
    return z, np.abs(eps).mean(axis=1)


def fd_profile(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """逐测次相邻测点差分，取时间平均 |ε|，再线性插值到 0.2 m 网格（峰仍在测点中点）"""
    p = df.pivot_table(index='date', columns='depth', values='disp')
    d = np.array(p.columns, float)
    eps = np.abs(np.diff(p.values, axis=1) / np.diff(d))
    mid = 0.5 * (d[:-1] + d[1:])
    prof = np.nanmean(eps, axis=0)
    z = np.arange(mid.min(), mid.max() + 1e-6, DZ)
    return z, np.interp(z, mid, prof)


def random_baseline(hole: str, n_found: int, z_rng: tuple, n_mc: int = 5000) -> dict:
    """在孔深范围内随机放置 n_found 个峰（间距 ≥ MIN_SEP），两种配对规则下的期望 recall/precision"""
    rng = np.random.default_rng(0)
    acc = {r: {'recall': [], 'precision': []} for r in RULES}
    for _ in range(n_mc):
        f = []
        while len(f) < n_found:
            c = rng.uniform(*z_rng)
            if all(abs(c - x) >= MIN_SEP for x in f):
                f.append(c)
        for r in RULES:
            m = match(KNOWN[hole], f, r)
            acc[r]['recall'].append(m['recall'])
            acc[r]['precision'].append(m['precision'])
    return {'n_found': n_found, **{r: {k: float(np.mean(v)) for k, v in d.items()} for r, d in acc.items()}}


def load_model(stem: Path, res: dict):
    job = res['job']
    norm = res['norm']
    model = BaselinePINN(64, 6) if job['ls'] == 0 and job['lc'] == 0 else CreepPINNv2(norm, norm['duration'])
    model.load_state_dict(torch.load(stem.with_suffix('.pt'), map_location='cpu', weights_only=True))
    return model.eval()


def mean_std(xs: list[float]) -> list[float]:
    xs = [x for x in xs if x == x]
    return [float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0] if xs else [float('nan')] * 2


def main() -> None:
    holes = {h: load_hole(h) for h in KNOWN}
    runs = defaultdict(list)
    for f in sorted(RUNS.glob('*.json')):
        res = json.loads(f.read_text())
        job = res['job']
        if job['group'] in ('main', 'dataonly', 'strain', 'both', 'lc'):
            model = load_model(f, res)
            # 训练时保存的拟合比用了物理深度（已修复的 bug），这里用修正后的函数重算
            res['creep_fit_ratio'] = creep_fit_ratio(model, res['norm'], holes[job['hole']])
            z, prof = pinn_profile(model, res['norm'], holes[job['hole']])
            res['slip'] = {f'{p:g}': match_all(KNOWN[job['hole']], detect(z, prof, p)) for p in PROMS}
        runs[(job['group'] if job['group'] != 'lc' else f"lc{job['lc']:g}", job['hole'])].append(res)

    summary = {'fd_slip': {}, 'random': {}, 'groups': {}, 'holdout': {}}
    for h, df in holes.items():
        z, prof = fd_profile(df)
        summary['fd_slip'][h] = {f'{p:g}': match_all(KNOWN[h], detect(z, prof, p)) for p in PROMS}
        # 机会基线：按 FD 与 main 各种子在 p=0.2 下的实际峰数分别计算
        counts = {len(summary['fd_slip'][h]['0.2']['greedy']['found'])}
        counts |= {len(r['slip']['0.2']['greedy']['found']) for r in runs.get(('main', h), [])}
        z_rng = (float(df['depth'].min()), float(df['depth'].max()))
        summary['random'][h] = {str(n): random_baseline(h, n, z_rng) for n in sorted(c for c in counts if c > 0)}

    for (g, h), rs in sorted(runs.items()):
        if g in ('tho', 'lodo'):
            summary['holdout'][f'{g}_{h}'] = [{'job': r['job'], 'test': r['test_metrics'],
                                               'train': r['train_metrics']} for r in rs]
            continue
        cp = [r['creep_params'] for r in rs if r['creep_params']]
        entry = {
            'n': len(rs),
            'r2': mean_std([r['train_metrics']['r2'] for r in rs]),
            'rmse': mean_std([r['train_metrics']['rmse'] for r in rs]),
            'nrmse_pct': mean_std([100 * r['train_metrics']['rmse'] / r['train_metrics']['range'] for r in rs]),
            'creep_fit_ratio': mean_std([r['creep_fit_ratio'] for r in rs]),
            'slip': {p: {rule: {k: mean_std([r['slip'][p][rule][k] for r in rs])
                                for k in ('recall', 'precision', 'mean_err')} for rule in RULES}
                     for p in (f'{x:g}' for x in PROMS)},
            'slip_by_seed': [{'seed': r['job']['seed'], **r['slip']['0.2']['maxcard']} for r in rs],
        }
        if cp:
            arr = {k: np.array([c[k] for c in cp]) for k in ('A_mm', 'B_mm_day', 'C_mm', 'half_life_day')}
            entry['params'] = {'depth': cp[0]['depth'],
                               **{k: {'mean': v.mean(0).tolist(), 'std': v.std(0, ddof=1).tolist() if len(cp) > 1 else [0] * v.shape[1]}
                                  for k, v in arr.items()}}
        summary['groups'][f'{g}_{h}'] = entry

    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    write_markdown(summary)


def fmt(ms: list[float], nd: int = 3) -> str:
    return f'{ms[0]:.{nd}f} ± {ms[1]:.{nd}f}'


def _peaks(xs: list[float]) -> str:
    return ', '.join(f'{x:.1f}' for x in xs) or '–'


def write_markdown(s: dict) -> None:
    L = ['# 修订实验汇总（自动生成）', '',
         '滑面规则：时间平均 |ε|（实测日期口径），突出度 p × 最大值，峰间距 ≥ 2 m，容差 ±2 m。',
         'greedy = 全局最近者优先；maxcard = 先最大化命中数再最小化总偏差。', '',
         '## 重构与滑面识别（训练集，mean ± std across seeds；p=0.2）', '',
         '| 组 | 孔 | n | R² | RMSE mm | NRMSE % | 蠕变拟合比 | recall greedy | recall maxcard | precision maxcard | 平均误差 m |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for k, e in s['groups'].items():
        g, h = k.rsplit('_', 1)
        sg, sm = e['slip']['0.2']['greedy'], e['slip']['0.2']['maxcard']
        L.append(f"| {g} | {h} | {e['n']} | {fmt(e['r2'])} | {fmt(e['rmse'], 2)} | {fmt(e['nrmse_pct'], 1)} | "
                 f"{fmt(e['creep_fit_ratio'], 2)} | {fmt(sg['recall'], 2)} | {fmt(sm['recall'], 2)} | "
                 f"{fmt(sm['precision'], 2)} | {fmt(sm['mean_err'], 2)} |")
    L += ['', '## 逐峰对应表（main 组各种子与 FD，p=0.2，maxcard）', '',
          '| 孔 | 来源 | 全部峰 (m) | 配对 参照→峰 | 漏配参照 | 未获参照支持的峰 |', '|---|---|---|---|---|---|']
    for h in KNOWN:
        rows = [(f"seed {d['seed']}", d) for d in s['groups'].get(f'main_{h}', {}).get('slip_by_seed', [])]
        rows.append(('FD', s['fd_slip'][h]['0.2']['maxcard']))
        for src, d in rows:
            pr = '; '.join(f'{a:.0f}→{b:.1f}' for a, b in d['pairs']) or '–'
            L.append(f"| {h} | {src} | {_peaks(d['found'])} | {pr} | {_peaks(d['missed'])} | {_peaks(d['unmatched_peaks'])} |")
    L += ['', '## FD 应变：突出度敏感性', '', '| 孔 | p | 峰 (m) | recall greedy / maxcard | precision maxcard |', '|---|---|---|---|---|']
    for h, d in s['fd_slip'].items():
        for p, m in d.items():
            L.append(f"| {h} | {p} | {_peaks(m['greedy']['found'])} | {m['greedy']['recall']:.2f} / "
                     f"{m['maxcard']['recall']:.2f} | {m['maxcard']['precision']:.2f} |")
    L += ['', '## 机会基线（随机放置同数量峰，5000 次）', '',
          '| 孔 | 峰数 | recall greedy | recall maxcard | precision maxcard |', '|---|---|---|---|---|']
    for h, d in s['random'].items():
        for n, r in d.items():
            L.append(f"| {h} | {n} | {r['greedy']['recall']:.2f} | {r['maxcard']['recall']:.2f} | {r['maxcard']['precision']:.2f} |")
    L += ['', '## 留出验证（seed 0）', '', '| 任务 | 留出 | 测试 R² | 测试 RMSE mm | 测试位移范围 mm | 训练 RMSE mm |', '|---|---|---|---|---|---|']
    for k, rs in s['holdout'].items():
        for r in rs:
            j, te, tr = r['job'], r['test'], r['train']
            what = f"深度 {j['depth']} m" if j.get('holdout') == 'depth' else '最后 15% 时间'
            L.append(f"| {j['name']} | {what} | {te.get('r2', float('nan')):.3f} | {te.get('rmse', float('nan')):.2f} | "
                     f"{te.get('range', float('nan')):.1f} | {tr['rmse']:.2f} |")
    L += ['', '## 蠕变参数跨种子稳定性（main 组）', '']
    for k, e in s['groups'].items():
        if not k.startswith('main_') or 'params' not in e:
            continue
        P = e['params']
        L += [f'### {k}', '', '| 深度 m | B mm/d | C mm | t½ d |', '|---|---|---|---|']
        for i, z in enumerate(P['depth']):
            L.append(f"| {z:.0f} | {P['B_mm_day']['mean'][i]:.3f} ± {P['B_mm_day']['std'][i]:.3f} | "
                     f"{P['C_mm']['mean'][i]:.1f} ± {P['C_mm']['std'][i]:.1f} | "
                     f"{P['half_life_day']['mean'][i]:.1f} ± {P['half_life_day']['std'][i]:.1f} |")
        L.append('')
    (OUT / 'summary.md').write_text('\n'.join(L))


if __name__ == '__main__':
    main()

"""
小型 B 评价：网络（dataonly/main）、逐层方程 6 拟合 + 深度 PCHIP、已知带形六参数拟合
指标（均对解析真值，0.05 m × 1 d 网格，t∈[0, 最后观测日]）：
  u_grid      全孔位移 RMSE (mm)
  eps_inter   严格层间（去掉传感器深度本身）梯度 RMSE (mm/m)
  eps_bracket 夹住真中心的开区间（相邻两传感层之间）有符号梯度 RMSE (mm/m)
  peak_err    时间平均 |ε| 剖面最大值深度与真中心之差 (m)
输出：results/revision/smallB_eval.json，并打印汇总表
用法：python3 revision/eval_smallB.py
"""
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / 'revision'))
import synthetic                                     # noqa: E402
from run_experiments import load_hole, load_layout                # noqa: E402
from run_smallB import GEOMS, OUT                    # noqa: E402  (导入时已注册场景)
from baselines import _eq6                           # noqa: E402

log = logging.getLogger('eval_smallB')
SEEDS = range(3)
DZ_TOL = 1e-3   # 网格步长 0.05 m


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def fit_eq6_curves(df, tg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐层方程 6 拟合（与 baselines._ls_eq6 同初值与边界），返回层深与各层在 tg 上的位移曲线"""
    depths = np.sort(df['depth'].unique())
    U = np.empty((len(depths), len(tg)))
    for i, d in enumerate(depths):
        g = df[df['depth'] == d].sort_values('t_days')
        t, u = g['t_days'].values.astype(float), g['disp'].values.astype(float)
        try:
            p, _ = curve_fit(_eq6, t, u, p0=[u[0], 0.0, u[-1] - u[0], 0.05], maxfev=20000,
                             bounds=([-np.inf, -np.inf, -np.inf, 1e-4], [np.inf] * 3 + [5.0]))
            U[i] = _eq6(tg, *p)
        except RuntimeError as exc:
            log.warning('层 %.1f m 拟合失败，改用线性: %s', d, exc)
            U[i] = np.polyval(np.polyfit(t, u, 1), tg)
    return depths, U


def pchip_fields(depths: np.ndarray, U: np.ndarray, zg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐日按深度做 PCHIP，返回 (u, ∂u/∂z)，形状 (len(zg), n_t)"""
    f = PchipInterpolator(depths, U, axis=0)
    return f(zg), f.derivative()(zg)


def six_param(z, t, A, B, C, D, zc, w):
    return A + synthetic.smooth_step(z, zc, w) * (B * t + C * (1 - np.exp(-D * t)))


def fit_six(df, zg: np.ndarray, tg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """已知单带 tanh 形状的六参数联合拟合；起始中心取观测后段最强层间梯度的中点"""
    z, t, u = (df[k].values.astype(float) for k in ('depth', 't_days', 'disp'))
    late = df[df['t_days'] >= df['t_days'].quantile(0.75)].groupby('depth')['disp'].mean().sort_index()
    dz = np.diff(late.index.values)
    k = int(np.argmax(np.abs(np.diff(late.values)) / dz))
    zc0 = float(0.5 * (late.index[k] + late.index[k + 1]))
    lo = [-np.inf, -np.inf, -np.inf, 1e-4, z.min(), 0.05]
    hi = [np.inf, np.inf, np.inf, 5.0, z.max(), 10.0]
    X = np.vstack([z, t])
    fn = lambda X, *q: six_param(X[0], X[1], *q)   # noqa: E731
    # 多起点：窄带时单起点会落入局部极小；中心在所选层间区间内取 3 个、带宽取 4 个
    best, best_sse = None, np.inf
    h = 0.5 * dz[k]
    for zs in (zc0 - 0.5 * h, zc0, zc0 + 0.5 * h):
        for ws in (0.3, 0.5, 1.0, 2.0):
            p0 = [0.0, 0.0, float(late.values.max() - late.values.min()), 0.05, zs, ws]
            try:
                p, _ = curve_fit(fn, X, u, p0=p0, bounds=(lo, hi), maxfev=50000)
            except RuntimeError:
                continue
            sse = float(np.sum((fn(X, *p) - u) ** 2))
            if sse < best_sse:
                best, best_sse = p, sse
    if best is None:
        raise RuntimeError('六参数拟合所有起点均失败')
    p = best
    A, B, C, D, zc, w = p
    Z, T = np.meshgrid(zg, tg, indexing='ij')
    ds = -0.5 / (0.5 * w) / np.cosh((Z - zc) / (0.5 * w)) ** 2
    return six_param(Z, T, *p), ds * (B * T + C * (1 - np.exp(-D * T)))


def metrics(u, eps, tru_u, tru_eps, zg, depths, zc) -> dict:
    # 网格为 float32，标称 20 m 存为 19.99998283 m；容差取网格步长的 1/50，避免把测层误计为层间点
    tol = DZ_TOL
    inter = ~np.isclose(zg[:, None], depths[None, :], atol=tol).any(axis=1)
    lo = depths[depths < zc].max()
    hi = depths[depths > zc].min()
    br = (zg > lo + tol) & (zg < hi - tol)
    prof = np.abs(eps).mean(axis=1)
    return {'u_grid': rmse(u, tru_u), 'eps_inter': rmse(eps[inter], tru_eps[inter]),
            'eps_bracket': rmse(eps[br], tru_eps[br]),
            'peak_err': float(zg[int(np.argmax(prof))] - zc), 'n_inter': int(inter.sum()), 'n_bracket': int(br.sum()), 'bracket': [float(lo), float(hi)]}


def eval_one(geom: str, seed: int) -> dict:
    zc, w = GEOMS[geom]
    sc = synthetic.SCENARIOS[geom]
    df, _ = synthetic.make_synthetic(load_layout(sc['template']), geom, seed=seed)
    ref = np.load(OUT / f'main_{geom}_s{seed}.npz')
    zg, tg = ref['z'].astype(float), ref['t'].astype(float)
    Z, T = np.meshgrid(zg, tg, indexing='ij')
    tru = synthetic.true_fields(Z.ravel(), T.ravel(), sc['slips'])
    tru_u, tru_eps = tru['u'].reshape(Z.shape), tru['eps'].reshape(Z.shape)
    depths, U = fit_eq6_curves(df, tg)
    out = {}
    for m in ('dataonly', 'main'):
        d = np.load(OUT / f'{m}_{geom}_s{seed}.npz')
        out[m] = metrics(d['u'], d['eps'], tru_u, tru_eps, zg, depths, zc)
    out['eq6_pchip'] = metrics(*pchip_fields(depths, U, zg), tru_u, tru_eps, zg, depths, zc)
    out['six_param'] = metrics(*fit_six(df, zg, tg), tru_u, tru_eps, zg, depths, zc)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    res = {g: {str(s): eval_one(g, s) for s in SEEDS} for g in GEOMS}
    (OUT.parent / 'smallB_eval.json').write_text(json.dumps(res, indent=1))
    keys = ('u_grid', 'eps_inter', 'eps_bracket', 'peak_err')
    print('geom      method     ' + '  '.join(f'{k:>18s}' for k in keys))
    for g, by_seed in res.items():
        for m in ('dataonly', 'main', 'eq6_pchip', 'six_param'):
            vals = [[by_seed[s][m][k] for s in by_seed] for k in keys]
            cells = '  '.join(f'{np.mean(v):7.3f} [{min(v):.2f},{max(v):.2f}]' for v in vals)
            print(f'{g:9s} {m:10s} {cells}')
        # 配对比较：main 对 eq6_pchip 在各种子上是否都更好
        for k in ('eps_inter', 'eps_bracket'):
            win = sum(by_seed[s]['main'][k] < by_seed[s]['eq6_pchip'][k] for s in by_seed)
            print(f'{g:9s} main<eq6_pchip on {k}: {win}/3')


if __name__ == '__main__':
    main()

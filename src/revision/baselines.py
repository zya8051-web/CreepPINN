"""
常规导数估计基线：逐深度对时间序列求 v、a

- fd     : 前向差分（与原稿一致）
- sg     : 先线性插值到日网格，Savitzky–Golay(窗口 11 d, 2 阶) 求导后插回观测时刻
- spline : 三次平滑样条（scipy make_smoothing_spline，GCV 自动选平滑参数）
- ls_eq6 : 逐深度最小二乘拟合 u = A + B t + C(1 - exp(-D t))，解析求导
"""
import logging

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

log = logging.getLogger(__name__)
SG_WINDOW, SG_ORDER = 11, 2


def _fd(t, u):
    dt = np.diff(t)
    v = np.empty_like(u)
    v[:-1] = np.diff(u) / dt
    v[-1] = v[-2]
    a = np.empty_like(u)
    a[:-1] = np.diff(v) / dt
    a[-1] = a[-2]
    return v, a


def _sg(t, u):
    grid = np.arange(t.min(), t.max() + 1e-9, 1.0)
    ug = np.interp(grid, t, u)
    w = min(SG_WINDOW, len(grid) - (1 - len(grid) % 2))
    vg = savgol_filter(ug, w, SG_ORDER, deriv=1, delta=1.0)
    ag = savgol_filter(ug, w, SG_ORDER, deriv=2, delta=1.0)
    return np.interp(t, grid, vg), np.interp(t, grid, ag)


def _spline(t, u):
    s = make_smoothing_spline(t, u)
    return s.derivative(1)(t), s.derivative(2)(t)


def _eq6(t, A, B, C, D):
    return A + B * t + C * (1 - np.exp(-D * t))


def _ls_eq6(t, u):
    p0 = [u[0], 0.0, u[-1] - u[0], 0.05]
    try:
        (A, B, C, D), _ = curve_fit(_eq6, t, u, p0=p0, maxfev=20000,
                                    bounds=([-np.inf, -np.inf, -np.inf, 1e-4], [np.inf] * 3 + [5.0]))
    except RuntimeError as exc:
        log.warning('Eq.6 拟合失败，改用线性: %s', exc)
        B = np.polyfit(t, u, 1)[0]
        return np.full_like(u, B), np.zeros_like(u)
    return B + C * D * np.exp(-D * t), -C * D ** 2 * np.exp(-D * t)


METHODS = {'fd': _fd, 'sg': _sg, 'spline': _spline, 'ls_eq6': _ls_eq6}


def derivatives(df, method: str) -> tuple[np.ndarray, np.ndarray]:
    """df 需含 depth, t_days, disp；返回与 df 行对齐的 v、a"""
    v = np.full(len(df), np.nan)
    a = np.full(len(df), np.nan)
    fn = METHODS[method]
    for _, g in df.groupby('depth'):
        g = g.sort_values('t_days')
        vv, aa = fn(g['t_days'].values.astype(float), g['disp'].values.astype(float))
        v[g.index] = vv
        a[g.index] = aa
    return v, a


def fd_strain(df) -> np.ndarray:
    """逐测次对深度做中心差分得到应变 (mm/m)，与 PINN 的 eps=∂u/∂z 同号约定"""
    eps = np.full(len(df), np.nan)
    for _, g in df.groupby('date'):
        g = g.sort_values('depth')
        if len(g) >= 3:
            eps[g.index] = np.gradient(g['disp'].values.astype(float), g['depth'].values.astype(float))
    return eps

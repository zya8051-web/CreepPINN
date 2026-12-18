"""
合成测斜数据基准（已知解析真值的 S1–S5 场景）

真值场：u(z,t) = sum_k S_k(z) * [C_k (r_k t + 1 - exp(-D_k t))]
  S_k(z)：滑面 k 以上为 1、以下为 0 的平滑阶跃（剪切带宽 w），累计位移从孔底积分，符合测斜仪测量方式
采样：深度、日期与缺测格局复制自实测孔，保证采样条件与实测一致
误差：每次读数的随机误差 + 每个测次一个随深度线性累积的 bias-shift（测斜仪典型系统误差）
"""
import numpy as np
import pandas as pd

SCENARIOS = {
    # 单滑面，大位移（对应 ZK2）；外加早期加速段（ZK2 前 10 天加速）
    'S1': {'template': 'ZK2', 'slips': [(20.0, 1.0, 60.0, 0.002, 0.08)],
           'extras': [('onset', 20.0, 1.0, 15.0, 6.0, 2.0)]},
    # 三滑面，含一对 2 m 近邻滑面（对应 ZK3 13/15/19 m）；外加可逆脉冲（ZK4 先升后降）
    'S2': {'template': 'ZK3', 'slips': [(13.0, 0.8, 8.0, 0.001, 0.05),
                                        (15.0, 0.8, 6.0, 0.001, 0.04),
                                        (19.0, 0.8, 10.0, 0.002, 0.03)],
           'extras': [('pulse', 13.0, 0.8, 6.0, 40.0, 10.0)]},
    # 纯 Burgers 正对照：单滑面置于两传感层之间（ZK2 测点 18/20 m 之间），无非 Burgers 成分
    # 真值半衰期远离模型初值（约 8.3 d）：S3 为 20 d，S4 为 3 d
    'S3': {'template': 'ZK2', 'slips': [(19.0, 1.0, 60.0, 0.002, float(np.log(2) / 20.0))], 'extras': []},
    'S4': {'template': 'ZK2', 'slips': [(19.0, 1.0, 60.0, 0.002, float(np.log(2) / 3.0))], 'extras': []},
    # 半衰期约 5 d，接近 ZK2 实测有效半衰期（4.3–6.5 d），其余同 S3/S4
    'S5': {'template': 'ZK2', 'slips': [(19.0, 1.0, 60.0, 0.002, float(np.log(2) / 5.0))], 'extras': []},
}
NOISE = {'random_mm': 0.5, 'bias_mm_per_m': 0.02}


def smooth_step(z: np.ndarray, z_slip: float, width: float) -> np.ndarray:
    """滑面以上 ≈1，以下 ≈0"""
    return 0.5 * (1 - np.tanh((z - z_slip) / (0.5 * width)))


def true_fields(z: np.ndarray, t: np.ndarray, slips: list,
                extras: list | None = None) -> dict[str, np.ndarray]:
    """slips: (深度, 剪切带宽, C mm, r 1/d, D 1/d)
    extras: 非 Burgers 成分 (类型 onset/pulse, 深度, 带宽, 幅值 mm, 中心时刻 d, 时间尺度 d)"""
    u = np.zeros_like(z, dtype=float)
    v = np.zeros_like(u)
    a = np.zeros_like(u)
    eps = np.zeros_like(u)
    for zs, w, C, r, D in slips:
        s = smooth_step(z, zs, w)
        ds = -0.5 / (0.5 * w) / np.cosh((z - zs) / (0.5 * w)) ** 2
        g = C * (r * t + 1 - np.exp(-D * t))
        u += s * g
        v += s * C * (r + D * np.exp(-D * t))
        a += s * (-C * D ** 2 * np.exp(-D * t))
        eps += ds * g
    for kind, zs, w, amp, t0, tau in extras or []:
        s = smooth_step(z, zs, w)
        ds = -0.5 / (0.5 * w) / np.cosh((z - zs) / (0.5 * w)) ** 2
        x = (t - t0) / tau
        if kind == 'onset':      # 逻辑斯蒂阶跃：先加速后减速
            g = amp / (1 + np.exp(-x))
            g1 = g * (1 - g / amp) / tau
            g2 = g1 * (1 - 2 * g / amp) / tau
        else:                    # 'pulse'：高斯型可逆位移，先升后降
            g = amp * np.exp(-x ** 2)
            g1 = -2 * x / tau * g
            g2 = (4 * x ** 2 - 2) / tau ** 2 * g
        u += s * g
        v += s * g1
        a += s * g2
        eps += ds * g
    return {'u': u, 'v': v, 'a': a, 'eps': eps}


def make_synthetic(template_df: pd.DataFrame, scenario: str, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """template_df 需含 depth, t_days, date；返回带噪合成数据与真值"""
    rng = np.random.default_rng(seed)
    sc = SCENARIOS[scenario]
    df = template_df[['depth', 'date', 't_days']].copy().reset_index(drop=True)
    z = df['depth'].values.astype(float)
    t = df['t_days'].values.astype(float)
    truth = true_fields(z, t, sc['slips'], sc.get('extras'))
    z_base = z.max()
    bias = {d: rng.normal(0, NOISE['bias_mm_per_m']) for d in df['date'].unique()}
    bias_term = np.array([bias[d] for d in df['date']]) * (z_base - z)
    noise = rng.normal(0, NOISE['random_mm'], len(z)) + bias_term
    df['disp'] = truth['u'] + noise
    for k, arr in truth.items():
        df[f'true_{k}'] = arr
    meta = {'scenario': scenario, 'slips': sc['slips'], 'extras': sc.get('extras', []),
            'noise': NOISE, 'seed': seed}
    return df, meta


def true_params(depths: np.ndarray, slips: list) -> dict[str, np.ndarray]:
    """各深度真值：C(z)=Σ S_k C_k；单滑面时 D、B 有确定真值，多滑面时为叠加，不定义单一 D"""
    C = sum(smooth_step(depths, zs, w) * Ck for zs, w, Ck, _, _ in slips)
    B = sum(smooth_step(depths, zs, w) * Ck * rk for zs, w, Ck, rk, _ in slips)
    out = {'C_mm': C, 'B_mm_day': B}
    if len(slips) == 1:
        out['half_life_day'] = np.full_like(depths, np.log(2) / slips[0][4], dtype=float)
    return out

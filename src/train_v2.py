"""
CreepPINN v2 训练与评估（修订稿统一协议）

协议：z/t/u 均做 z-score 标准化；Adam lr=1e-3, 15000 epochs；
curriculum: 前 warmup 轮仅 data，之后 rampup 轮线性升至 λ_max；
每轮重采 M=5000 个 LHS 配点；CPU 运行 + 固定种子以保证可复现。
"""
from dataclasses import dataclass, asdict
import logging
import random
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from pinn_creep import BaselinePINN
from pinn_creep_v2 import CreepPINNv2

log = logging.getLogger(__name__)


@dataclass
class ConfigV2:
    epochs: int = 15000
    lr: float = 1e-3
    lambda_strain: float = 0.01
    lambda_creep: float = 0.1
    warmup: int = 1000
    rampup: int = 2000
    n_col: int = 5000
    seed: int = 0
    use_strain: bool = True
    use_creep: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize(df: pd.DataFrame) -> tuple[dict, dict]:
    """df 需含 depth, t_days, disp 列"""
    z = df['depth'].values.astype(np.float32)
    t = df['t_days'].values.astype(np.float32)
    u = df['disp'].values.astype(np.float32)
    norm = {'z_mean': z.mean(), 'z_std': z.std() + 1e-8,
            't_mean': t.mean(), 't_std': t.std() + 1e-8,
            'u_mean': u.mean(), 'u_std': u.std() + 1e-8}
    norm = {k: float(v) for k, v in norm.items()}
    tens = {
        'z': torch.tensor((z - norm['z_mean']) / norm['z_std']).view(-1, 1),
        't': torch.tensor((t - norm['t_mean']) / norm['t_std']).view(-1, 1),
        'u': torch.tensor((u - norm['u_mean']) / norm['u_std']),
    }
    bounds = {'z': (float(tens['z'].min()), float(tens['z'].max())),
              't': (float(tens['t'].min()), float(tens['t'].max()))}
    norm['bounds'] = bounds
    norm['duration'] = float(t.max() - t.min())
    return norm, tens


def build_model(cfg: ConfigV2, norm: dict):
    if not (cfg.use_strain or cfg.use_creep):
        return BaselinePINN(64, 6)
    return CreepPINNv2(norm, norm['duration'])


def weight(epoch: int, cfg: ConfigV2, lam_max: float) -> float:
    if epoch < cfg.warmup:
        return 0.0
    return lam_max * min(1.0, (epoch - cfg.warmup) / max(cfg.rampup, 1))


def train(df: pd.DataFrame, cfg: ConfigV2) -> tuple[torch.nn.Module, dict, dict]:
    set_seed(cfg.seed)
    norm, tens = normalize(df)
    model = build_model(cfg, norm)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sampler = qmc.LatinHypercube(d=2, seed=cfg.seed)
    (z0, z1), (t0, t1) = norm['bounds']['z'], norm['bounds']['t']
    hist = {'data': [], 'strain': [], 'creep': []}
    start = time.time()
    for ep in range(cfg.epochs):
        opt.zero_grad()
        if isinstance(model, BaselinePINN):
            losses = model.compute_losses(tens['z'], tens['t'], tens['u'])
            total = losses['data']
        else:
            col = torch.tensor(qmc.scale(sampler.random(cfg.n_col), [z0, t0], [z1, t1]),
                               dtype=torch.float32)
            losses = model.compute_losses(tens['z'], tens['t'], tens['u'],
                                          col[:, :1], col[:, 1:], need_strain=cfg.use_strain)
            total = losses['data']
            if cfg.use_strain:
                total = total + weight(ep, cfg, cfg.lambda_strain) * losses['strain']
            if cfg.use_creep:
                total = total + weight(ep, cfg, cfg.lambda_creep) * losses['creep']
        total.backward()
        opt.step()
        if ep % 500 == 0 or ep == cfg.epochs - 1:
            for k in hist:
                hist[k].append(losses[k].item() if k in losses else float('nan'))
    info = {'config': asdict(cfg), 'train_time': time.time() - start, 'loss_hist': hist}
    return model, norm, info


def predict(model, norm: dict, z: np.ndarray, t_days: np.ndarray) -> dict[str, np.ndarray]:
    """物理单位的 u (mm)、v (mm/d)、a (mm/d²)、eps (mm/m)"""
    zt = torch.tensor((z - norm['z_mean']) / norm['z_std'], dtype=torch.float32).view(-1, 1)
    tt = torch.tensor((t_days - norm['t_mean']) / norm['t_std'], dtype=torch.float32).view(-1, 1)
    f = model.compute_field(zt, tt)
    us, ts, zs = norm['u_std'], norm['t_std'], norm['z_std']
    return {'u': f.u.detach().numpy().ravel() * us + norm['u_mean'],
            'v': f.v.detach().numpy().ravel() * us / ts,
            'a': f.a.detach().numpy().ravel() * us / ts ** 2,
            'eps': f.eps.detach().numpy().ravel() * us / zs}


def creep_params(model, norm: dict, depths: np.ndarray) -> dict[str, list]:
    if not isinstance(model, CreepPINNv2):
        return {}
    zt = torch.tensor((depths - norm['z_mean']) / norm['z_std'], dtype=torch.float32).view(-1, 1)
    with torch.no_grad():
        p = model.get_creep_params(zt)
    D = p.D.numpy().ravel()
    return {'depth': depths.tolist(), 'A_mm': p.A.numpy().ravel().tolist(),
            'B_mm_day': p.B.numpy().ravel().tolist(), 'C_mm': p.C.numpy().ravel().tolist(),
            'D_per_day': D.tolist(), 'half_life_day': (np.log(2) / D).tolist()}


def creep_fit_ratio(model, norm: dict, df: pd.DataFrame) -> float:
    """蠕变曲线与 PINN 位移的 RMS 差 / 位移 RMS（物理单位）"""
    if not isinstance(model, CreepPINNv2):
        return float('nan')
    z = df['depth'].values.astype(np.float32)
    t = df['t_days'].values.astype(np.float32)
    u_pinn = predict(model, norm, z, t)['u']
    # 参数网络的输入是标准化深度（与训练一致），时间用物理天数
    z_hat = (z - norm['z_mean']) / norm['z_std']
    with torch.no_grad():
        u_c = model.creep_displacement_phys(torch.tensor(z_hat).view(-1, 1),
                                            torch.tensor(t).view(-1, 1)).numpy().ravel()
    return float(np.sqrt(np.mean((u_pinn - u_c) ** 2)) / np.sqrt(np.mean(u_pinn ** 2)))

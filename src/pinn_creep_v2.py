"""
CreepPINN v2：位移形式的 Burgers 型蠕变约束（修订稿使用）

与 v1 的区别：
1. 蠕变约束用位移形式 u = A + C[r t + 1 - exp(-D t)]，A 受约束；t 为监测开始后的物理天数。
2. 参数直接以物理单位输出：A, C (mm, 可正可负), r (1/day, >=0), D (1/day)。
   B = C·r 与 C 同号，对应 Burgers 恒应力解中 σ0 的方向。
3. D 限定在 [ln2/(5T), ln2/1 day]，即半衰期 1 天至 5 倍记录长度（超出范围不可辨识）。
4. 应变与蠕变残差在 LHS 配点上计算（由训练器传入）。
"""
from typing import NamedTuple

import torch
import torch.nn as nn

from pinn_creep import MLP, FieldOutput


class CreepParamsV2(NamedTuple):
    A: torch.Tensor  # mm
    C: torch.Tensor  # mm（带符号）
    r: torch.Tensor  # 1/day，B = C·r
    D: torch.Tensor  # 1/day

    @property
    def B(self) -> torch.Tensor:
        return self.C * self.r


class CreepPINNv2(nn.Module):
    """位移网络 N_u(z_hat, t_hat) + 蠕变参数网络 N_theta(z_hat)"""

    def __init__(self, norm: dict, duration_days: float,
                 disp_hidden: int = 64, disp_layers: int = 6,
                 creep_hidden: int = 32, creep_layers: int = 3):
        super().__init__()
        self.displacement_net = MLP(2, disp_hidden, disp_layers, 1, activation='tanh')
        self.creep_param_net = MLP(1, creep_hidden, creep_layers, 4, activation='tanh')
        ln2 = torch.log(torch.tensor(2.0))
        scales = {
            'u_mean': norm['u_mean'], 'u_std': norm['u_std'],
            't_mean': norm['t_mean'], 't_std': norm['t_std'],
            'u_scale': norm['u_std'], 'T': duration_days,
            'D_min': float(ln2 / (5.0 * duration_days)), 'D_max': float(ln2 / 1.0),
        }
        for k, v in scales.items():
            self.register_buffer(k, torch.tensor(float(v)))

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.displacement_net(torch.cat([z, t], dim=1))

    def get_creep_params(self, z: torch.Tensor) -> CreepParamsV2:
        raw = self.creep_param_net(z)
        A = raw[:, 0:1] * self.u_scale
        C = raw[:, 1:2] * self.u_scale
        r = nn.functional.softplus(raw[:, 2:3]) * (0.1 / self.T)
        D = self.D_min + (self.D_max - self.D_min) * torch.sigmoid(raw[:, 3:4] - 2.0)
        return CreepParamsV2(A=A, C=C, r=r, D=D)

    def creep_displacement_phys(self, z: torch.Tensor, t_days: torch.Tensor) -> torch.Tensor:
        """Burgers 型位移曲线（物理单位 mm）"""
        p = self.get_creep_params(z)
        return p.A + p.C * (p.r * t_days + 1.0 - torch.exp(-p.D * t_days))

    def compute_field(self, z: torch.Tensor, t: torch.Tensor) -> FieldOutput:
        """标准化坐标下的 u 及其导数；换算: v=(u_std/t_std)v_hat, eps=(u_std/z_std)eps_hat"""
        z = z.requires_grad_(True)
        t = t.requires_grad_(True)
        u = self.forward(z, t)
        ones = torch.ones_like(u)
        v = torch.autograd.grad(u, t, ones, create_graph=True)[0]
        a = torch.autograd.grad(v, t, torch.ones_like(v), create_graph=True)[0]
        eps = torch.autograd.grad(u, z, ones, create_graph=True)[0]
        return FieldOutput(u=u, v=v, a=a, eps=eps)

    def compute_losses(self, z_obs, t_obs, u_obs, z_col, t_col,
                       need_strain: bool = True) -> dict[str, torch.Tensor]:
        """data 在观测点；strain、creep 在配点（标准化坐标）
        need_strain=False 时跳过三阶导（λ_strain=0 时该项不贡献梯度，计算量约占 2/3）"""
        loss_data = nn.functional.mse_loss(self.forward(z_obs, t_obs).view(-1), u_obs.view(-1))

        z = z_col.clone().requires_grad_(need_strain)
        t = t_col.clone()
        u = self.forward(z, t)
        if need_strain:
            d1 = torch.autograd.grad(u, z, torch.ones_like(u), create_graph=True)[0]
            d2 = torch.autograd.grad(d1, z, torch.ones_like(d1), create_graph=True)[0]
            d3 = torch.autograd.grad(d2, z, torch.ones_like(d2), create_graph=True)[0]
            loss_strain = torch.mean(d3 ** 2)
        else:
            loss_strain = torch.full((), float('nan'))

        t_days = t * self.t_std + self.t_mean
        u_creep_hat = (self.creep_displacement_phys(z, t_days) - self.u_mean) / self.u_std
        loss_creep = torch.mean((u - u_creep_hat) ** 2)
        return {'data': loss_data, 'strain': loss_strain, 'creep': loss_creep}

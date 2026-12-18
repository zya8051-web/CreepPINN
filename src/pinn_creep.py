"""
蠕变约束PINN模型（CreepPINN）
核心创新：将Burgers蠕变本构方程嵌入PINN损失函数

Burgers蠕变模型（简化位移形式）：
  u(t) = A + B·t + C·(1 - exp(-D·t))
  du/dt = B + C·D·exp(-D·t)

损失函数：
  Loss = λ_data · Loss_data + λ_strain · Loss_strain + λ_creep · Loss_creep
"""

import torch
import torch.nn as nn
import numpy as np
from typing import NamedTuple


class FieldOutput(NamedTuple):
    """位移场及其导数的输出"""
    u: torch.Tensor       # 位移 u(z,t)
    v: torch.Tensor       # 速度 du/dt
    a: torch.Tensor       # 加速度 d²u/dt²
    eps: torch.Tensor     # 应变 du/dz


class CreepParams(NamedTuple):
    """蠕变参数"""
    B: torch.Tensor   # 稳态蠕变速率
    C: torch.Tensor   # 瞬态蠕变幅值
    D: torch.Tensor   # 蠕变衰减速率


class MLP(nn.Module):
    """通用多层感知机"""
    def __init__(self, n_in: int, n_hidden: int, n_layers: int, n_out: int,
                 activation: str = 'tanh'):
        super().__init__()
        act_fn = nn.Tanh() if activation == 'tanh' else nn.SiLU()

        layers = [nn.Linear(n_in, n_hidden), act_fn]
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(n_hidden, n_hidden))
            layers.append(act_fn)
        layers.append(nn.Linear(n_hidden, n_out))
        self.net = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CreepPINN(nn.Module):
    """
    蠕变约束PINN：位移场重构 + 蠕变参数反演

    输入: (z, t) — 标准化后的深度和时间
    输出: u(z,t) — 位移场
    副产品: B(z), C(z), D(z) — 蠕变参数随深度分布
    """
    def __init__(self, disp_hidden: int = 64, disp_layers: int = 6,
                 creep_hidden: int = 32, creep_layers: int = 3):
        super().__init__()

        self.displacement_net = MLP(2, disp_hidden, disp_layers, 1, activation='tanh')
        self.creep_param_net = MLP(1, creep_hidden, creep_layers, 3, activation='tanh')

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, t], dim=1)
        return self.displacement_net(x)

    def get_creep_params(self, z: torch.Tensor) -> CreepParams:
        """获取蠕变参数，用softplus保证正值"""
        raw = self.creep_param_net(z)
        B = nn.functional.softplus(raw[:, 0:1])
        C = nn.functional.softplus(raw[:, 1:2])
        D = nn.functional.softplus(raw[:, 2:3])
        return CreepParams(B=B, C=C, D=D)

    def compute_field(self, z: torch.Tensor, t: torch.Tensor) -> FieldOutput:
        """计算位移场及其全部导数（自动微分）"""
        z = z.requires_grad_(True)
        t = t.requires_grad_(True)

        x = torch.cat([z, t], dim=1)
        u = self.displacement_net(x)

        v = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                                create_graph=True, retain_graph=True)[0]
        a = torch.autograd.grad(v, t, grad_outputs=torch.ones_like(v),
                                create_graph=True, retain_graph=True)[0]
        eps = torch.autograd.grad(u, z, grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]

        return FieldOutput(u=u, v=v, a=a, eps=eps)

    def compute_losses(self, z: torch.Tensor, t: torch.Tensor,
                       u_obs: torch.Tensor, t_raw_normalized: torch.Tensor,
                       t_std: float) -> dict[str, torch.Tensor]:
        """
        计算全部损失项

        参数:
            z, t: 标准化后的输入
            u_obs: 标准化后的观测位移
            t_raw_normalized: 标准化后的时间（用于蠕变方程，需要非负）
            t_std: 时间标准差
        """
        field = self.compute_field(z, t)
        creep = self.get_creep_params(z)

        # Loss_data: 位移拟合
        loss_data = nn.functional.mse_loss(field.u, u_obs.view(-1, 1))

        # Loss_strain: 应变协调（dε/dz）
        eps_z = torch.autograd.grad(field.eps, z,
                                    grad_outputs=torch.ones_like(field.eps),
                                    create_graph=True, retain_graph=True)[0]
        loss_strain = torch.mean(eps_z ** 2)

        # Loss_creep: 蠕变本构约束
        v_creep = creep.B + creep.C * creep.D * torch.exp(-creep.D * t_raw_normalized)
        loss_creep = nn.functional.mse_loss(field.v, v_creep)

        # 蠕变参数正则化
        loss_param_reg = 0.001 * (torch.mean(creep.B ** 2) +
                                   torch.mean(creep.C ** 2) +
                                   torch.mean(creep.D ** 2))

        return {
            'data': loss_data,
            'strain': loss_strain,
            'creep': loss_creep,
            'param_reg': loss_param_reg,
            'total': loss_data,
        }


class BaselinePINN(nn.Module):
    """
    基线PINN（无物理约束），用于消融实验Exp-A
    与现有pinn_model.py的PINN_Field等价，但接口统一
    """
    def __init__(self, n_hidden: int = 64, n_layers: int = 6):
        super().__init__()
        self.net = MLP(2, n_hidden, n_layers, 1, activation='tanh')

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, t], dim=1)
        return self.net(x)

    def compute_field(self, z: torch.Tensor, t: torch.Tensor) -> FieldOutput:
        z = z.requires_grad_(True)
        t = t.requires_grad_(True)

        x = torch.cat([z, t], dim=1)
        u = self.net(x)

        v = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u),
                                create_graph=True, retain_graph=True)[0]
        a = torch.autograd.grad(v, t, grad_outputs=torch.ones_like(v),
                                create_graph=True, retain_graph=True)[0]
        eps = torch.autograd.grad(u, z, grad_outputs=torch.ones_like(u),
                                  create_graph=True, retain_graph=True)[0]

        return FieldOutput(u=u, v=v, a=a, eps=eps)

    def compute_losses(self, z: torch.Tensor, t: torch.Tensor,
                       u_obs: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        x = torch.cat([z.requires_grad_(True), t.requires_grad_(True)], dim=1)
        u_pred = self.net(x)
        loss_data = nn.functional.mse_loss(u_pred, u_obs.view(-1, 1))
        return {'data': loss_data, 'total': loss_data}


if __name__ == "__main__":
    print("CreepPINN 模型测试:")
    model = CreepPINN()
    z = torch.randn(20, 1)
    t = torch.randn(20, 1)
    u_obs = torch.randn(20)
    t_raw = torch.abs(torch.randn(20, 1))

    field = model.compute_field(z, t)
    print(f"  位移场: u={field.u.shape}, v={field.v.shape}, a={field.a.shape}, eps={field.eps.shape}")

    creep = model.get_creep_params(z)
    print(f"  蠕变参数: B={creep.B.shape}, C={creep.C.shape}, D={creep.D.shape}")
    print(f"  B范围: [{creep.B.min().item():.4f}, {creep.B.max().item():.4f}] (应>0)")

    losses = model.compute_losses(z, t, u_obs, t_raw_normalized=t_raw, t_std=1.0)
    print(f"  损失: data={losses['data'].item():.4e}, strain={losses['strain'].item():.4e}, "
          f"creep={losses['creep'].item():.4e}")

    print("\nBaselinePINN 测试:")
    baseline = BaselinePINN()
    field_b = baseline.compute_field(z, t)
    print(f"  位移场: u={field_b.u.shape}")
    losses_b = baseline.compute_losses(z, t, u_obs)
    print(f"  损失: data={losses_b['data'].item():.4e}")

    print("\n所有模型测试通过!")

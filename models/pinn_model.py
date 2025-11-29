# models/pinn_model.py
import torch
import torch.nn as nn


class PINN(nn.Module):
    """
    简单的 MLP，用时间 t (必要时扩展其他输入) → 健康指标 HI(t)
    """
    def __init__(self, input_dim=1, hidden_dim=64, num_layers=4, output_dim=1):
        super().__init__()
        layers = []
        dim_in = input_dim
        for i in range(num_layers):
            layers.append(nn.Linear(dim_in, hidden_dim))
            layers.append(nn.Tanh())  # Tanh 对连续时间建模比较平滑
            dim_in = hidden_dim
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x shape: (N, input_dim)
        return self.net(x)

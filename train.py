# train.py
import os
import json
import numpy as np
import torch
import torch.nn as nn

from models.pinn_model import PINN


def load_train_data(processed_dir: str):
    t = np.load(os.path.join(processed_dir, "t_train.npy"))
    hi = np.load(os.path.join(processed_dir, "hi_train.npy"))

    with open(os.path.join(processed_dir, "meta_train.json"), "r") as f:
        meta = json.load(f)
    mu = meta["wiener_params"]["mu"]
    sigma = meta["wiener_params"]["sigma"]

    # 转成 torch 张量
    t_tensor = torch.tensor(t, dtype=torch.float32).unsqueeze(-1)  # (N,1)
    hi_tensor = torch.tensor(hi, dtype=torch.float32).unsqueeze(-1)

    mu_tensor = torch.tensor(mu, dtype=torch.float32)
    sigma_tensor = torch.tensor(sigma, dtype=torch.float32)

    return t_tensor, hi_tensor, mu_tensor, sigma_tensor


def compute_data_loss(pred_hi: torch.Tensor,
                      true_hi: torch.Tensor) -> torch.Tensor:
    """
    L_data = MSE
    """
    return torch.mean((pred_hi - true_hi) ** 2)


def compute_physics_loss(pred_hi: torch.Tensor,
                         t: torch.Tensor,
                         mu: torch.Tensor,
                         sigma: torch.Tensor) -> torch.Tensor:
    """
    L_physics: 对 Wiener 过程增量做 NLL
    ΔH ~ N(μΔt, σ^2 Δt)
    """
    hi = pred_hi.squeeze(-1)   # (N,)
    tt = t.squeeze(-1)

    dH = hi[1:] - hi[:-1]
    dt = tt[1:] - tt[:-1]
    dt = torch.clamp(dt, min=1e-6)

    mu_dt = mu * dt
    var_dt = (sigma ** 2) * dt

    # NLL (忽略常数项)
    nll = 0.5 * ((dH - mu_dt) ** 2 / var_dt + torch.log(var_dt))
    return torch.mean(nll)


def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed_dir = "data/processed/train"
    t, hi, mu, sigma = load_train_data(processed_dir)

    t = t.to(device)
    hi = hi.to(device)
    mu = mu.to(device)
    sigma = sigma.to(device)

    model = PINN(input_dim=1, hidden_dim=64, num_layers=4, output_dim=1).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    num_epochs = 2000
    lambda_phys = 0.1  # 物理约束权重，可调

    model.train()
    for epoch in range(1, num_epochs + 1):
        optimizer.zero_grad()

        pred_hi = model(t)  # (N,1)

        loss_data = compute_data_loss(pred_hi, hi)
        loss_phys = compute_physics_loss(pred_hi, t, mu, sigma)
        loss = loss_data + lambda_phys * loss_phys

        loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | "
                  f"L_data={loss_data.item():.6f} "
                  f"L_phys={loss_phys.item():.6f} "
                  f"L_total={loss.item():.6f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/pinn_model.pth")
    print("模型训练完成，并已保存到 checkpoints/pinn_model.pth")


if __name__ == "__main__":
    train_model()

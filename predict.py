# predict.py
import os
import numpy as np
import torch

from models.pinn_model import PINN
from utils.metrics import (
    compute_monotonicity, compute_trend,
    estimate_rul_from_hi, compute_rul_metrics
)


def load_test_data(processed_dir: str):
    t = np.load(os.path.join(processed_dir, "t_test.npy"))
    hi_true = np.load(os.path.join(processed_dir, "hi_test.npy"))
    # 如果你将真实 RUL 另存为 true_rul.npy，可以在此读取
    true_rul_path = os.path.join(processed_dir, "true_rul.npy")
    true_rul = None
    if os.path.exists(true_rul_path):
        true_rul = np.load(true_rul_path)
    return t, hi_true, true_rul


def predict():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed_dir = "data/processed/test"
    t_np, hi_true_np, true_rul = load_test_data(processed_dir)

    t = torch.tensor(t_np, dtype=torch.float32).unsqueeze(-1).to(device)

    model = PINN(input_dim=1, hidden_dim=64, num_layers=4, output_dim=1).to(device)
    model.load_state_dict(torch.load("checkpoints/pinn_model.pth",
                                     map_location=device))
    model.eval()

    with torch.no_grad():
        hi_pred = model(t).cpu().numpy().reshape(-1)

    # 指标计算（HI 维度）
    mono = compute_monotonicity(hi_pred)
    trend = compute_trend(t_np, hi_pred)

    print("========= HI 评价指标 =========")
    print(f"单调性 Monotonicity : {mono:.4f}")
    print(f"趋势性 Trend (corr) : {trend:.4f}")

    # 如果有真实 RUL，则计算 RUL 指标
    if true_rul is not None:
        # 这里只写一个示例：用预测 HI 推一个 RUL 标量
        pred_rul = np.array([estimate_rul_from_hi(t_np, hi_pred)])
        true_rul = np.asarray(true_rul).reshape(-1)

        rmse, mae = compute_rul_metrics(pred_rul, true_rul)

        print("========= RUL 评价指标 =========")
        print(f"RMSE : {rmse:.4f}")
        print(f"MAE  : {mae:.4f}")
    else:
        print("未找到 true_rul.npy，暂不计算 RUL 指标。")

    # 如需可视化，可在此补充 matplotlib 绘图代码


if __name__ == "__main__":
    predict()

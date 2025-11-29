# utils/metrics.py
import numpy as np
from typing import Tuple


def compute_monotonicity(hi: np.ndarray) -> float:
    """
    简单单调性指标：正增量比例
    """
    hi = np.asarray(hi).reshape(-1)
    dH = hi[1:] - hi[:-1]
    num_pos = np.sum(dH >= 0)
    total = len(dH)
    if total == 0:
        return 0.0
    return float(num_pos / total)


def compute_trend(t: np.ndarray, hi: np.ndarray) -> float:
    """
    Pearson 相关系数，衡量 HI 与时间的趋势一致性
    """
    t = np.asarray(t).reshape(-1)
    hi = np.asarray(hi).reshape(-1)
    t_mean = t.mean()
    h_mean = hi.mean()
    cov = np.sum((t - t_mean) * (hi - h_mean))
    std_t = np.sqrt(np.sum((t - t_mean) ** 2)) + 1e-12
    std_h = np.sqrt(np.sum((hi - h_mean) ** 2)) + 1e-12
    corr = cov / (std_t * std_h)
    return float(corr)


def estimate_rul_from_hi(t: np.ndarray,
                         hi: np.ndarray,
                         hi_fail: float = 0.9) -> float:
    """
    简单 RUL 估计：HI 达到某一阈值(相对最大值)时的剩余时间。
    这里只给出一个示例逻辑，你可以根据论文中的阈值策略修改。
    """
    t = np.asarray(t).reshape(-1)
    hi = np.asarray(hi).reshape(-1)

    hi_max = hi.max()
    threshold = hi_fail * hi_max

    idx = np.where(hi >= threshold)[0]
    if len(idx) == 0:
        # 未达到阈值，RUL 视为总剩余
        return float(t[-1] - t[0])
    t_fail = t[idx[0]]
    return float(t[-1] - t_fail)


def compute_rul_metrics(pred_rul: np.ndarray,
                        true_rul: np.ndarray) -> Tuple[float, float]:
    """
    RUL RMSE & MAE
    """
    pred_rul = np.asarray(pred_rul).reshape(-1)
    true_rul = np.asarray(true_rul).reshape(-1)
    diff = pred_rul - true_rul
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    return rmse, mae

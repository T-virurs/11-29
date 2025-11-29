# utils/wiener_mle.py
import numpy as np


def estimate_wiener_params(hi: np.ndarray, t: np.ndarray):
    """
    对 Wiener 退化过程 H(t) 做 μ, σ 的 MLE
    hi: shape (N,)
    t:  shape (N,)
    返回: mu, sigma
    """
    hi = np.asarray(hi).reshape(-1)
    t = np.asarray(t).reshape(-1)

    # 增量
    dH = hi[1:] - hi[0:-1]
    dt = t[1:] - t[0:-1]

    # 防止 0 间隔
    dt = np.clip(dt, 1e-6, None)

    # μ 的 MLE
    mu_hat = np.sum(dH) / np.sum(dt)

    # σ^2 的 MLE
    residual = dH - mu_hat * dt
    sigma2_hat = np.mean((residual ** 2) / dt)
    sigma_hat = np.sqrt(max(sigma2_hat, 1e-12))

    return float(mu_hat), float(sigma_hat)

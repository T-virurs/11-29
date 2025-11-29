# utils/feature_extract.py
import os
import numpy as np
import pywt
from typing import List, Tuple


def window_signal(signal: np.ndarray,
                  window_size: int,
                  step_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    将一维信号切分成多个窗口
    返回: windows (num_win, window_size), t (num_win,)
    """
    N = len(signal)
    windows = []
    indices = []
    i = 0
    while i + window_size <= N:
        windows.append(signal[i:i + window_size])
        indices.append(i + window_size // 2)  # 窗口中心索引
        i += step_size

    windows = np.stack(windows, axis=0)
    indices = np.array(indices, dtype=float)
    # 时间索引归一化 [0,1]
    t = (indices - indices.min()) / (indices.max() - indices.min() + 1e-12)
    return windows, t


def compute_rms(windows: np.ndarray) -> np.ndarray:
    """
    每个窗口的 RMS
    windows: (num_win, window_size)
    """
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    return rms


def compute_wee(windows: np.ndarray,
                wavelet: str = "db4",
                level: int = 3) -> np.ndarray:
    """
    小波包能量熵 WEE
    """
    wees: List[float] = []
    for w in windows:
        wp = pywt.WaveletPacket(data=w, wavelet=wavelet,
                                mode="symmetric", maxlevel=level)
        nodes = wp.get_level(level, order="freq")
        energies = np.array([np.sum(n.data ** 2) for n in nodes])
        total_energy = np.sum(energies) + 1e-12
        p = energies / total_energy
        wee = -np.sum(p * np.log(p + 1e-12))
        wees.append(wee)
    return np.array(wees)


def minmax_norm(x: np.ndarray):
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    denom = xmax - xmin if xmax > xmin else 1.0
    x_norm = (x - xmin) / denom
    return x_norm, xmin, xmax


def minmax_apply(x: np.ndarray, xmin: float, xmax: float):
    denom = xmax - xmin if xmax > xmin else 1.0
    return (x - xmin) / denom


def compute_corr_weight_with_time(feature: np.ndarray, t: np.ndarray) -> float:
    """
    feature: (N,), t: (N,), 计算与时间的 Pearson 相关系数绝对值
    """
    f = feature.reshape(-1)
    tt = t.reshape(-1)
    f_mean = f.mean()
    t_mean = tt.mean()
    cov = np.sum((f - f_mean) * (tt - t_mean))
    std_f = np.sqrt(np.sum((f - f_mean) ** 2)) + 1e-12
    std_t = np.sqrt(np.sum((tt - t_mean) ** 2)) + 1e-12
    corr = cov / (std_f * std_t)
    return float(abs(corr))


def fuse_hi(rms_n: np.ndarray,
            wee_n: np.ndarray,
            w_rms: float,
            w_wee: float) -> np.ndarray:
    """
    按加权融合得到 HI
    这里假定 wee_n 已经过方向调整（如 1 - wee_norm）
    """
    w_sum = w_rms + w_wee + 1e-12
    w_rms_n = w_rms / w_sum
    w_wee_n = w_wee / w_sum
    hi = w_rms_n * rms_n + w_wee_n * wee_n
    return hi

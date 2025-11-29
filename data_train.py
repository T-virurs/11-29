# data_train.py
import os
import json
from typing import List

import numpy as np
import pandas as pd

from utils.feature_extract import (
    window_signal,
    compute_rms,
    compute_wee,
    minmax_norm,
    compute_corr_weight_with_time,
    fuse_hi,
)
from utils.wiener_mle import estimate_wiener_params


ROOT_DIR = "DATA"  # 根目录名，注意区分大小写


def load_bearing_signal(bearing_dir: str,
                        use_vertical: bool = True) -> np.ndarray:
    """
    读取某一个寿命文件夹（例如 DATA/raw/train/Bearing1_1）里
    所有 acc_*.csv 文件，并按文件名排序后拼接成一个长的加速度信号。

    默认使用第 6 列（垂直加速度），如果你想用第 5 列水平加速度，
    把下面的 col_index 从 5 改成 4 即可。
    """
    signals: List[np.ndarray] = []

    csv_files = [f for f in os.listdir(bearing_dir)
                 if f.lower().endswith(".csv") and f.startswith("acc")]
    csv_files = sorted(csv_files)  # 按 acc_00001, acc_00002, ... 顺序

    if not csv_files:
        raise RuntimeError(f"{bearing_dir} 下没有 acc_*.csv 文件。")

    # 选择列索引：0-3 时间，4 水平加速度，5 垂直加速度
    col_index = 5 if use_vertical else 4

    for fname in csv_files:
        fpath = os.path.join(bearing_dir, fname)
        df = pd.read_csv(fpath, header=None)

        if df.shape[1] < 6:
            raise ValueError(f"{fpath} 列数不足 6 列，请检查数据格式。")

        acc = df.iloc[:, col_index].to_numpy(dtype=float)
        signals.append(acc)

    concat_signal = np.concatenate(signals, axis=0)
    return concat_signal


def truncate_before_20g(signal: np.ndarray,
                        threshold_g: float = 20.0) -> np.ndarray:
    """
    对单条寿命信号做 20g 截断：找到第一次 |a| >= 20g 的位置，
    只保留该位置之前的数据。
    """
    abs_sig = np.abs(signal)
    idx = np.where(abs_sig >= threshold_g)[0]
    if len(idx) == 0:
        # 这一条寿命从未达到 20g，则全部保留
        return signal.copy()
    first_idx = idx[0]
    return signal[:first_idx]


def load_train_signal(train_root: str) -> np.ndarray:
    """
    遍历 DATA/raw/train 下的所有 Bearing 文件夹，
    每个寿命单独读取、单独截断到 20g，然后把所有寿命拼接成一条长信号。
    """
    signals_all: List[np.ndarray] = []

    bearing_dirs = [d for d in os.listdir(train_root)
                    if os.path.isdir(os.path.join(train_root, d))]
    bearing_dirs = sorted(bearing_dirs)

    if not bearing_dirs:
        raise RuntimeError(f"{train_root} 下没有任何 Bearing 子文件夹。")

    print("训练集包含的寿命文件夹：", bearing_dirs)

    for bd in bearing_dirs:
        bpath = os.path.join(train_root, bd)
        sig_full = load_bearing_signal(bpath, use_vertical=True)  # 默认垂直加速度
        sig_trunc = truncate_before_20g(sig_full, threshold_g=20.0)
        print(f"{bd}: 原始长度 {len(sig_full)}, 截断后长度 {len(sig_trunc)}")
        signals_all.append(sig_trunc)

    concat_signal = np.concatenate(signals_all, axis=0)
    print("所有寿命拼接后的总长度：", len(concat_signal))
    return concat_signal


def save_processed_data(out_dir: str,
                        t: np.ndarray,
                        hi: np.ndarray,
                        rms_n: np.ndarray,
                        wee_n_adj: np.ndarray,
                        norm_params: dict,
                        mu: float,
                        sigma: float):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "t_train.npy"), t)
    np.save(os.path.join(out_dir, "hi_train.npy"), hi)
    np.save(os.path.join(out_dir, "rms_train.npy"), rms_n)
    np.save(os.path.join(out_dir, "wee_train.npy"), wee_n_adj)

    meta = {
        "norm_params": norm_params,
        "wiener_params": {"mu": mu, "sigma": sigma},
    }
    with open(os.path.join(out_dir, "meta_train.json"), "w") as f:
        json.dump(meta, f, indent=4)


def main():
    raw_train_root = os.path.join(ROOT_DIR, "raw", "train")
    out_dir = os.path.join(ROOT_DIR, "processed", "train")

    # 1) 读取并拼接所有训练寿命的 20g 截断信号
    signal = load_train_signal(raw_train_root)

    # 2) 窗口切分
    window_size = 2560
    step_size = 2560
    windows, t = window_signal(signal, window_size, step_size)

    # 3) 提取 RMS & WEE
    rms = compute_rms(windows)
    wee = compute_wee(windows, wavelet="db4", level=3)

    # 4) 归一化 + 方向调整
    rms_n, rms_min, rms_max = minmax_norm(rms)
    wee_n, wee_min, wee_max = minmax_norm(wee)
    wee_n_adj = 1.0 - wee_n  # 让 WEE 与 RMS 趋势同向

    # 5) 相关系数做权重，融合 HI
    w_rms = compute_corr_weight_with_time(rms_n, t)
    w_wee = compute_corr_weight_with_time(wee_n_adj, t)
    hi = fuse_hi(rms_n, wee_n_adj, w_rms, w_wee)

    # 6) 对 HI 做 Wiener MLE，估计 μ, σ
    mu, sigma = estimate_wiener_params(hi, t)

    # 7) 保存
    norm_params = {
        "rms_min": rms_min,
        "rms_max": rms_max,
        "wee_min": wee_min,
        "wee_max": wee_max,
    }
    save_processed_data(out_dir, t, hi, rms_n, wee_n_adj,
                        norm_params, mu, sigma)

    print("训练数据预处理完成。")
    print(f"μ = {mu:.6f}, σ = {sigma:.6f}")


if __name__ == "__main__":
    main()

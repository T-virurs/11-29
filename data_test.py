# data_test.py
import os
import json
from typing import List

import numpy as np
import pandas as pd

from utils.feature_extract import (
    window_signal,
    compute_rms,
    compute_wee,
    minmax_apply,
    compute_corr_weight_with_time,
    fuse_hi,
)


ROOT_DIR = "DATA"


def load_bearing_signal(bearing_dir: str,
                        use_vertical: bool = True) -> np.ndarray:
    """
    与 data_train.py 一致：读取某一个寿命文件夹里的 acc_*.csv，
    拼接成一个长信号。不做 20g 截断。
    """
    signals: List[np.ndarray] = []

    csv_files = [f for f in os.listdir(bearing_dir)
                 if f.lower().endswith(".csv") and f.startswith("acc")]
    csv_files = sorted(csv_files)

    if not csv_files:
        raise RuntimeError(f"{bearing_dir} 下没有 acc_*.csv 文件。")

    col_index = 5 if use_vertical else 4  # 6列：0-3时间，4水平，5垂直

    for fname in csv_files:
        fpath = os.path.join(bearing_dir, fname)
        df = pd.read_csv(fpath, header=None)
        if df.shape[1] < 6:
            raise ValueError(f"{fpath} 列数不足 6 列，请检查数据格式。")

        acc = df.iloc[:, col_index].to_numpy(dtype=float)
        signals.append(acc)

    concat_signal = np.concatenate(signals, axis=0)
    return concat_signal


def load_test_signal(test_root: str) -> np.ndarray:
    """
    遍历 DATA/raw/test 下的所有 Bearing 文件夹，
    每个寿命单独读取（不截断），然后拼接成一条长信号。
    """
    signals_all: List[np.ndarray] = []

    bearing_dirs = [d for d in os.listdir(test_root)
                    if os.path.isdir(os.path.join(test_root, d))]
    bearing_dirs = sorted(bearing_dirs)

    if not bearing_dirs:
        raise RuntimeError(f"{test_root} 下没有任何 Bearing 子文件夹。")

    print("测试集包含的寿命文件夹：", bearing_dirs)

    for bd in bearing_dirs:
        bpath = os.path.join(test_root, bd)
        sig_full = load_bearing_signal(bpath, use_vertical=True)
        print(f"{bd}: 全寿命长度 {len(sig_full)}")
        signals_all.append(sig_full)

    concat_signal = np.concatenate(signals_all, axis=0)
    print("测试所有寿命拼接后的总长度：", len(concat_signal))
    return concat_signal


def main():
    raw_test_root = os.path.join(ROOT_DIR, "raw", "test")
    train_meta_path = os.path.join(ROOT_DIR, "processed", "train", "meta_train.json")
    out_dir = os.path.join(ROOT_DIR, "processed", "test")

    # 1) 读取训练集的归一化参数
    with open(train_meta_path, "r") as f:
        meta = json.load(f)
    norm_params = meta["norm_params"]
    rms_min = norm_params["rms_min"]
    rms_max = norm_params["rms_max"]
    wee_min = norm_params["wee_min"]
    wee_max = norm_params["wee_max"]

    # 2) 读取并拼接所有测试寿命的信号（不做 20g 截断）
    signal = load_test_signal(raw_test_root)

    # 3) 窗口切分
    window_size = 2560
    step_size = 2560
    windows, t = window_signal(signal, window_size, step_size)

    # 4) 提取 RMS & WEE
    rms = compute_rms(windows)
    wee = compute_wee(windows, wavelet="db4", level=3)

    # 5) 使用训练集统计量做归一化
    rms_n = minmax_apply(rms, rms_min, rms_max)
    wee_n = minmax_apply(wee, wee_min, wee_max)
    wee_n_adj = 1.0 - wee_n

    # 6) 相关系数加权融合 HI
    w_rms = compute_corr_weight_with_time(rms_n, t)
    w_wee = compute_corr_weight_with_time(wee_n_adj, t)
    hi = fuse_hi(rms_n, wee_n_adj, w_rms, w_wee)

    # 7) 保存
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "t_test.npy"), t)
    np.save(os.path.join(out_dir, "hi_test.npy"), hi)
    np.save(os.path.join(out_dir, "rms_test.npy"), rms_n)
    np.save(os.path.join(out_dir, "wee_test.npy"), wee_n_adj)

    print("测试数据预处理完成。")


if __name__ == "__main__":
    main()

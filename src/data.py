from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class DataConfig:
    data_root: str = "data/data_IMDD_OBTB_alignment"
    memory_len: int = 301
    delay: int = int((memory_len - 1) * 0.7)
    num_train: int = int(4e4)
    num_test: int = int(2e4)
    train_batch_size: int = 32
    test_batch_size: int = int(1e4)
    train_shuffle: bool = True
    test_shuffle: bool = False


class WindowedSignalDataset(Dataset):
    def __init__(self, data: np.ndarray, label: np.ndarray) -> None:
        self.data = data.astype(np.float32, copy=False)
        self.label = label.astype(np.float32, copy=False)

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.data[index]), torch.from_numpy(self.label[index])


def format_power(power: float) -> str:
    return f"{power:.2f}".rstrip("0").rstrip(".")


def _build_data_paths(data_root: str, power: float) -> Tuple[str, str]:
    power_key = format_power(power)
    tx_path = os.path.join(data_root, f"tx_train_data_2sps_{power_key}.mat")
    rx_path = os.path.join(data_root, f"rx_train_data_2sps_{power_key}.mat")
    return tx_path, rx_path


def _build_sliding_windows(signal: np.ndarray, window_size: int, count: int) -> np.ndarray:
    windows = np.empty((count, window_size), dtype=np.float32)
    for idx in range(count):
        windows[idx, :] = signal[idx : idx + window_size]
    return windows


def create_dataloaders(power: float, config: DataConfig) -> Tuple[DataLoader, DataLoader]:
    tx_path, rx_path = _build_data_paths(config.data_root, power)
    if not os.path.exists(tx_path):
        raise FileNotFoundError(f"TX data file not found: {tx_path}")
    if not os.path.exists(rx_path):
        raise FileNotFoundError(f"RX data file not found: {rx_path}")

    r_map = np.asarray(loadmat(tx_path)["signal_scal_2sps"], dtype=np.float32)
    training_seq = np.asarray(loadmat(rx_path)["dac_out_2sps"], dtype=np.float32)

    if r_map.ndim == 2:
        r_map = r_map[:, 0]
    if training_seq.ndim == 2:
        training_seq = training_seq[:, 0]

    training_seq = np.convolve(training_seq, np.array([1.0, 1.0], dtype=np.float32), mode="same")
    std = float(np.std(training_seq))
    if std == 0:
        raise ValueError("training_seq std is zero after convolution; cannot normalize.")
    training_seq = training_seq / std

    # r_map = r_map*100
    # training_seq = training_seq*100

    num_all = config.num_train + config.num_test
    if r_map.shape[0] < num_all + config.memory_len:
        raise ValueError(
            f"Insufficient TX samples for windowing: got {r_map.shape[0]}, "
            f"need at least {num_all + config.memory_len}."
        )

    delay = config.delay
    if training_seq.shape[0] < delay + num_all:
        raise ValueError(
            f"Insufficient RX samples for labels: got {training_seq.shape[0]}, "
            f"need at least {delay + num_all}."
        )

    data = _build_sliding_windows(r_map, config.memory_len, num_all)
    label = training_seq[delay : delay + num_all].reshape(-1, 1).astype(np.float32)

    train_dataset = WindowedSignalDataset(data[: config.num_train], label[: config.num_train])
    test_dataset = WindowedSignalDataset(data[config.num_train :], label[config.num_train :])

    train_loader = DataLoader(
        train_dataset,
        shuffle=config.train_shuffle,
        batch_size=config.train_batch_size,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=config.test_shuffle,
        batch_size=config.test_batch_size,
        drop_last=True,
    )
    return train_loader, test_loader


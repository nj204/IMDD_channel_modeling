from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import loadmat

from src.checkpoint_utils import load_residual_ffnn_for_power
from src.data import DataConfig, create_dataloaders, format_power


@dataclass(frozen=True)
class Config:
    powers: Tuple[float, ...] = tuple(np.linspace(0.08, 0.24, 17))
    log_dir: Path = Path("logs")
    checkpoint_prefix: str = "cigar_model_epoch"
    output_dir: Path = Path("logs/cross_power_validation")
    use_cuda_if_available: bool = True
    data: DataConfig = field(
        default_factory=lambda: DataConfig(
            data_root="data/data_IMDD_OBTB_alignment",
            memory_len=301,
            delay=210,
            num_train=2000,
            num_test=6000,
            train_batch_size=64,
            test_batch_size=2000,
            train_shuffle=False,
            test_shuffle=False,
        )
    )


CFG = Config()


def load_model_for_power(power: float, device: torch.device) -> Tuple[torch.nn.Module, Path, int]:
    return load_residual_ffnn_for_power(
        power=power,
        log_dir=CFG.log_dir,
        checkpoint_prefix=CFG.checkpoint_prefix,
        memory_len=CFG.data.memory_len,
        idx_main_tap=CFG.data.delay,
        device=device,
    )


def load_rx_std(power: float) -> float:
    power_key = format_power(power)
    rx_path = Path(CFG.data.data_root) / f"rx_train_data_2sps_{power_key}.mat"
    rx = np.asarray(loadmat(rx_path)["dac_out_2sps"], dtype=np.float64)
    if rx.ndim == 2:
        rx = rx[:, 0]
    return float(np.std(rx.reshape(-1)))


def build_test_batches(powers: Sequence[float]) -> Dict[float, List[Tuple[torch.Tensor, torch.Tensor]]]:
    cache: Dict[float, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for p in powers:
        _, test_loader = create_dataloaders(p, CFG.data)
        cache[p] = [(x, y) for x, y in test_loader]
    return cache


def evaluate_model(
    model: torch.nn.Module,
    batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    model_rx_std: float,
    data_rx_std: float,
    device: torch.device,
) -> Tuple[float, float]:
    se_sum = 0.0
    sig_sum = 0.0
    n_sum = 0
    with torch.no_grad():
        for x, y in batches:
            x = x.to(device)
            y = y.to(device)
            pred = model(x) * model_rx_std
            target = y * data_rx_std
            diff = pred - target
            se_sum += float(torch.sum(diff * diff).item())
            sig_sum += float(torch.sum(target * target).item())
            n_sum += int(target.numel())

    mse = se_sum / max(n_sum, 1)
    signal_power = sig_sum / max(n_sum, 1)
    snr = 10.0 * np.log10(signal_power / max(mse, 1e-12))
    return float(mse), float(snr)


def save_matrix_csv(path: Path, matrix: np.ndarray, powers: Sequence[float]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        header = ["model_power\\data_power"] + [format_power(p) for p in powers]
        writer.writerow(header)
        for i, p in enumerate(powers):
            writer.writerow([format_power(p)] + [f"{v:.10f}" for v in matrix[i]])


def plot_heatmaps(powers: Sequence[float], mse_mat: np.ndarray, snr_mat: np.ndarray, output_path: Path) -> None:
    labels = [format_power(p) for p in powers]
    mse_log = np.log10(np.maximum(mse_mat, 1e-12))

    plt.figure(figsize=(13, 5))

    ax1 = plt.subplot(1, 2, 1)
    im1 = ax1.imshow(snr_mat, origin="lower", aspect="auto", interpolation="nearest", cmap="viridis")
    ax1.set_title("Cross Validation SNR (Raw Scale, dB)")
    ax1.set_xlabel("Data power")
    ax1.set_ylabel("Model power")
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax1.set_yticks(np.arange(len(labels)))
    ax1.set_yticklabels(labels, fontsize=7)
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label("SNR (dB)")

    ax2 = plt.subplot(1, 2, 2)
    im2 = ax2.imshow(mse_log, origin="lower", aspect="auto", interpolation="nearest", cmap="magma")
    ax2.set_title("Cross Validation log10(MSE, Raw Scale)")
    ax2.set_xlabel("Data power")
    ax2.set_ylabel("Model power")
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax2.set_yticks(np.arange(len(labels)))
    ax2.set_yticklabels(labels, fontsize=7)
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label("log10(MSE)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    powers = sorted(CFG.powers)
    device = torch.device("cuda" if (CFG.use_cuda_if_available and torch.cuda.is_available()) else "cpu")
    CFG.output_dir.mkdir(parents=True, exist_ok=True)

    test_batches = build_test_batches(powers)
    rx_std_map = {p: load_rx_std(p) for p in powers}
    n = len(powers)
    mse_mat = np.zeros((n, n), dtype=np.float64)
    snr_mat = np.zeros((n, n), dtype=np.float64)

    for i, model_power in enumerate(powers):
        model, ckpt, epoch = load_model_for_power(model_power, device)
        print(
            f"[model={format_power(model_power)}] epoch={epoch} "
            f"std={rx_std_map[model_power]:.6f} ckpt={ckpt}"
        )

        for j, data_power in enumerate(powers):
            mse, snr = evaluate_model(
                model,
                test_batches[data_power],
                model_rx_std=rx_std_map[model_power],
                data_rx_std=rx_std_map[data_power],
                device=device,
            )
            mse_mat[i, j] = mse
            snr_mat[i, j] = snr
            print(
                f"  data={format_power(data_power):>4} "
                f"mse={mse:.6e} snr={snr:.3f} dB"
            )

    mse_csv = CFG.output_dir / "cross_mse_matrix.csv"
    snr_csv = CFG.output_dir / "cross_snr_matrix.csv"
    fig_png = CFG.output_dir / "cross_validation_heatmaps.png"

    save_matrix_csv(mse_csv, mse_mat, powers)
    save_matrix_csv(snr_csv, snr_mat, powers)
    plot_heatmaps(powers, mse_mat, snr_mat, fig_png)

    print("Done.")
    print("Outputs:")
    print(f"  {mse_csv}")
    print(f"  {snr_csv}")
    print(f"  {fig_png}")


if __name__ == "__main__":
    main()

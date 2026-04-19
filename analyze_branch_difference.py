from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.checkpoint_utils import load_residual_ffnn_for_power
from src.data import format_power


@dataclass(frozen=True)
class Config:
    powers: Tuple[float, ...] = tuple(np.linspace(0.08, 0.24, 17))
    log_dir: Path = Path("logs")
    checkpoint_prefix: str = "cigar_model_epoch"
    output_dir: Path = Path("logs/branch_analysis")
    memory_len: int = 301
    idx_main_tap: int = 210
    use_cuda_if_available: bool = True


CFG = Config()

def load_linear_weight(power: float, device: torch.device) -> Tuple[np.ndarray, Path, int]:
    model, ckpt, epoch = load_residual_ffnn_for_power(
        power=power,
        log_dir=CFG.log_dir,
        checkpoint_prefix=CFG.checkpoint_prefix,
        memory_len=CFG.memory_len,
        idx_main_tap=CFG.idx_main_tap,
        device=device,
    )

    w = model.residual.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
    return w, ckpt, epoch


def plot_weight_compare(powers: Sequence[float], weights: np.ndarray, output_path: Path) -> None:
    tap_idx = np.arange(weights.shape[1], dtype=int)
    plt.figure(figsize=(10, 5))
    for i, p in enumerate(powers):
        plt.plot(tap_idx, weights[i], lw=0.9, label=f"p={format_power(float(p))}")
    plt.axvline(CFG.idx_main_tap, color="k", lw=0.8, alpha=0.4, linestyle="--", label="main tap")
    plt.xlabel("Tap index")
    plt.ylabel("Weight")
    plt.title("Linear Branch Weight Vectors")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_weight_fft_logmag_compare(powers: Sequence[float], weights: np.ndarray, output_path: Path) -> None:
    n = weights.shape[1]
    freq = np.fft.rfftfreq(n=n, d=1.0)
    plt.figure(figsize=(10, 5))
    for i, p in enumerate(powers):
        spec = np.fft.rfft(weights[i])
        logmag = 20.0 * np.log10(np.abs(spec) + 1e-12)
        plt.plot(freq, logmag, lw=0.9, label=f"p={format_power(float(p))}")
    plt.xlabel("Normalized frequency (cycles/sample)")
    plt.ylabel("Log magnitude (dB)")
    plt.title("FFT Log-Magnitude of Linear Branch Weights")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    device = torch.device("cuda" if (CFG.use_cuda_if_available and torch.cuda.is_available()) else "cpu")
    powers = sorted(CFG.powers)
    CFG.output_dir.mkdir(parents=True, exist_ok=True)

    weight_list: List[np.ndarray] = []
    for power in powers:
        w, ckpt, epoch = load_linear_weight(power, device)
        weight_list.append(w)
        print(f"power={format_power(power):>4} | epoch={epoch:>3} | checkpoint={ckpt}")

    weights = np.vstack(weight_list)

    fig_weight = CFG.output_dir / "linear_branch_weight_compare.png"
    fig_fft = CFG.output_dir / "linear_branch_weight_fft_logmag_compare.png"

    plot_weight_compare(powers, weights, fig_weight)
    plot_weight_fft_logmag_compare(powers, weights, fig_fft)

    print("Done.")
    print("Outputs:")
    print(f"  {fig_weight}")
    print(f"  {fig_fft}")


if __name__ == "__main__":
    main()

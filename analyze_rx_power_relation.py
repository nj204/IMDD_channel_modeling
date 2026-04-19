from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from src.alignment import align_rx_fractional_delay


@dataclass(frozen=True)
class Config:
    data_root: Path = Path("data/data_IMDD_OBTB_alignment")
    amplitudes: Tuple[float, ...] = tuple(np.linspace(0.08, 0.24, 17))
    delay: int = 210
    max_lag: int = 400
    time_length: int = 200
    time_plot_count: int = 6
    out_dir: Path = Path("logs/amplitude_relation")
    show: bool = True


CFG = Config()


def format_amplitude(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def load_vector(mat_path: Path, key: str) -> np.ndarray:
    data = np.asarray(loadmat(mat_path)[key], dtype=np.float64)
    if data.ndim == 2 and 1 in data.shape:
        data = data.reshape(-1)
    elif data.ndim == 2:
        data = data[:, 0]
    return data.reshape(-1)


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def load_all_data(data_root: Path, amplitudes: Sequence[float]) -> Dict[float, Tuple[np.ndarray, np.ndarray]]:
    data: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    for amp in amplitudes:
        key = format_amplitude(amp)
        tx = load_vector(data_root / f"tx_train_data_2sps_{key}.mat", "signal_scal_2sps")
        rx = load_vector(data_root / f"rx_train_data_2sps_{key}.mat", "dac_out_2sps")
        data[amp] = (tx, rx)
    return data


def select_time_plot_amplitudes(amplitudes: Sequence[float], count: int) -> List[float]:
    if count >= len(amplitudes):
        return list(amplitudes)
    idx = np.linspace(0, len(amplitudes) - 1, count, dtype=int)
    return [amplitudes[i] for i in np.unique(idx)]


def main() -> None:
    amplitudes = sorted(CFG.amplitudes)
    all_data = load_all_data(CFG.data_root, amplitudes)
    CFG.out_dir.mkdir(parents=True, exist_ok=True)

    common_len = min(min(len(tx), len(rx) - CFG.delay) for tx, rx in all_data.values())
    if common_len <= 0:
        raise ValueError("No usable samples. Check CFG.delay and data lengths.")

    ref_amp = amplitudes[0]
    ref_tx = all_data[ref_amp][0][:common_len]
    base_ref = ref_tx / ref_amp

    raw_rx_map: Dict[float, np.ndarray] = {}
    tx_crop_map: Dict[float, np.ndarray] = {}
    for amp in amplitudes:
        tx, rx = all_data[amp]
        tx_crop_map[amp] = tx[:common_len]
        raw_rx_map[amp] = rx[CFG.delay : CFG.delay + common_len]

    aligned_rx_map, shifts, seg_start, seg_end = align_rx_fractional_delay(
        raw_rx_map=raw_rx_map,
        amplitudes=amplitudes,
        ref_amp=ref_amp,
        max_lag=CFG.max_lag,
    )
    analysis_len = seg_end - seg_start
    if analysis_len <= 0:
        raise ValueError("Alignment produced empty valid region.")

    metrics = {
        "amplitude": [],
        "rx_rms": [],
        "rx_rms_over_amp": [],
        "gain_tx_to_rx": [],
        "corr_tx_rx": [],
        "max_abs_txbase_diff": [],
        "estimated_shift": [],
    }

    for amp in amplitudes:
        tx = tx_crop_map[amp][seg_start:seg_end]
        rx_aligned = aligned_rx_map[amp][seg_start:seg_end]
        tx_base = tx / amp

        tx_energy = float(np.dot(tx, tx))
        metrics["amplitude"].append(amp)
        metrics["rx_rms"].append(float(np.sqrt(np.mean(rx_aligned**2))))
        metrics["rx_rms_over_amp"].append(float(np.sqrt(np.mean((rx_aligned / amp) ** 2))))
        metrics["gain_tx_to_rx"].append(float(np.dot(tx, rx_aligned) / tx_energy) if tx_energy > 0 else float("nan"))
        metrics["corr_tx_rx"].append(safe_corr(tx, rx_aligned))
        metrics["max_abs_txbase_diff"].append(float(np.max(np.abs(tx_base - base_ref[seg_start:seg_end]))))
        metrics["estimated_shift"].append(shifts[amp])

    relation_png = CFG.out_dir / "rx_relation_vs_amplitude.png"
    plt.figure(figsize=(10, 8))

    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(metrics["amplitude"], metrics["rx_rms"], marker="o")
    ax1.set_title("RX RMS vs Amplitude")
    ax1.set_xlabel("Amplitude")
    ax1.set_ylabel("RX RMS")
    ax1.grid(alpha=0.3)

    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(metrics["amplitude"], metrics["rx_rms_over_amp"], marker="o", color="tab:green")
    ax2.set_title("RX RMS / Amplitude")
    ax2.set_xlabel("Amplitude")
    ax2.set_ylabel("RX RMS / Amplitude")
    ax2.grid(alpha=0.3)

    ax3 = plt.subplot(2, 2, 3)
    ax3.plot(metrics["amplitude"], metrics["gain_tx_to_rx"], marker="o", color="tab:red", label="Gain")
    ax3.plot(metrics["amplitude"], metrics["corr_tx_rx"], marker="s", color="tab:orange", label="Corr")
    ax3.set_title("Gain / Corr vs Amplitude")
    ax3.set_xlabel("Amplitude")
    ax3.set_ylabel("Value")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    ax4 = plt.subplot(2, 2, 4)
    ax4.plot(metrics["amplitude"], metrics["estimated_shift"], marker="o", color="tab:purple")
    ax4.set_title("Estimated Fractional Shift")
    ax4.set_xlabel("Amplitude")
    ax4.set_ylabel("Shift (samples)")
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(relation_png, dpi=150)
    plt.close()

    time_png = CFG.out_dir / "rx_time_domain_compare.png"
    show_amps = select_time_plot_amplitudes(amplitudes, max(1, CFG.time_plot_count))
    time_len = min(max(1, CFG.time_length), analysis_len)
    t = np.arange(time_len)

    plt.figure(figsize=(10, 5))
    for amp in show_amps:
        y = aligned_rx_map[amp][seg_start:seg_end]
        plt.plot(t, y[:time_len], lw=1.0, label=f"a={format_amplitude(amp)}")
    plt.title(f"RX Time-Domain Comparison (aligned, first {time_len} samples)")
    plt.xlabel("Sample index")
    plt.ylabel("RX value")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(time_png, dpi=150)
    if CFG.show:
        plt.show()
    else:
        plt.close()

    dist_png = CFG.out_dir / "rx_level_distribution.png"
    hist_bins = 200
    all_vals = np.concatenate([aligned_rx_map[amp][seg_start:seg_end] for amp in amplitudes])
    vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
    edges = np.linspace(vmin, vmax, hist_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    plt.figure(figsize=(10, 5))
    for amp in amplitudes:
        y = aligned_rx_map[amp][seg_start:seg_end]
        hist, _ = np.histogram(y, bins=edges, density=True)
        plt.plot(centers, hist, lw=1.0, label=f"a={format_amplitude(amp)}")
    plt.title("RX Level Distribution Curves (aligned)")
    plt.xlabel("RX level")
    plt.ylabel("Probability density")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig(dist_png, dpi=150)
    if CFG.show:
        plt.show()
    else:
        plt.close()

    csv_path = CFG.out_dir / "rx_amplitude_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "amplitude",
            "rx_rms",
            "rx_rms_over_amp",
            "gain_tx_to_rx",
            "corr_tx_rx",
            "max_abs_txbase_diff",
            "estimated_shift_samples",
        ])
        for i in range(len(amplitudes)):
            writer.writerow([
                f"{metrics['amplitude'][i]:.6f}",
                f"{metrics['rx_rms'][i]:.10f}",
                f"{metrics['rx_rms_over_amp'][i]:.10f}",
                f"{metrics['gain_tx_to_rx'][i]:.10f}",
                f"{metrics['corr_tx_rx'][i]:.10f}",
                f"{metrics['max_abs_txbase_diff'][i]:.10f}",
                f"{metrics['estimated_shift'][i]:.10f}",
            ])

    print(f"Done. common_len={common_len}, analysis_len={analysis_len}, delay={CFG.delay}")
    print(f"Reference amplitude for alignment: {format_amplitude(ref_amp)}")
    print(f"Outputs:\n  {relation_png}\n  {time_png}\n  {dist_png}\n  {csv_path}")


if __name__ == "__main__":
    main()

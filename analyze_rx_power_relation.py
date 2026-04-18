from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import correlate, correlation_lags


def format_amplitude(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def parse_amplitudes(text: str) -> List[float]:
    values = [float(p.strip()) for p in text.split(",") if p.strip()]
    if not values:
        raise ValueError("No valid amplitudes found.")
    if any(v == 0.0 for v in values):
        raise ValueError("Amplitude cannot be zero.")
    return sorted(values)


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
        tx_path = data_root / f"tx_train_data_2sps_{key}.mat"
        rx_path = data_root / f"rx_train_data_2sps_{key}.mat"
        if not tx_path.exists() or not rx_path.exists():
            raise FileNotFoundError(f"Missing file for amplitude={amp}: {tx_path} / {rx_path}")
        tx = load_vector(tx_path, "signal_scal_2sps")
        rx = load_vector(rx_path, "dac_out_2sps")
        data[amp] = (tx, rx)
    return data


def select_time_plot_amplitudes(amplitudes: Sequence[float], count: int) -> List[float]:
    if count >= len(amplitudes):
        return list(amplitudes)
    idx = np.linspace(0, len(amplitudes) - 1, count, dtype=int)
    return [amplitudes[i] for i in np.unique(idx)]


def apply_fractional_shift(x: np.ndarray, shift: float) -> np.ndarray:
    # y[t] = x[t - shift], with NaN padding outside valid support.
    t = np.arange(x.size, dtype=np.float64)
    src = t - shift
    return np.interp(src, t, x, left=np.nan, right=np.nan)


def estimate_shift_to_ref(sig: np.ndarray, ref: np.ndarray, max_lag: int) -> float:
    corr = correlate(sig, ref, mode="full", method="fft")
    lags = correlation_lags(sig.size, ref.size, mode="full")

    valid = np.abs(lags) <= max_lag
    if not np.any(valid):
        return 0.0
    cand_idx = np.flatnonzero(valid)
    local = np.abs(corr[cand_idx])
    peak_idx = cand_idx[int(np.argmax(local))]

    lag = float(lags[peak_idx])
    frac = 0.0
    if 0 < peak_idx < corr.size - 1:
        y0 = float(np.abs(corr[peak_idx - 1]))
        y1 = float(np.abs(corr[peak_idx]))
        y2 = float(np.abs(corr[peak_idx + 1]))
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = 0.5 * (y0 - y2) / denom
            frac = float(np.clip(frac, -1.0, 1.0))

    raw = lag + frac
    # Resolve lag-sign ambiguity by whichever shift gives higher correlation.
    candidates = [-raw, raw]
    best_shift = 0.0
    best_score = -np.inf
    for shift in candidates:
        shifted = apply_fractional_shift(sig, shift)
        mask = np.isfinite(shifted)
        if np.count_nonzero(mask) < 10:
            continue
        score = abs(safe_corr(shifted[mask], ref[mask]))
        if score > best_score:
            best_score = score
            best_shift = float(shift)
    return best_shift


def longest_true_segment(mask: np.ndarray) -> Tuple[int, int]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0, 0
    starts = [int(idx[0])]
    ends: List[int] = []
    for i in range(1, idx.size):
        if idx[i] != idx[i - 1] + 1:
            ends.append(int(idx[i - 1]) + 1)
            starts.append(int(idx[i]))
    ends.append(int(idx[-1]) + 1)
    lengths = [e - s for s, e in zip(starts, ends)]
    best = int(np.argmax(lengths))
    return starts[best], ends[best]


def align_rx_fractional_delay(
    raw_rx_map: Dict[float, np.ndarray],
    amplitudes: Sequence[float],
    ref_amp: float,
    max_lag: int,
) -> Tuple[Dict[float, np.ndarray], Dict[float, float], int, int]:
    """
    Estimate sub-sample delays across amplitudes and apply fractional-delay compensation.

    Returns:
      aligned_rx_map: compensated RX per amplitude
      shifts: estimated shift (samples) per amplitude
      seg_start, seg_end: longest common valid segment after interpolation
    """
    norm_rx_map: Dict[float, np.ndarray] = {amp: raw_rx_map[amp] / amp for amp in amplitudes}
    ref_norm_rx = norm_rx_map[ref_amp]

    shifts: Dict[float, float] = {}
    aligned_rx_map: Dict[float, np.ndarray] = {}
    for amp in amplitudes:
        if amp == ref_amp:
            shift = 0.0
        else:
            shift = estimate_shift_to_ref(norm_rx_map[amp], ref_norm_rx, max_lag=max(1, max_lag))
        shifts[amp] = shift
        aligned_rx_map[amp] = apply_fractional_shift(raw_rx_map[amp], shift)

    valid_mask = np.ones(ref_norm_rx.size, dtype=bool)
    for amp in amplitudes:
        valid_mask &= np.isfinite(aligned_rx_map[amp])

    seg_start, seg_end = longest_true_segment(valid_mask)
    return aligned_rx_map, shifts, seg_start, seg_end


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze RX-amplitude relation when TX is one base signal scaled by amplitude."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/data_IMDD_OBTB"))
    parser.add_argument(
        "--amplitudes",
        type=str,
        default=",".join([f"{p:.2f}" for p in np.linspace(0.08, 0.24, 17)]),
        help="Comma-separated amplitudes, e.g. 0.08,0.09,...,0.24",
    )
    parser.add_argument("--delay", type=int, default=210, help="RX alignment delay")
    parser.add_argument("--max-lag", type=int, default=400, help="Max lag for cross-correlation delay search")
    parser.add_argument("--time-length", type=int, default=2000, help="Samples shown in RX time-domain comparison")
    parser.add_argument("--time-plot-count", type=int, default=6, help="Number of amplitudes shown in time-domain plot")
    parser.add_argument("--out-dir", type=Path, default=Path("logs/amplitude_relation"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    amplitudes = parse_amplitudes(args.amplitudes)
    all_data = load_all_data(args.data_root, amplitudes)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    common_len = min(min(len(tx), len(rx) - args.delay) for tx, rx in all_data.values())
    if common_len <= 0:
        raise ValueError("Invalid common aligned length. Check data lengths and --delay.")

    # Use smallest amplitude as reference to recover shared base TX: s[n] = tx[n] / amplitude.
    ref_amp = amplitudes[0]
    ref_tx = all_data[ref_amp][0][:common_len]
    base_ref = ref_tx / ref_amp

    raw_rx_map: Dict[float, np.ndarray] = {}
    tx_crop_map: Dict[float, np.ndarray] = {}
    for amp in amplitudes:
        tx, rx = all_data[amp]
        tx_crop = tx[:common_len]
        rx_aligned = rx[args.delay : args.delay + common_len]
        tx_crop_map[amp] = tx_crop
        raw_rx_map[amp] = rx_aligned

    # Sub-sample delay estimation + fractional-delay compensation.
    aligned_rx_map, shifts, seg_start, seg_end = align_rx_fractional_delay(
        raw_rx_map=raw_rx_map,
        amplitudes=amplitudes,
        ref_amp=ref_amp,
        max_lag=args.max_lag,
    )
    analysis_len = seg_end - seg_start
    if analysis_len <= 10:
        raise ValueError("Too few valid aligned samples after fractional-delay alignment.")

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

        tx_base = tx_crop_map[amp][seg_start:seg_end] / amp
        tx_energy = float(np.dot(tx, tx))

        metrics["amplitude"].append(amp)
        metrics["rx_rms"].append(float(np.sqrt(np.mean(rx_aligned**2))))
        metrics["rx_rms_over_amp"].append(float(np.sqrt(np.mean((rx_aligned / amp) ** 2))))
        metrics["gain_tx_to_rx"].append(float(np.dot(tx, rx_aligned) / tx_energy) if tx_energy > 0 else float("nan"))
        metrics["corr_tx_rx"].append(safe_corr(tx, rx_aligned))
        metrics["max_abs_txbase_diff"].append(float(np.max(np.abs(tx_base - base_ref[seg_start:seg_end]))))
        metrics["estimated_shift"].append(shifts[amp])

    # Plot 1: amplitude-relation curves.
    relation_png = args.out_dir / "rx_relation_vs_amplitude.png"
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

    # Plot 2: RX time-domain comparison for selected amplitudes.
    time_png = args.out_dir / "rx_time_domain_compare.png"
    show_amps = select_time_plot_amplitudes(amplitudes, max(1, args.time_plot_count))
    time_len = min(max(1, args.time_length), analysis_len)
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
    if args.show:
        plt.show()
    else:
        plt.close()

    # CSV summary.
    csv_path = args.out_dir / "rx_amplitude_summary.csv"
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

    print(f"Done. common_len={common_len}, delay={args.delay}, analysis_len={analysis_len}")
    print(f"Reference amplitude for alignment: {format_amplitude(ref_amp)}")
    print(f"TX base consistency max error: {max(metrics['max_abs_txbase_diff']):.6e}")
    print("Outputs:")
    print(f"  {relation_png}")
    print(f"  {time_png}")
    print(f"  {csv_path}")

    if args.show:
        img1 = plt.imread(relation_png)
        img2 = plt.imread(time_png)
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(img1)
        plt.axis("off")
        plt.title(relation_png.name)
        plt.subplot(1, 2, 2)
        plt.imshow(img2)
        plt.axis("off")
        plt.title(time_png.name)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()

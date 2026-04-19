from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.signal import correlate, correlation_lags


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _apply_fractional_shift(x: np.ndarray, shift: float) -> np.ndarray:
    t = np.arange(x.size, dtype=np.float64)
    src = t - shift
    return np.interp(src, t, x, left=np.nan, right=np.nan)


def _estimate_shift_to_ref(sig: np.ndarray, ref: np.ndarray, max_lag: int) -> float:
    corr = correlate(sig, ref, mode="full", method="fft")
    lags = correlation_lags(sig.size, ref.size, mode="full")

    valid = np.abs(lags) <= max_lag
    if not np.any(valid):
        return 0.0

    candidate_idx = np.flatnonzero(valid)
    peak_idx = candidate_idx[int(np.argmax(np.abs(corr[candidate_idx])))]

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
    best_shift = 0.0
    best_score = -np.inf
    for shift in (-raw, raw):
        shifted = _apply_fractional_shift(sig, shift)
        mask = np.isfinite(shifted)
        if np.count_nonzero(mask) < 10:
            continue
        score = abs(_safe_corr(shifted[mask], ref[mask]))
        if score > best_score:
            best_score = score
            best_shift = float(shift)
    return best_shift


def _longest_true_segment(mask: np.ndarray) -> Tuple[int, int]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0, 0

    starts = [int(idx[0])]
    ends = []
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
    max_lag: int = 400,
) -> Tuple[Dict[float, np.ndarray], Dict[float, float], int, int]:
    norm_rx_map = {amp: raw_rx_map[amp] / amp for amp in amplitudes}
    ref_norm_rx = norm_rx_map[ref_amp]

    shifts: Dict[float, float] = {}
    aligned_rx_map: Dict[float, np.ndarray] = {}
    for amp in amplitudes:
        shift = 0.0 if amp == ref_amp else _estimate_shift_to_ref(norm_rx_map[amp], ref_norm_rx, max_lag=max_lag)
        shifts[amp] = shift
        aligned_rx_map[amp] = _apply_fractional_shift(raw_rx_map[amp], shift)

    valid_mask = np.ones(ref_norm_rx.size, dtype=bool)
    for amp in amplitudes:
        valid_mask &= np.isfinite(aligned_rx_map[amp])

    seg_start, seg_end = _longest_true_segment(valid_mask)
    return aligned_rx_map, shifts, seg_start, seg_end


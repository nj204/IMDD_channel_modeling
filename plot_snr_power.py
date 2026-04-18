from __future__ import annotations

import ast
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np

# Default experiment config
DATA_FILE = "DNN1_snrs.txt"
SHOW_LEGEND = True
SAVE_FIG = False
SAVE_PATH = "snr_power.png"
POWER_LABELS = [f"{p:.2f}" for p in np.linspace(0.08, 0.24, 17)]

def load_snr_power(file_path: str) -> List[np.ndarray]:
    raw = Path(file_path).read_text(encoding="utf-8").strip()
    data = ast.literal_eval(raw)
    return [np.asarray(item, dtype=float).reshape(-1) for item in data]


def plot_snr_power(series_list: List[np.ndarray]) -> None:
    plt.figure(figsize=(10, 6))
    for idx, series in enumerate(series_list):
        steps = np.arange(len(series))
        label = POWER_LABELS[idx] if idx < len(POWER_LABELS) else str(idx)
        plt.plot(steps, series, lw=1.0, label=f"power={label}")

    plt.title("SNR Curves")
    plt.xlabel("Evaluation step")
    plt.ylabel("SNR (dB)")
    plt.grid(alpha=0.25)
    if SHOW_LEGEND:
        plt.legend(loc="best", fontsize=8, ncol=2)
    plt.tight_layout()

    if SAVE_FIG:
        plt.savefig(SAVE_PATH, dpi=150)
        print(f"Figure saved to: {SAVE_PATH}")

    plt.show()


def main() -> None:
    series_list = load_snr_power(DATA_FILE)
    plot_snr_power(series_list)


if __name__ == "__main__":
    main()

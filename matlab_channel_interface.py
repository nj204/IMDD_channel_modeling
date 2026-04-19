from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from scipy.io import loadmat

from src.data import format_power
from src.model import ResidualFFNN

# ===== Default constants (for MATLAB-callable lightweight interface) =====
DEFAULT_POWER = 0.16
DEFAULT_LOG_DIR = Path("logs")
DEFAULT_DATA_ROOT = Path("data/data_IMDD_OBTB_alignment")
DEFAULT_CHECKPOINT_PREFIX = "cigar_model_epoch"
DEFAULT_MEMORY_LEN = 301
DEFAULT_DELAY = int((DEFAULT_MEMORY_LEN - 1) * 0.7)  # 210
DEFAULT_USE_CUDA_IF_AVAILABLE = True
DEFAULT_OUTPUT_MODE = "same"  # "same" or "valid"
DEFAULT_SAME_PAD_MODE = "edge"  # "edge" or "zero"
DEFAULT_DENORMALIZE_OUTPUT = True
DEFAULT_INFERENCE_BATCH_SIZE = 8192
DEFAULT_RX_KEY = "dac_out_2sps"
DEFAULT_TX_KEY = "signal_scal_2sps"
DEFAULT_DEMO_SAMPLE_COUNT = 4096


@dataclass(frozen=True)
class ChannelSimConfig:
    power: float = DEFAULT_POWER
    log_dir: Path = DEFAULT_LOG_DIR
    data_root: Path = DEFAULT_DATA_ROOT
    checkpoint_prefix: str = DEFAULT_CHECKPOINT_PREFIX
    memory_len: int = DEFAULT_MEMORY_LEN
    delay: int = DEFAULT_DELAY
    use_cuda_if_available: bool = DEFAULT_USE_CUDA_IF_AVAILABLE
    output_mode: str = DEFAULT_OUTPUT_MODE
    same_pad_mode: str = DEFAULT_SAME_PAD_MODE
    denormalize_output: bool = DEFAULT_DENORMALIZE_OUTPUT
    inference_batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE


DEFAULT_CONFIG = ChannelSimConfig()

_MODEL_CACHE: Dict[Tuple[float, str, str, int, int, bool], Tuple[ResidualFFNN, torch.device, Path, int]] = {}
_RX_STD_CACHE: Dict[Tuple[float, str], float] = {}


def _parse_epoch(file_name: str, prefix: str) -> int:
    match = re.match(rf"^{re.escape(prefix)}(\d+)\.pth$", file_name)
    return int(match.group(1)) if match else -1


def _flatten_vector(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2 and 1 in arr.shape:
        return arr.reshape(-1)
    return arr.reshape(-1)


def _load_mat_vector(mat_path: Path, key: str) -> np.ndarray:
    data = np.asarray(loadmat(mat_path)[key], dtype=np.float64)
    return _flatten_vector(data)


def _list_available_powers(log_dir: Path, checkpoint_prefix: str) -> list:
    powers = []
    for path in sorted(log_dir.glob("power_*")):
        if not path.is_dir():
            continue
        if not list(path.glob(f"{checkpoint_prefix}*.pth")):
            continue
        tag = path.name.replace("power_", "").replace("p", ".")
        try:
            powers.append(float(tag))
        except ValueError:
            continue
    return sorted(set(powers))


def _find_latest_checkpoint(power: float, config: ChannelSimConfig) -> Tuple[Path, int]:
    power_tag = format_power(power).replace(".", "p")
    power_dir = config.log_dir / f"power_{power_tag}"
    files = list(power_dir.glob(f"{config.checkpoint_prefix}*.pth"))
    if not files:
        available = _list_available_powers(config.log_dir, config.checkpoint_prefix)
        raise FileNotFoundError(
            f"No checkpoints found in: {power_dir}. "
            f"Available powers: {available}"
        )
    files_sorted = sorted(files, key=lambda path: _parse_epoch(path.name, config.checkpoint_prefix))
    ckpt = files_sorted[-1]
    return ckpt, _parse_epoch(ckpt.name, config.checkpoint_prefix)


def _select_device(config: ChannelSimConfig) -> torch.device:
    use_cuda = config.use_cuda_if_available and torch.cuda.is_available()
    return torch.device("cuda" if use_cuda else "cpu")


def _load_model_for_power(power: float, config: ChannelSimConfig) -> Tuple[ResidualFFNN, torch.device, Path, int]:
    key = (
        float(power),
        str(config.log_dir.resolve()),
        config.checkpoint_prefix,
        int(config.memory_len),
        int(config.delay),
        bool(config.use_cuda_if_available),
    )
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    device = _select_device(config)
    ckpt, epoch = _find_latest_checkpoint(power, config)
    model = ResidualFFNN(memory_len=config.memory_len, idx_main_tap=config.delay).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    cached = (model, device, ckpt, epoch)
    _MODEL_CACHE[key] = cached
    return cached


def _load_rx_std(power: float, config: ChannelSimConfig) -> float:
    key = (float(power), str(config.data_root.resolve()))
    if key in _RX_STD_CACHE:
        return _RX_STD_CACHE[key]

    power_tag = format_power(power)
    rx_path = config.data_root / f"rx_train_data_2sps_{power_tag}.mat"
    if not rx_path.exists():
        raise FileNotFoundError(f"RX data file not found for de-normalization: {rx_path}")

    rx = _load_mat_vector(rx_path, DEFAULT_RX_KEY)
    rx = np.convolve(rx, np.array([1.0, 1.0], dtype=np.float64), mode="same")
    std = float(np.std(rx))
    if std <= 0:
        raise ValueError(f"Invalid RX std for power={power_tag}: {std}")

    _RX_STD_CACHE[key] = std
    return std


def _build_sliding_windows(signal: np.ndarray, window_size: int) -> np.ndarray:
    if signal.size < window_size:
        raise ValueError(
            f"Input signal length ({signal.size}) is shorter than memory_len ({window_size})."
        )

    if hasattr(np.lib.stride_tricks, "sliding_window_view"):
        windows = np.lib.stride_tricks.sliding_window_view(signal, window_size)
        return np.ascontiguousarray(windows, dtype=np.float32)

    count = signal.size - window_size + 1
    windows = np.empty((count, window_size), dtype=np.float32)
    for idx in range(count):
        windows[idx, :] = signal[idx : idx + window_size]
    return windows


def _predict_valid(
    model: ResidualFFNN,
    device: torch.device,
    windows: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    preds = []
    with torch.no_grad():
        for start in range(0, windows.shape[0], batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
            pred = model(batch).squeeze(1).detach().cpu().numpy()
            preds.append(pred)
    return np.concatenate(preds).astype(np.float64, copy=False)


def _to_same_length(
    pred_valid: np.ndarray,
    input_len: int,
    delay: int,
    memory_len: int,
    pad_mode: str,
) -> np.ndarray:
    valid_start = delay
    valid_end = valid_start + pred_valid.size
    expected_end = input_len - (memory_len - 1 - delay)
    if valid_end != expected_end:
        raise RuntimeError(
            f"Unexpected alignment indices: valid_end={valid_end}, expected_end={expected_end}."
        )
    if valid_start < 0 or valid_end > input_len:
        raise ValueError(
            f"Invalid delay/memory_len for same-length output: delay={delay}, "
            f"memory_len={memory_len}, input_len={input_len}."
        )

    out = np.empty(input_len, dtype=np.float64)
    out[valid_start:valid_end] = pred_valid

    if pad_mode not in {"edge", "zero"}:
        raise ValueError(f"Unsupported same_pad_mode: {pad_mode}. Use 'edge' or 'zero'.")

    if valid_start > 0:
        out[:valid_start] = out[valid_start] if pad_mode == "edge" else 0.0
    if valid_end < input_len:
        out[valid_end:] = out[valid_end - 1] if pad_mode == "edge" else 0.0
    return out


def simulate_channel(
    input_signal: Union[np.ndarray, list, tuple],
    power: Optional[float] = None,
    config: ChannelSimConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    run_power = float(config.power if power is None else power)
    signal = np.asarray(input_signal, dtype=np.float32)
    signal = _flatten_vector(signal)

    model, device, _, _ = _load_model_for_power(run_power, config)
    windows = _build_sliding_windows(signal, config.memory_len)
    pred_valid = _predict_valid(model, device, windows, batch_size=config.inference_batch_size)

    if config.denormalize_output:
        pred_valid = pred_valid * _load_rx_std(run_power, config)

    if config.output_mode == "valid":
        return pred_valid
    if config.output_mode == "same":
        return _to_same_length(
            pred_valid=pred_valid,
            input_len=signal.size,
            delay=config.delay,
            memory_len=config.memory_len,
            pad_mode=config.same_pad_mode,
        )
    raise ValueError(f"Unsupported output_mode: {config.output_mode}. Use 'same' or 'valid'.")


def simulate_channel_list(
    input_signal: Union[np.ndarray, list, tuple],
    power: Optional[float] = None,
    config: ChannelSimConfig = DEFAULT_CONFIG,
) -> list:
    return simulate_channel(input_signal=input_signal, power=power, config=config).tolist()


def main() -> None:
    config = DEFAULT_CONFIG
    power = config.power

    power_key = format_power(power)
    tx_path = config.data_root / f"tx_train_data_2sps_{power_key}.mat"
    if not tx_path.exists():
        raise FileNotFoundError(f"Demo TX file not found: {tx_path}")

    tx = _load_mat_vector(tx_path, DEFAULT_TX_KEY)
    demo_len = min(int(DEFAULT_DEMO_SAMPLE_COUNT), tx.size)
    if demo_len < config.memory_len:
        raise ValueError(
            f"Demo input too short: demo_len={demo_len}, memory_len={config.memory_len}."
        )
    demo_input = tx[:demo_len]
    demo_output = simulate_channel(demo_input, power=power, config=config)

    _, device, ckpt, epoch = _load_model_for_power(power, config)
    print(f"MATLAB channel interface demo done.")
    print(f"power={power_key}, device={device}, checkpoint_epoch={epoch}")
    print(f"checkpoint={ckpt}")
    print(f"input_len={demo_input.size}, output_len={demo_output.size}")
    print(f"output_head={demo_output[:8]}")


if __name__ == "__main__":
    main()

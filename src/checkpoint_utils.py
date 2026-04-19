from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import torch

from src.data import format_power
from src.model import ResidualFFNN


def parse_epoch(file_name: str, prefix: str) -> int:
    match = re.match(rf"^{re.escape(prefix)}(\d+)\.pth$", file_name)
    return int(match.group(1)) if match else -1


def find_latest_checkpoint(log_dir: Path, checkpoint_prefix: str, power: float) -> Tuple[Path, int]:
    power_tag = format_power(power).replace(".", "p")
    power_dir = log_dir / f"power_{power_tag}"
    files = list(power_dir.glob(f"{checkpoint_prefix}*.pth"))
    if not files:
        raise FileNotFoundError(f"No checkpoints found in: {power_dir}")

    files_sorted = sorted(files, key=lambda path: parse_epoch(path.name, checkpoint_prefix))
    ckpt = files_sorted[-1]
    epoch = parse_epoch(ckpt.name, checkpoint_prefix)
    return ckpt, epoch


def load_residual_ffnn_for_power(
    power: float,
    log_dir: Path,
    checkpoint_prefix: str,
    memory_len: int,
    idx_main_tap: int,
    device: torch.device,
) -> Tuple[ResidualFFNN, Path, int]:
    ckpt, epoch = find_latest_checkpoint(log_dir=log_dir, checkpoint_prefix=checkpoint_prefix, power=power)

    model = ResidualFFNN(memory_len=memory_len, idx_main_tap=idx_main_tap).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, ckpt, epoch

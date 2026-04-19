from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data import DataConfig, create_dataloaders, format_power
from src.model import ResidualFFNN


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 20
    fine_tune_epochs: int = 3
    fine_tune_lr_scale: float = 0.2


def default_powers() -> List[float]:
    return list(np.linspace(0.08, 0.24, 17))


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    powers: Sequence[float] = field(default_factory=default_powers)
    log_dir: str = "logs"
    checkpoint_prefix: str = "cigar_model_epoch"
    output_file: str = "DNN1_snrs.txt"
    seed: int = 3
    plot: bool = True
    plot_blocking: bool = False
    resume: bool = False
    test_only: bool = False
    resume_from: Optional[str] = None


def same_seeds(seed: int = 3) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _power_log_dir(base_log_dir: str, power: float) -> str:
    power_tag = format_power(power).replace(".", "p")
    return os.path.join(base_log_dir, f"power_{power_tag}")


def _checkpoint_path(base_log_dir: str, prefix: str, power: float, epoch: int) -> str:
    log_dir = _power_log_dir(base_log_dir, power)
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, f"{prefix}{epoch}.pth")


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    losses: List[float] = []
    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.to(device)
        target = target.to(device)

        output = model(data)
        loss = criterion(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_value = float(loss.item())
        losses.append(loss_value)
        if batch_idx % 100 == 0:
            progress = 100.0 * batch_idx / len(train_loader)
            print(f"Train Epoch: {epoch} ({progress:.0f}%)\tLoss: {loss_value:.4f}")
    return float(np.mean(losses)) if losses else 0.0


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    collect_outputs: bool = False,
) -> Tuple[float, float, List[np.ndarray]]:
    model.eval()
    losses: List[float] = []
    outputs: List[np.ndarray] = []

    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            target = target.to(device)

            output = model(data)
            loss = criterion(output, target)
            losses.append(float(loss.item()))
            if collect_outputs:
                outputs.append(output.cpu().numpy())

    test_loss = float(np.mean(losses)) if losses else 0.0
    snr = 10 * np.log10(1.0 / max(test_loss, 1e-12))
    print(f"\nTest set: Average loss: {test_loss:.4f} SNR: {snr:.4f}\n")
    return test_loss, float(snr), outputs


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    config: RunConfig,
    power: float,
) -> str:
    path = _checkpoint_path(config.log_dir, config.checkpoint_prefix, power, epoch)
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}
    torch.save(state, path)
    return path


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[optim.Optimizer],
    checkpoint_path: str,
    device: torch.device,
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = int(checkpoint.get("epoch", -1)) + 1
    return start_epoch


def run_single_power(power: float, config: RunConfig, device: torch.device) -> List[float]:
    train_loader, test_loader = create_dataloaders(power, config.data)
    model = ResidualFFNN(memory_len=config.data.memory_len, idx_main_tap=config.data.delay).to(device)
    criterion = nn.MSELoss(reduction="mean")
    optimizer = optim.Adam(model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay)

    snrs: List[float] = []

    if config.test_only:
        if not config.resume_from:
            raise ValueError("test_only=True requires --resume-from path.")
        load_checkpoint(model, optimizer=None, checkpoint_path=config.resume_from, device=device)
        _, snr, _ = evaluate(model, test_loader, criterion, device, collect_outputs=False)
        snrs.append(snr)
        return snrs

    start_epoch = 0
    if config.resume:
        if not config.resume_from:
            raise ValueError("resume=True requires --resume-from path.")
        start_epoch = load_checkpoint(model, optimizer, config.resume_from, device)
        print(f"Loaded checkpoint: {config.resume_from} (start from epoch {start_epoch})")

    for epoch in range(start_epoch, config.train.epochs):
        train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        _, snr, _ = evaluate(model, test_loader, criterion, device, collect_outputs=False)
        snrs.append(snr)
        save_checkpoint(model, optimizer, epoch, config, power)

    if config.train.fine_tune_epochs > 0:
        fine_tune_lr = config.train.lr * config.train.fine_tune_lr_scale
        fine_tune_optimizer = optim.SGD(model.parameters(), lr=fine_tune_lr, momentum=0.0)
        for idx in range(config.train.fine_tune_epochs):
            extra_epoch = config.train.epochs + idx
            train_one_epoch(model, train_loader, criterion, fine_tune_optimizer, device, extra_epoch)
            _, snr, _ = evaluate(model, test_loader, criterion, device, collect_outputs=False)
            snrs.append(snr)
            save_checkpoint(model, fine_tune_optimizer, extra_epoch, config, power)

    return snrs


def build_default_run_config() -> RunConfig:
    return RunConfig()


def main() -> None:
    config = build_default_run_config()
    same_seeds(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    snr_power: List[List[float]] = []
    for power in config.powers:
        # power = 0.16
        print(f"\n===== Power {format_power(power)} =====")
        snrs = run_single_power(power, config, device)
        snr_power.append(snrs)
        if config.plot:
            plt.plot(snrs, lw=0.5)
            plt.title(f"SNR curve @ power={format_power(power)}")
            plt.xlabel("Evaluation step")
            plt.ylabel("SNR (dB)")
            plt.tight_layout()
            if config.plot_blocking:
                plt.show()
            else:
                plt.show(block=False)
                plt.pause(0.1)

    with open(config.output_file, "w", encoding="utf-8") as file:
        file.write(str(snr_power))
    print(f"SNR results saved to: {config.output_file}")


if __name__ == "__main__":
    main()

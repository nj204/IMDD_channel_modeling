from __future__ import annotations

import torch
import torch.nn as nn


class ResidualFFNN(nn.Module):
    def __init__(self, memory_len: int, idx_main_tap: int) -> None:
        super().__init__()
        self.idx_main_tap = idx_main_tap
        a = int(memory_len*0.1)
        self.nonlinear_memory_len = 2*a+1
        self.idx = [idx_main_tap-a, idx_main_tap+a+1]

        self.nonlinear = nn.Sequential(
            nn.Linear(self.nonlinear_memory_len, 20),
            nn.LeakyReLU(),
            nn.Linear(20, 20),
            nn.LeakyReLU(),
            nn.Linear(20, 1),
        )
        self.residual = nn.Linear(memory_len, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlinear(x[:, self.idx[0]: self.idx[1]]) + self.residual(x)


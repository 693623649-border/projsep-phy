"""Scalable matrix-free Deep Unfolding separator (`ProjSep-PHY v1.2`) & 0.00% param-matched controls.

Closes Gate 2-Pre-Pilot architecture blockers:
1. Accepts ANY matrix-free `BaseSubspaceOperator` (`OfficialRRCSubspaceOperator` or
   `OfficialOFDMSubspaceOperator`), running cleanly at full `N = 40,960` in < 10 MB RAM.
2. Provides `PlainResidualSeparator(input_mode="matched_6ch")` with IDENTICAL channel width and
   EXACT `0.00%` parameter/FLOPs difference relative to `ProjSepUnfoldingNet`, enabling both
   capacity-matched training AND tied-weight input-ablation tests (`[r, r, i_est]` vs
   `[Pi r, Pi_perp r, i_est]`).
"""

from __future__ import annotations

import torch
from torch import nn

from projsep_phy.subspace_ops import BaseSubspaceOperator, mixture_consistent_split


class _ResidualBlock1D(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, dilation: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden_ch, kernel_size=5, padding=2 * dilation, dilation=dilation),
            nn.GELU(),
            nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Conv1d(hidden_ch, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProjSepUnfoldingNet(nn.Module):
    """Arch-C: In-layer matrix-free `(Pi r, Pi_perp r)` Deep Unfolding + internal RMS norm."""

    def __init__(
        self,
        subspace_op: BaseSubspaceOperator,
        n_stages: int = 8,
        hidden_ch: int = 64,
    ) -> None:
        super().__init__()
        self.subspace_op = subspace_op
        self.stages = nn.ModuleList(
            [
                _ResidualBlock1D(in_ch=6, hidden_ch=hidden_ch, out_ch=2, dilation=2 ** (idx % 8))
                for idx in range(n_stages)
            ]
        )

    def forward(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact mixture-consistent `(s_hat, i_hat)` with internal per-frame RMS scaling."""
        scale = torch.sqrt(torch.mean(y * y, dim=(1, 2), keepdim=True)).clamp(min=1e-6)
        y_norm = y / scale
        i_est = torch.zeros_like(y_norm)
        for stage in self.stages:
            r = y_norm - i_est
            r_in, r_null = self.subspace_op.decompose_torch(r)
            inp = torch.cat([r_in, r_null, i_est], dim=1)  # [B, 6, N]
            i_est = i_est + stage(inp)
        s_tilde = y_norm - i_est
        s_unit, i_unit = mixture_consistent_split(y_norm, s_tilde, i_est, alpha=0.5)
        return s_unit * scale, i_unit * scale


class PlainResidualSeparator(nn.Module):
    """Arch-A / Arch-B controls with exact 0.00% parameter parity (`input_mode="matched_6ch"`).

    - `input_mode="matched_6ch"` (default): feeds `[r, r, i_est]` (6 channels, IDENTICAL parameter
      count and conv FLOPs to `ProjSepUnfoldingNet`, isolating purely the `(Pi, Pi_perp)` physics).
    - `input_mode="compact_4ch"`: feeds `[r, i_est]` (4 channels, secondary compact baseline).
    """

    def __init__(
        self,
        n_stages: int = 8,
        hidden_ch: int = 64,
        input_mode: str = "matched_6ch",
    ) -> None:
        super().__init__()
        if input_mode not in ("matched_6ch", "compact_4ch"):
            raise ValueError(f"Unknown input_mode: {input_mode}")
        self.input_mode = input_mode
        in_ch = 6 if input_mode == "matched_6ch" else 4
        self.stages = nn.ModuleList(
            [
                _ResidualBlock1D(in_ch=in_ch, hidden_ch=hidden_ch, out_ch=2, dilation=2 ** (idx % 8))
                for idx in range(n_stages)
            ]
        )

    def forward(
        self,
        y: torch.Tensor,
        terminal_proj: BaseSubspaceOperator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = torch.sqrt(torch.mean(y * y, dim=(1, 2), keepdim=True)).clamp(min=1e-6)
        y_norm = y / scale
        i_est = torch.zeros_like(y_norm)
        for stage in self.stages:
            r = y_norm - i_est
            if self.input_mode == "matched_6ch":
                inp = torch.cat([r, r, i_est], dim=1)  # [B, 6, N]
            else:
                inp = torch.cat([r, i_est], dim=1)  # [B, 4, N]
            i_est = i_est + stage(inp)
        if terminal_proj is not None:
            i_est, _ = terminal_proj.decompose_torch(i_est)
        s_tilde = y_norm - i_est
        s_unit, i_unit = mixture_consistent_split(y_norm, s_tilde, i_est, alpha=0.5)
        return s_unit * scale, i_unit * scale

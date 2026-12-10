#!/usr/bin/env python3
"""Publication-grade figure generator for Paper 6 (ProjSep-PHY v1.4) matching house style."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "dark": "#222222",
    "gray_mid": "#6B7280",
}

WAVEFORMS: tuple[str, ...] = ("OFDM_QPSK", "QPSK_RRC")
HELDOUT_FAMILIES: tuple[str, ...] = (
    "none_id",
    "CommSignal2",
    "CommSignal3",
    "CommSignal5G1",
    "EMISignal1",
)
FAM_SHORT: dict[str, str] = {
    "none_id": "ID (All 4)",
    "CommSignal2": "LOIO: CS2",
    "CommSignal3": "LOIO: CS3",
    "CommSignal5G1": "LOIO: 5G1",
    "EMISignal1": "LOIO: EMI1",
}
WF_SHORT: dict[str, str] = {
    "OFDM_QPSK": "OFDM-QPSK",
    "QPSK_RRC": "QPSK-RRC",
}
SIR_KEYS: tuple[str, ...] = (
    "-30dB",
    "-24dB",
    "-18dB",
    "-12dB",
    "-6dB",
    "+0dB",
    "+3dB",
    "+6dB",
    "+9dB",
    "+12dB",
    "+15dB",
    "inf_clean",
)
SIR_LABELS: tuple[str, ...] = ("-30", "-24", "-18", "-12", "-6", "0", "+3", "+6", "+9", "+12", "+15", "Clean")


def apply_publication_style(font_size: int = 11, axes_linewidth: float = 1.3) -> None:
    """Apply scientific-figure-making publication styling conventions."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "sans-serif"],
            "font.size": font_size,
            "axes.titlesize": font_size + 1,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size,
            "axes.linewidth": axes_linewidth,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": font_size - 1.5,
            "ytick.labelsize": font_size - 1.5,
            "legend.frameon": False,
            "legend.fontsize": font_size - 1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_fig(fig: plt.Figure, out_stem: Path, formats: list[str]) -> list[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        p = out_stem.with_suffix(f".{fmt}")
        fig.savefig(p, format=fmt, dpi=300, bbox_inches="tight", pad_inches=0.06)
        saved.append(p)
    plt.close(fig)
    return saved


def plot_fig1_sir_curves(summary: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    """2x5 panel grid plotting payload BER vs SIR across ID and all 4 LOIO splits."""
    fig, axes = plt.subplots(2, 5, figsize=(17.5, 6.8), sharex=True, sharey=False)
    x_idx = np.arange(len(SIR_KEYS))

    series_specs = (
        ("Raw", "archC_projsep_unfolding", "raw_bypass", PALETTE["gray_mid"], ":", "o", 1.5, False),
        ("Full Cancel", "archC_projsep_unfolding", "full_cancel", PALETTE["red_strong"], "--", "s", 1.5, False),
        ("Hard Switch", "archC_projsep_unfolding", "blind_evm_hard_switch", PALETTE["violet"], "-.", "^", 1.4, False),
        ("Arch-A (e-floor)", "archA_plain_matched6ch", "blind_evm_efloor_val_locked", PALETTE["red_2"], "--", "d", 1.8, True),
        ("Arch-C (e-floor)", "archC_projsep_unfolding", "blind_evm_efloor_val_locked", PALETTE["blue_main"], "-", "o", 2.2, True),
        ("Arch-C (pilot-D)", "archC_projsep_unfolding", "pilot_dual_val_locked", PALETTE["teal"], "-", "P", 2.0, True),
    )

    for row_i, wf in enumerate(WAVEFORMS):
        for col_j, fam in enumerate(HELDOUT_FAMILIES):
            ax = axes[row_i, col_j]
            sp = summary["splits"][f"{wf}/{fam}"]
            for label, ak, pk, color, ls, marker, lw, shade in series_specs:
                by_sir = sp["archs"][ak]["by_sir"][pk]
                means = np.array([float(by_sir[s]["mean_payload_ber"]["mean"]) for s in SIR_KEYS], dtype=np.float64)
                stds = np.array([float(by_sir[s]["mean_payload_ber"]["std"]) for s in SIR_KEYS], dtype=np.float64)
                ax.plot(
                    x_idx,
                    means,
                    label=label if (row_i == 0 and col_j == 0) else None,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    markersize=3.6,
                    linewidth=lw,
                    zorder=4 if ak == "archC_projsep_unfolding" else 3,
                )
                if shade and float(np.max(stds)) > 0.0:
                    ax.fill_between(
                        x_idx,
                        np.clip(means - stds, 0.0, 1.0),
                        np.clip(means + stds, 0.0, 1.0),
                        color=color,
                        alpha=0.14,
                        linewidth=0.0,
                    )
            ax.grid(axis="y", color="#E5E7EB", linewidth=0.7, alpha=0.8)
            tick_idx = [0, 2, 4, 6, 8, 11]
            ax.set_xticks(tick_idx)
            ax.set_xticklabels([SIR_LABELS[i] for i in tick_idx], rotation=28, ha="right")
            if row_i == 0:
                ax.set_title(FAM_SHORT[fam])
            if col_j == 0:
                ax.set_ylabel(f"{WF_SHORT[wf]}\nPayload BER")
            if row_i == 1:
                ax.set_xlabel("Input SIR (dB)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=6,
        frameon=False,
        columnspacing=1.3,
        handlelength=2.2,
    )
    n_seeds = int(summary["n_seeds"])
    fig.suptitle(
        f"Payload BER vs. Input SIR Across 10 Splits ({n_seeds} Seeds: mean ± 1 SD shaded)",
        y=1.07,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return _save_fig(fig, out_dir / "fig1_sir_curves", formats)


def plot_fig2_paired_delta_forest(summary: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    """1x2 paired-delta forest plot: (Left) Arch-C - Arch-A, (Right) Arch-C - Raw."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), sharey=True)
    split_ids: list[str] = []
    y_labels: list[str] = []
    for wf in WAVEFORMS:
        for fam in HELDOUT_FAMILIES:
            split_ids.append(f"{wf}/{fam}")
            y_labels.append(f"{WF_SHORT[wf]} | {FAM_SHORT[fam]}")

    n_rows = len(split_ids)
    y_base = np.arange(n_rows)[::-1].astype(np.float64)
    n_seeds = int(summary["n_seeds"])

    panel_specs = (
        (
            axes[0],
            "Arch-C − Arch-A (Capacity-Matched Physics Delta BER)",
            "archC_minus_archA_blind_efloor_val",
            "archC_minus_archA_pilot_dual_val",
            None,
        ),
        (
            axes[1],
            "Arch-C − Raw Matched Filter (Net BER Delta vs. Unprocessed)",
            "archC_blind_efloor_val_minus_raw",
            "archC_pilot_dual_val_minus_raw",
            0.002,
        ),
    )

    for panel_idx, (ax, title, d_efloor_key, d_pilot_key, guard_x) in enumerate(panel_specs):
        ax.axvline(0.0, color=PALETTE["dark"], linestyle="--", linewidth=1.1, zorder=1)
        if guard_x is not None:
            ax.axvline(guard_x, color=PALETTE["red_strong"], linestyle=":", linewidth=1.3, zorder=1)

        ax.axhline(4.5, color="#CBD5E1", linestyle="-", linewidth=0.9, zorder=0)

        x_min_val = 0.0
        x_max_val = 0.004 if guard_x is not None else 0.002
        for idx_r, sid in enumerate(split_ids):
            sp = summary["splits"][sid]
            for reg_idx, (dk, color, offset, marker) in enumerate(
                (
                    (d_efloor_key, PALETTE["blue_main"], +0.16, "o"),
                    (d_pilot_key, PALETTE["teal"], -0.16, "s"),
                )
            ):
                blk = sp["paired_deltas"][dk]
                m_val = float(blk["ber_delta_mean"]["mean"])
                sd_val = float(blk["ber_delta_mean"]["std"])
                vals = [float(v) for v in blk["ber_delta_mean"]["values"]]
                ci_neg = int(blk["n_seeds_ci_neg"])
                y_pos = y_base[idx_r] + offset

                ax.scatter(
                    vals,
                    [y_pos] * len(vals),
                    color=color,
                    alpha=0.35,
                    s=18,
                    marker=marker,
                    zorder=3,
                )
                ax.errorbar(
                    m_val,
                    y_pos,
                    xerr=sd_val if n_seeds >= 2 else None,
                    fmt=marker,
                    color=color,
                    ecolor=color,
                    elinewidth=1.6,
                    capsize=3.0,
                    markersize=5.6,
                    zorder=5,
                )
                x_min_val = min(x_min_val, min(vals), m_val - sd_val)
                x_max_val = max(x_max_val, max(vals), m_val + sd_val)

                # Compact annotation showing mean and k/N seeds with 95% CI < 0
                ann_x = max(vals + [m_val + sd_val]) + 0.0006
                ax.text(
                    ann_x,
                    y_pos,
                    f"{m_val:+.4f} ({ci_neg}/{n_seeds})",
                    va="center",
                    ha="left",
                    fontsize=7.6,
                    color=color,
                )
                x_max_val = max(x_max_val, ann_x + 0.0072)

        span = max(0.01, x_max_val - x_min_val)
        ax.set_xlim(x_min_val - 0.06 * span, x_max_val + 0.05 * span)
        ax.set_title(title)
        ax.set_xlabel("Paired Payload BER Delta (negative = improvement)")
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.7, alpha=0.8)
        if panel_idx == 0:
            ax.set_yticks(y_base)
            ax.set_yticklabels(y_labels)
            ax.set_ylim(-0.6, n_rows - 0.35)

    legend_elems = [
        Line2D([0], [0], color=PALETTE["blue_main"], marker="o", lw=1.6, label="Blind e-floor (val-locked, SE = 1.00)"),
        Line2D([0], [0], color=PALETTE["teal"], marker="s", lw=1.6, label="Pilot dual (6.25%, val-locked, SE = 0.9375)"),
        Line2D([0], [0], color=PALETTE["red_strong"], linestyle=":", lw=1.3, label="+0.002 Max Regret Bound"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    fig.suptitle(
        f"Co-Primary Paired BER Deltas Across {n_seeds} Seeds (dots: per seed; errorbars: mean ± SD; text: mean [CI95<0 count])",
        y=1.07,
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return _save_fig(fig, out_dir / "fig2_paired_delta_forest", formats)


def _mean_finite_and_clean_harm(arch_block: dict[str, Any], policy: str) -> tuple[float, float]:
    by_sir = arch_block["by_sir"][policy]
    finite_keys = SIR_KEYS[:-1]
    fin_harm = sum(float(by_sir[sk]["payload_harm_rate"]["mean"]) for sk in finite_keys) / len(finite_keys)
    clean_harm = float(by_sir["inf_clean"]["payload_harm_rate"]["mean"])
    return fin_harm * 100.0, clean_harm * 100.0


def plot_fig3_gating_tradeoff_harm_vs_ber(summary: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    """1x2 policy trade-off plot comparing BER vs Finite-SIR Harm Rate & Clean Harm Rate."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4))
    panel_groups = (
        (
            axes[0],
            "OFDM-QPSK (Mean Across All 5 Splits)",
            [("OFDM_QPSK", f) for f in HELDOUT_FAMILIES],
            {
                "Raw Bypass": (8, -6, "left", "top"),
                "Full Cancel": (0, -20, "center", "top"),
                "Hard Switch": (-10, 14, "right", "bottom"),
                "Arch-A (e-floor)": (0, 14, "center", "bottom"),
                "Arch-C (e-floor)": (9, -4, "left", "center"),
                "Arch-C (pilot-D)": (9, 8, "left", "bottom"),
            },
        ),
        (
            axes[1],
            "QPSK-RRC LOIO Unseen Families (Mean Across 4 OOD Splits)",
            [("QPSK_RRC", f) for f in HELDOUT_FAMILIES if f != "none_id"],
            {
                "Raw Bypass": (8, 8, "left", "bottom"),
                "Full Cancel": (-8, 0, "right", "center"),
                "Hard Switch": (-8, 4, "right", "bottom"),
                "Arch-A (e-floor)": (12, -10, "left", "top"),
                "Arch-C (e-floor)": (-10, 10, "right", "bottom"),
                "Arch-C (pilot-D)": (0, 16, "center", "bottom"),
            },
        ),
    )

    policy_points = (
        ("Raw Bypass", "archC_projsep_unfolding", "raw_bypass", PALETTE["gray_mid"], PALETTE["dark"], "o"),
        ("Full Cancel", "archC_projsep_unfolding", "full_cancel", PALETTE["red_strong"], PALETTE["red_strong"], "X"),
        ("Hard Switch", "archC_projsep_unfolding", "blind_evm_hard_switch", PALETTE["violet"], PALETTE["violet"], "^"),
        ("Arch-A (e-floor)", "archA_plain_matched6ch", "blind_evm_efloor_val_locked", PALETTE["red_2"], "#A64B48", "D"),
        ("Arch-C (e-floor)", "archC_projsep_unfolding", "blind_evm_efloor_val_locked", PALETTE["blue_main"], PALETTE["blue_main"], "o"),
        ("Arch-C (pilot-D)", "archC_projsep_unfolding", "pilot_dual_val_locked", PALETTE["teal"], PALETTE["teal"], "s"),
    )

    n_seeds = int(summary["n_seeds"])
    for ax, title, split_list, offsets in panel_groups:
        xs: list[float] = []
        ys: list[float] = []
        for label, ak, pk, color, text_color, marker in policy_points:
            bers: list[float] = []
            fin_harms: list[float] = []
            clean_harms: list[float] = []
            for wf, fam in split_list:
                arch_blk = summary["splits"][f"{wf}/{fam}"]["archs"][ak]
                bers.append(float(arch_blk["policies"][pk]["mean_payload_ber"]["mean"]))
                fh, ch = _mean_finite_and_clean_harm(arch_blk, pk)
                fin_harms.append(fh)
                clean_harms.append(ch)
            x_val = sum(fin_harms) / len(fin_harms)
            y_val = sum(bers) / len(bers)
            c_val = sum(clean_harms) / len(clean_harms)
            xs.append(x_val)
            ys.append(y_val)
            ax.scatter(
                x_val,
                y_val,
                color=color,
                marker=marker,
                s=95 if ak == "archC_projsep_unfolding" else 75,
                edgecolor="white",
                linewidth=0.8,
                label=label,
                zorder=4,
            )
            dx_pt, dy_pt, ha, va = offsets[label]
            clean_tag = "clean 0%" if abs(c_val) < 1e-6 else f"clean {c_val:.1f}%"
            ax.annotate(
                f"{label}\n({x_val:.1f}% harm, {clean_tag})",
                xy=(x_val, y_val),
                xytext=(dx_pt, dy_pt),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7.8,
                color=text_color,
                arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
            )

        ax.axhline(ys[0], color=PALETTE["gray_mid"], linestyle=":", linewidth=1.0, zorder=1)
        x_span = max(5.0, max(xs) - min(xs))
        y_span = max(0.005, max(ys) - min(ys))
        ax.set_xlim(min(xs) - 0.10 * x_span, max(xs) + 0.24 * x_span)
        ax.set_ylim(min(ys) - 0.20 * y_span, max(ys) + 0.18 * y_span)
        ax.set_xlabel("Finite-SIR Harm Rate (% frames worse than Raw)")
        ax.set_ylabel("Mean Payload BER (lower & further left = better)")
        ax.set_title(title)
        ax.grid(True, color="#E5E7EB", linewidth=0.7, alpha=0.8)

    fig.suptitle(
        f"Gating Safety-Accuracy Frontier ({n_seeds} Seeds): Eliminating Negative Transfer & Clean-Channel Distortion",
        y=1.03,
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir / "fig3_gating_tradeoff_harm_vs_ber", formats)


def generate_all_figures(summary_json: Path, out_dir: Path, formats: list[str]) -> list[Path]:
    """Load aggregated multi-seed summary JSON and render Figs 1–3."""
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    for k in ("splits", "n_seeds"):
        if k not in summary:
            raise ValueError(f"{summary_json} missing required key {k!r}")
    # Ensure no NaN/Inf values exist in plotted metrics
    for sp in summary["splits"].values():
        for ak, arch_blk in sp["archs"].items():
            for pk, p_blk in arch_blk["policies"].items():
                v = float(p_blk["mean_payload_ber"]["mean"])
                if not math.isfinite(v):
                    raise ValueError(f"Non-finite BER for {ak}/{pk}: {v}")

    apply_publication_style()
    saved: list[Path] = []
    saved.extend(plot_fig1_sir_curves(summary, out_dir, formats))
    saved.extend(plot_fig2_paired_delta_forest(summary, out_dir, formats))
    saved.extend(plot_fig3_gating_tradeoff_harm_vs_ber(summary, out_dir, formats))
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate publication figures for Paper 6 ProjSep-PHY v1.4.")
    parser.add_argument("--summary-json", type=Path, required=True, help="Aggregated multi-seed JSON path.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for figure files.")
    parser.add_argument("--formats", type=str, default="pdf,png", help="Comma-separated formats (e.g. pdf,png).")
    args = parser.parse_args(argv)

    fmts = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    saved = generate_all_figures(args.summary_json, args.out_dir, fmts)
    print(f"FIGURES_OK count={len(saved)} out_dir={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

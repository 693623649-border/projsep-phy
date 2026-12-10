"""Tests for publication-grade Paper 6 figure generation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PLOT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "plot_paper6_figures.py"
_SPEC = importlib.util.spec_from_file_location("plot_paper6_figures", _PLOT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
plotter = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plotter)

_PREVIEW_SUMMARY = Path(__file__).resolve().parent.parent / "results" / "v14_preview_multiseed_summary.json"


def test_generate_all_paper6_figures_from_preview_summary(tmp_path: Path) -> None:
    if not _PREVIEW_SUMMARY.is_file():
        pytest.skip("Preview multi-seed summary JSON not found")

    rc = plotter.main(
        [
            "--summary-json",
            str(_PREVIEW_SUMMARY),
            "--out-dir",
            str(tmp_path),
            "--formats",
            "pdf,png",
        ]
    )
    assert rc == 0

    stems = (
        "fig1_sir_curves",
        "fig2_paired_delta_forest",
        "fig3_gating_tradeoff_harm_vs_ber",
    )
    for stem in stems:
        png_p = tmp_path / f"{stem}.png"
        pdf_p = tmp_path / f"{stem}.pdf"
        assert png_p.is_file() and png_p.stat().st_size > 10_000, f"Missing/tiny PNG {png_p}"
        assert pdf_p.is_file() and pdf_p.read_bytes().startswith(b"%PDF-"), f"Invalid PDF {pdf_p}"

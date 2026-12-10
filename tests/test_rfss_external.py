"""Unit & synthetic end-to-end tests for `eval_rfss_external.py` (no large HDF5 download)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import h5py  # type: ignore[import-not-found]
import numpy as np
import torch

_RFSS_PATH = Path(__file__).resolve().parent.parent / "scripts" / "eval_rfss_external.py"
_SPEC = importlib.util.spec_from_file_location("eval_rfss_external", _RFSS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
rfss = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rfss)

from projsep_phy.unfolding_net import PlainResidualSeparator


def test_si_sinr_invariance_flip_and_hungarian() -> None:
    rng = np.random.default_rng(11)
    s1 = rng.standard_normal(512) + 1j * rng.standard_normal(512)
    s2 = rng.standard_normal(512) + 1j * rng.standard_normal(512)
    s1 -= s1.mean()
    s2 -= s2.mean()

    assert rfss.compute_si_sinr(s1, s1) == 100.0
    # Positive scaling invariance
    noise = 0.05 * (rng.standard_normal(512) + 1j * rng.standard_normal(512))
    assert math.isclose(
        rfss.compute_si_sinr(s1 + noise, s1),
        rfss.compute_si_sinr(3.7 * (s1 + noise), s1),
        abs_tol=1e-6,
    )
    # 180-deg phase inversion sensitivity
    assert rfss.compute_si_sinr(-s1, s1) == -100.0

    # Permutation invariance via Hungarian matching
    pi_direct, perm_d = rfss.permutation_invariant_si_sinr([s1, s2], [s1, s2])
    pi_swapped, perm_s = rfss.permutation_invariant_si_sinr([s2, s1], [s1, s2])
    assert pi_direct == 100.0 and pi_swapped == 100.0
    assert perm_d == [0, 1] and perm_s == [1, 0]


def test_build_aligned_references_multirate_adjacent_exact() -> None:
    mix_rate = 1000.0
    r0_rate = 500.0
    sig_len = 64
    t0 = np.arange(32, dtype=np.float64) / r0_rate
    src0_native = np.exp(1j * 2.0 * np.pi * 25.0 * t0)
    t1 = np.arange(64, dtype=np.float64) / mix_rate
    src1_native = np.exp(1j * 2.0 * np.pi * 60.0 * t1)

    source_block = np.zeros((2, 80), dtype=np.complex64)
    source_block[0, :32] = src0_native.astype(np.complex64)
    source_block[1, :64] = src1_native.astype(np.complex64)

    meta = {
        "num_sources": 2,
        "mixing_params": {
            "mixing_mode": "adjacent-channel",
            "power_ratios_db": [3.0, -3.0],
            "frequency_offsets_hz": [0.0, 150.0],
        },
        "sources": [
            {"standard": "GSM", "signal_params": {"sample_rate": r0_rate}},
            {"standard": "LTE", "signal_params": {"sample_rate": mix_rate}},
        ],
    }
    aligned = rfss.build_aligned_references(source_block, meta, signal_len=sig_len)
    assert aligned.shape == (2, sig_len)
    assert math.isclose(float(np.mean(np.abs(aligned[0]) ** 2)), 10.0 ** (3.0 / 10.0), rel_tol=1e-4)
    assert math.isclose(float(np.mean(np.abs(aligned[1]) ** 2)), 10.0 ** (-3.0 / 10.0), rel_tol=1e-4)

    rebuilt_mix = aligned.sum(axis=0)
    assert rfss.compute_si_sinr(rebuilt_mix - aligned[1], aligned[0]) == 100.0


def test_rfss_arch_parity_conservation_and_synthetic_smoke(tmp_path: Path) -> None:
    net_a = PlainResidualSeparator(n_stages=8, hidden_ch=64, input_mode="matched_6ch")
    net_c = rfss.RFSSProjSepUnfoldingNet(n_stages=8, hidden_ch=64, default_band_fraction=0.5)
    assert sum(p.numel() for p in net_a.parameters()) == sum(p.numel() for p in net_c.parameters()) == 115728

    y = torch.randn(2, 2, 256)
    mask = rfss.build_spectral_band_mask(256, 0.5)
    s1_a, s2_a = net_a(y)
    s1_c, s2_c = net_c(y, band_mask=mask)
    assert float((s1_a + s2_a - y).abs().max().item()) < 1e-5
    assert float((s1_c + s2_c - y).abs().max().item()) < 1e-5

    # Build minimal synthetic 12-sample HDF5 file (6 train / 3 val / 3 test)
    h5_path = tmp_path / "rfss_synth.h5"
    rng = np.random.default_rng(19)
    n_tot = 12
    seg_len = 160
    with h5py.File(h5_path, "w") as fh:
        fh.attrs["actual_samples"] = n_tot
        mix_ds = fh.create_dataset("mixed_signals", (n_tot, seg_len), dtype="complex64")
        src_ds = fh.create_dataset("source_signals", (n_tot, 4, seg_len), dtype="complex64")
        len_ds = fh.create_dataset("signal_lengths", (n_tot,), dtype="int32")
        meta_ds = fh.create_dataset("metadata", (n_tot,), dtype=h5py.string_dtype("utf-8"))

        for i in range(n_tot):
            t = np.arange(seg_len, dtype=np.float64) / 1000.0
            s0 = np.exp(1j * 2.0 * np.pi * (80.0 + 5 * i) * t).astype(np.complex64)
            s1 = np.exp(1j * 2.0 * np.pi * (280.0 + 3 * i) * t).astype(np.complex64)
            src_arr = np.zeros((4, seg_len), dtype=np.complex64)
            src_arr[0] = s0
            src_arr[1] = s1
            meta = {
                "num_sources": 2,
                "snr_db": 18.0,
                "mixing_params": {
                    "mixing_mode": "co-channel" if i % 2 == 0 else "adjacent-channel",
                    "power_ratios_db": [0.0, -3.0],
                    "frequency_offsets_hz": [0.0, 200.0 if i % 2 else 0.0],
                },
                "sources": [
                    {"standard": "LTE", "signal_params": {"sample_rate": 500.0}, "impairment_params": {"mode": "clean"}},
                    {"standard": "5G NR", "signal_params": {"sample_rate": 1000.0}, "impairment_params": {"mode": "single" if i % 2 else "multiple"}},
                ],
            }
            aligned = rfss.build_aligned_references(src_arr[:2], meta, seg_len)
            noise = 0.05 * (rng.standard_normal(seg_len) + 1j * rng.standard_normal(seg_len))
            mix_ds[i] = (aligned.sum(axis=0) + noise).astype(np.complex64)
            src_ds[i] = src_arr
            len_ds[i] = seg_len
            meta_ds[i] = json.dumps(meta)

    out_json = tmp_path / "rfss_out.json"
    res = rfss.run_rfss_benchmark(
        h5_path=h5_path,
        hf_repo=None,
        hf_file="",
        out_json=out_json,
        seed=42,
        steps=2,
        batch_size=3,
        n_stages=2,
        hidden_ch=8,
        lr=1e-3,
        n_train=6,
        n_val=3,
        n_test=3,
        segment_len=seg_len,
        split_bounds={"train": (0, 6), "val": (6, 9), "test": (9, 12)},
        device_str="cpu",
    )
    assert res["n_train"] == 6 and res["n_val"] == 3 and res["n_test"] == 3
    assert res["param_delta_pct"] == 0.0
    assert "val_locked_safe" in res["archs"]["archC_spectral_unfolding"]
    assert "clean" in res["archs"]["archC_spectral_unfolding"]["val_locked_safe"]["by_impairment"]

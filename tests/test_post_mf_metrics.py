"""Analytical and synthetic checkpoint-replay tests for `eval_post_mf_symbol_metrics.py`."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import h5py  # type: ignore[import-not-found]
import numpy as np
import pytest
import torch

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "eval_post_mf_symbol_metrics.py"
_SPEC = importlib.util.spec_from_file_location("eval_post_mf_symbol_metrics", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
post_mf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(post_mf)

from projsep_phy.rfchallenge_io import RFChallengeRecordingPool
from projsep_phy.subspace_ops import OfficialOFDMSubspaceOperator
from projsep_phy.unfolding_net import PlainResidualSeparator, ProjSepUnfoldingNet


def test_compute_payload_symbol_metrics_exact_analytical() -> None:
    a_true = np.array([1.0 + 0j, 1j, -1.0 + 0j, -1j] * 64, dtype=np.complex128)
    # Deterministic orthogonal perturbation with RMS = 0.1 per symbol -> EVM_dB = -20.0, eff_SINR = +20.0
    err = np.array([0.1j, -0.1, -0.1j, 0.1] * 64, dtype=np.complex128)
    m = post_mf.compute_payload_symbol_metrics(a_true + err, a_true)
    assert math.isclose(m["evm_rms"], 0.1, abs_tol=1e-7)
    assert math.isclose(m["evm_db"], -20.0, abs_tol=1e-5)
    assert math.isclose(m["eff_sinr_db"], 20.0, abs_tol=1e-5)
    assert math.isclose(m["si_sinr_sym_db"], 20.0, abs_tol=1e-5)

    # Zero noise -> noiseless clip +100 dB SINR
    m_clean = post_mf.compute_payload_symbol_metrics(a_true, a_true)
    assert m_clean["si_sinr_sym_db"] == 100.0
    assert m_clean["eff_sinr_db"] > 100.0

    # 180-deg phase inversion triggers -100 dB phase-sensitive SI-SINR penalty
    m_flip = post_mf.compute_payload_symbol_metrics(-a_true, a_true)
    assert m_flip["si_sinr_sym_db"] == -100.0


def test_end_to_end_checkpoint_replay_and_ber_mismatch_guard(tmp_path: Path) -> None:
    runner = post_mf._load_runner_module()
    n_ofdm_syms = 4
    op = OfficialOFDMSubspaceOperator(
        n_ofdm_syms=n_ofdm_syms, nfft=64, cp_len=16, guard_lower=4, guard_upper=3, dc_null=True
    )
    slice_len = op.n_samples  # 320 samples

    data_root = tmp_path / "data"
    rng = np.random.default_rng(7)
    families_info = {}
    for fam in ("CommSignal2", "CommSignal3", "CommSignal5G1", "EMISignal1"):
        tv_rel = f"{fam}/trainval.h5"
        te_rel = f"{fam}/test.h5"
        (data_root / fam).mkdir(parents=True, exist_ok=True)
        for rel in (tv_rel, te_rel):
            arr = (rng.standard_normal((6, slice_len)) + 1j * rng.standard_normal((6, slice_len))).astype(np.complex64)
            with h5py.File(data_root / rel, "w") as fh:
                fh.create_dataset("dataset", data=arr)
        families_info[fam] = {
            "trainval_h5_rel": tv_rel,
            "test_h5_rel": te_rel,
            "train_indices": [0, 1, 2, 3],
            "val_indices": [4, 5],
            "test_indices": [0, 1, 2, 3, 4, 5],
        }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "zero_overlap_verified": True,
                "slice_length_samples": slice_len,
                "families": families_info,
            }
        ),
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    torch.manual_seed(42)
    model_a = PlainResidualSeparator(n_stages=2, hidden_ch=8, input_mode="matched_6ch")
    model_c = ProjSepUnfoldingNet(op, n_stages=2, hidden_ch=8)
    ckpt_a = ckpt_dir / "best_OFDM_QPSK_EMISignal1_archA_plain_matched6ch_seed42.pt"
    ckpt_c = ckpt_dir / "best_OFDM_QPSK_EMISignal1_archC_projsep_unfolding_seed42.pt"
    torch.save(model_a.state_dict(), ckpt_a)
    torch.save(model_c.state_dict(), ckpt_c)

    pool = RFChallengeRecordingPool(data_root, manifest_path)
    split_offset = int(runner._SPLIT_SEED_OFFSETS["EMISignal1"])
    eval_seed = 40001 + 42 + split_offset
    val_gates = {
        "blind_efloor_val": {"min_rel_gain": 0.15, "min_rms_floor": 0.85, "val_clean_harm": 0.0},
        "pilot_dual_val": {"min_rel_gain": 0.15, "min_cos_gain": 0.0, "min_rms_floor": 0.85, "val_clean_harm": 0.0},
    }
    res_a, _ = runner._evaluate_model_8policies(
        model=model_a,
        op=op,
        pool=pool,
        test_families=["EMISignal1"],
        seed_eval=eval_seed,
        frames_per_sir=2,
        terminal_proj=None,
        blind_val_params=val_gates["blind_efloor_val"],
        pilot_val_params=val_gates["pilot_dual_val"],
    )
    res_b, _ = runner._evaluate_model_8policies(
        model=model_a,
        op=op,
        pool=pool,
        test_families=["EMISignal1"],
        seed_eval=eval_seed,
        frames_per_sir=2,
        terminal_proj=op,
        blind_val_params=val_gates["blind_efloor_val"],
        pilot_val_params=val_gates["pilot_dual_val"],
    )
    res_c, _ = runner._evaluate_model_8policies(
        model=model_c,
        op=op,
        pool=pool,
        test_families=["EMISignal1"],
        seed_eval=eval_seed,
        frames_per_sir=2,
        terminal_proj=None,
        blind_val_params=val_gates["blind_efloor_val"],
        pilot_val_params=val_gates["pilot_dual_val"],
    )

    summary = {
        "runner_version": "v1.4",
        "seed": 42,
        "n_stages": 2,
        "hidden_ch": 8,
        "results": {
            "OFDM_QPSK": {
                "EMISignal1": {
                    "test_families": ["EMISignal1"],
                    "archs": {
                        "archA_plain_matched6ch": {"eval": res_a},
                        "archB_plain_terminal_proj_tied": {"eval": res_b},
                        "archC_projsep_unfolding": {"eval": res_c},
                    },
                }
            }
        },
    }
    sum_path = tmp_path / "summary.json"
    sum_path.write_text(json.dumps(summary), encoding="utf-8")
    out_path = tmp_path / "post_mf.json"

    out = post_mf.evaluate_post_mf_metrics(
        data_root=data_root,
        manifest_path=manifest_path,
        summary_json=sum_path,
        ckpt_dir=ckpt_dir,
        gcs_seed_prefix=None,
        out_json=out_path,
        device_str="cpu",
        rrc_n_symbols=16,
        ofdm_n_symbols=n_ofdm_syms,
    )
    split_out = out["results"]["OFDM_QPSK"]["EMISignal1"]
    for ak in ("archA_plain_matched6ch", "archB_plain_terminal_proj_tied", "archC_projsep_unfolding"):
        for pk, audit in split_out["archs"][ak]["ber_alignment_audit"].items():
            assert audit["abs_diff"] <= 1e-5, (ak, pk, audit)
        assert "raw_bypass" in split_out["archs"][ak]["overall_finite_sir"]
        assert "pilot_dual_val_locked" in split_out["archs"][ak]["inf_clean"]
    assert len(split_out["paired_finite_sir_deltas"]) == 8

    # Verify BER tampering raises ValueError loudly
    summary["results"]["OFDM_QPSK"]["EMISignal1"]["archs"]["archC_projsep_unfolding"]["eval"][
        "overall_mean_across_sir"
    ]["raw_bypass"]["mean_payload_ber"] += 0.25
    sum_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="BER alignment failure"):
        post_mf.evaluate_post_mf_metrics(
            data_root=data_root,
            manifest_path=manifest_path,
            summary_json=sum_path,
            ckpt_dir=ckpt_dir,
            gcs_seed_prefix=None,
            out_json=out_path,
            device_str="cpu",
            rrc_n_symbols=16,
            ofdm_n_symbols=n_ofdm_syms,
        )

#!/usr/bin/env python3
"""Deterministic CPU algebraic, N=40,960 scalability & payload-only gating audit for Paper 6 (`v1.2`).

IMPORTANT INTEGRITY BOUNDARY:
All numbers emitted by this script are explicitly labeled
`CPU_ALGEBRAIC_SCALABILITY_AND_SYNTHETIC_CONTROL_AUDIT_NOT_REAL_RF_RECORDINGS` to verify official
MIT RFChallenge waveform physics (`QPSK_RRC` & `OFDM_QPSK` at `N = 40,960`), Gate 1/2
counterexamples, fixed soft-LLR bit conventions, 0.00% parameter-matched controls, and held-out
payload-only gating behavior before any GPU allocation. Real RFChallenge LOIO & 3GPP RFSS claims
require authorized Colab A100 runs on recorded RF datasets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projsep_phy.shrinkage_gates import (
    QPSK_PM1,
    QPSK_UNIT,
    blind_evm_continuous_shrinkage,
    blind_evm_hard_switch,
    fixed_weight_cancel,
    full_cancel,
    make_payload_mask,
    pilot_anchored_shrinkage,
    qpsk_ber,
    qpsk_bits_to_symbols,
    qpsk_symbols_to_bits,
    raw_bypass,
)
from projsep_phy.subspace_ops import (
    OfficialOFDMSubspaceOperator,
    OfficialRRCSubspaceOperator,
    measure_rrc_mismatch_leakage,
    official_rrc_demodulate,
    official_rrc_modulate,
    qpsk_bit1_logits,
)
from projsep_phy.unfolding_net import PlainResidualSeparator, ProjSepUnfoldingNet


def run_official_rrc_and_ofdm_audit() -> dict[str, object]:
    rng = np.random.default_rng(20261205)

    # 1. Official MIT RFChallenge QPSK_RRC at full N = 40,960 (K = 2,560 symbols, 5,120 bits)
    rrc_op = OfficialRRCSubspaceOperator(n_symbols=2560, sps=16, beta=0.5, span_syms=8, offset=8)
    bits_rrc = rng.integers(0, 2, size=rrc_op.n_symbols * 2)
    syms_rrc = qpsk_bits_to_symbols(bits_rrc)
    wave_lin = official_rrc_modulate(syms_rrc, sps=16, beta=0.5, span_syms=8, offset=8)
    rx_lin = official_rrc_demodulate(wave_lin, sps=16, beta=0.5, span_syms=8, offset=8)
    lin_loopback_ber = qpsk_ber(rx_lin, syms_rrc)

    wave_circ = rrc_op.synthesize(syms_rrc)
    rx_circ = rrc_op.matched_sample(wave_circ)
    circ_loopback_ber = qpsk_ber(rx_circ, syms_rrc)
    interior_diff = float(np.max(np.abs(wave_lin[128:-128] - wave_circ[128:-128])))

    i_rand_rrc = rng.standard_normal(rrc_op.n_samples) + 1j * rng.standard_normal(rrc_op.n_samples)
    mp_diff_rrc = float(
        np.max(np.abs(rrc_op.matched_sample(rrc_op.project_in_np(i_rand_rrc)) - rrc_op.matched_sample(i_rand_rrc)))
    )
    mismatch_rrc = measure_rrc_mismatch_leakage(rrc_op, syms_rrc)

    # 2. Official MIT RFChallenge OFDM_QPSK at full N = 40,960 (512 OFDM syms x 56 carriers = 28,672 syms)
    ofdm_op = OfficialOFDMSubspaceOperator(
        n_ofdm_syms=512, nfft=64, cp_len=16, guard_lower=4, guard_upper=3, dc_null=True
    )
    bits_ofdm = rng.integers(0, 2, size=ofdm_op.n_symbols * 2)
    syms_ofdm = qpsk_bits_to_symbols(bits_ofdm)
    wave_ofdm = ofdm_op.synthesize(syms_ofdm)
    rx_ofdm = ofdm_op.matched_sample(wave_ofdm)
    ofdm_loopback_ber = qpsk_ber(rx_ofdm, syms_ofdm)
    ofdm_mh_minus_i = float(
        np.max(np.abs(ofdm_op.M_rx_blk @ ofdm_op.H_blk - np.eye(ofdm_op.n_active)))
    )
    ofdm_mrx_pi_spectral = float(
        np.linalg.norm(ofdm_op.M_rx_blk @ ofdm_op.Pi_blk - ofdm_op.M_rx_blk, ord=2)
    )
    ofdm_mpinv_pi_spectral = float(
        np.linalg.norm(ofdm_op.M_pinv_blk @ ofdm_op.Pi_blk - ofdm_op.M_pinv_blk, ord=2)
    )
    # Explicit CP-only interference witness showing official CP-strip M_rx != M_rx @ Pi
    cp_only = np.zeros(ofdm_op.sym_len, dtype=np.complex128)
    cp_only[: ofdm_op.cp_len] = 1.0 / np.sqrt(float(ofdm_op.cp_len))
    cp_before_norm = float(np.linalg.norm(ofdm_op.M_rx_blk @ cp_only))
    cp_after_term_norm = float(np.linalg.norm(ofdm_op.M_rx_blk @ (ofdm_op.Pi_blk @ cp_only)))

    # 3. Fixed soft-LLR bit convention check against PyTorch BCEWithLogitsLoss (0/8 bit errors!)
    qpsk_all = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=torch.float32
    ) / np.sqrt(2.0)
    true_bits_np = qpsk_symbols_to_bits(QPSK_UNIT)
    true_bits_t = torch.from_numpy(true_bits_np.astype(np.float32)).reshape(4, 2)
    logits_b1 = qpsk_bit1_logits(qpsk_all, noise_var=0.5)
    bce_loss = float(nn.BCEWithLogitsLoss()(logits_b1, true_bits_t).item())
    pred_bits = (logits_b1 > 0.0).to(torch.int64).reshape(-1).numpy()
    llr_bit_errors = int(np.sum(pred_bits != true_bits_np))

    # 4. Exact 0.00% param-matched & N=40,960 memory/timing audit for BOTH RRC & OFDM
    torch.manual_seed(42)
    unfold_rrc = ProjSepUnfoldingNet(rrc_op, n_stages=3, hidden_ch=24).eval()
    plain_6ch = PlainResidualSeparator(n_stages=3, hidden_ch=24, input_mode="matched_6ch").eval()
    plain_6ch.load_state_dict(unfold_rrc.state_dict())  # EXACT tied weights!
    unfold_ofdm = ProjSepUnfoldingNet(ofdm_op, n_stages=3, hidden_ch=24).eval()
    unfold_ofdm.load_state_dict(unfold_rrc.state_dict())

    y_t = torch.randn(1, 2, 40960)
    tracemalloc.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        s_u_rrc, i_u_rrc = unfold_rrc(y_t)
        rrc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        s_u_ofdm, i_u_ofdm = unfold_ofdm(y_t)
        ofdm_ms = (time.perf_counter() - t1) * 1000.0
        s_p_none, _ = plain_6ch(y_t, terminal_proj=None)
        s_p_rrc, _ = plain_6ch(y_t, terminal_proj=rrc_op)
        s_p_ofdm, _ = plain_6ch(y_t, terminal_proj=ofdm_op)
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sp_none_c = s_p_none[0, 0].numpy() + 1j * s_p_none[0, 1].numpy()
    sp_rrc_c = s_p_rrc[0, 0].numpy() + 1j * s_p_rrc[0, 1].numpy()
    sp_ofdm_c = s_p_ofdm[0, 0].numpy() + 1j * s_p_ofdm[0, 1].numpy()
    plain_term_diff_rrc = float(np.max(np.abs(rrc_op.matched_sample(sp_none_c) - rrc_op.matched_sample(sp_rrc_c))))
    plain_term_diff_ofdm = float(
        np.max(np.abs(ofdm_op.matched_sample(sp_none_c) - ofdm_op.matched_sample(sp_ofdm_c)))
    )

    # Verify null-channel perturbation DOES alter ProjSepUnfoldingNet matched output
    _, null_delta = rrc_op.decompose_torch(torch.randn(1, 2, 40960) * 0.5)
    with torch.no_grad():
        s_u_pert, _ = unfold_rrc(y_t + null_delta)
    su0_c = s_u_rrc[0, 0].numpy() + 1j * s_u_rrc[0, 1].numpy()
    su1_c = s_u_pert[0, 0].numpy() + 1j * s_u_pert[0, 1].numpy()
    unfold_null_sensitivity = float(np.max(np.abs(rrc_op.matched_sample(su0_c) - rrc_op.matched_sample(su1_c))))

    # 5. Gate 1 & Gate 2 Counterexamples + small-energy pilot witness
    a_true = np.array([1 + 1j, 1 + 1j], dtype=np.complex128)
    z_obs = np.array([0.1 + 1j, 2.0 + 1j], dtype=np.complex128)
    v_est = np.array([0.5 + 0j, 1.0 + 0j], dtype=np.complex128)
    dec_raw = raw_bypass(z_obs, v_est, constellation=QPSK_PM1)
    dec_blind_fixed = blind_evm_continuous_shrinkage(
        z_obs, v_est, constellation=QPSK_PM1, fixed_initial_decision=True
    )
    dec_blind_global = blind_evm_continuous_shrinkage(
        z_obs, v_est, constellation=QPSK_PM1, fixed_initial_decision=False
    )
    dec_pilot_sym0 = pilot_anchored_shrinkage(
        z_obs, v_est, pilot_indices=np.array([0]), pilot_symbols=a_true[:1]
    )

    # 1-symbol witness where EVEN global-grid blind EVM flips bit from 0 to 1 while reducing EVM to ~0
    a_1sym = np.array([1 + 1j], dtype=np.complex128)
    z_1sym = np.array([0.05 + 1j], dtype=np.complex128)
    v_1sym = np.array([1.5 + 0j], dtype=np.complex128)
    dec_1sym_global = blind_evm_continuous_shrinkage(
        z_1sym, v_1sym, constellation=QPSK_PM1, fixed_initial_decision=False
    )

    # Gate 2 small-energy pilot witness (1e-14 pilot energy MUST NOT snap to gamma=0)
    z_small = np.array([1e-7 + 1e-7j, 1e-7 - 1e-7j], dtype=np.complex128)
    a_small = np.array([0.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
    v_small = z_small.copy()
    dec_small = pilot_anchored_shrinkage(
        z_small, v_small, pilot_indices=np.array([0]), pilot_symbols=a_small[:1]
    )

    unfold_params = sum(p.numel() for p in unfold_rrc.parameters())
    plain_params = sum(p.numel() for p in plain_6ch.parameters())

    return {
        "official_qpsk_rrc_N40960": {
            "n_samples": rrc_op.n_samples,
            "n_symbols": rrc_op.n_symbols,
            "sps": rrc_op.sps,
            "beta": rrc_op.beta,
            "span_syms": rrc_op.span_syms,
            "offset": rrc_op.offset,
            "official_linear_loopback_ber": lin_loopback_ber,
            "fft_operator_loopback_ber": circ_loopback_ber,
            "linear_vs_fft_interior_linf": interior_diff,
            "mp_minus_m_linf": mp_diff_rrc,
            "mismatch_leakage_boundaries": mismatch_rrc,
        },
        "official_ofdm_qpsk_N40960": {
            "n_samples": ofdm_op.n_samples,
            "n_ofdm_syms": ofdm_op.n_ofdm_syms,
            "nfft": ofdm_op.nfft,
            "cp_len": ofdm_op.cp_len,
            "active_subcarriers": ofdm_op.n_active,
            "n_symbols": ofdm_op.n_symbols,
            "official_cp_strip_loopback_ber": ofdm_loopback_ber,
            "mrx_h_minus_i_linf": ofdm_mh_minus_i,
            "mrx_pi_minus_mrx_spectral_norm": ofdm_mrx_pi_spectral,
            "mpinv_pi_minus_mpinv_spectral_norm": ofdm_mpinv_pi_spectral,
            "cp_only_witness_before_norm": cp_before_norm,
            "cp_only_witness_after_terminal_proj_norm": cp_after_term_norm,
        },
        "soft_llr_bit_convention": {
            "clean_bits": 8,
            "bce_with_logits_bit_errors": llr_bit_errors,
            "noiseless_bce_loss_at_N0_0p5": round(bce_loss, 6),
        },
        "n40960_scalability_and_param_parity": {
            "unfolding_param_count": unfold_params,
            "plain_matched_6ch_param_count": plain_params,
            "param_delta_pct": round(100.0 * (unfold_params - plain_params) / plain_params, 4),
            "rrc_mixture_conservation_linf": float((s_u_rrc + i_u_rrc - y_t).abs().max().item()),
            "ofdm_mixture_conservation_linf": float((s_u_ofdm + i_u_ofdm - y_t).abs().max().item()),
            "tied_weight_plain_term_proj_mf_diff_rrc": plain_term_diff_rrc,
            "tied_weight_plain_term_proj_mf_diff_ofdm_cpstrip": plain_term_diff_ofdm,
            "unfold_rrc_null_channel_mf_sensitivity": unfold_null_sensitivity,
            "rrc_n40960_cpu_forward_ms": round(rrc_ms, 2),
            "ofdm_n40960_cpu_forward_ms": round(ofdm_ms, 2),
            "python_tracemalloc_peak_mib": round(peak_py_bytes / (1024.0 * 1024.0), 3),
        },
        "gate1_and_gate2_witnesses": {
            "two_symbol_raw_ber": qpsk_ber(dec_raw.symbols_out, a_true),
            "two_symbol_raw_blind_sq_dist": round(dec_raw.proxy_after, 6),
            "two_symbol_fixed_dec_gamma": round(dec_blind_fixed.gamma, 6),
            "two_symbol_fixed_dec_sq_dist": round(dec_blind_fixed.proxy_after, 6),
            "two_symbol_fixed_dec_ber": qpsk_ber(dec_blind_fixed.symbols_out, a_true),
            "two_symbol_default_grid_gamma": round(dec_blind_global.gamma, 6),
            "two_symbol_default_grid_sq_dist": round(dec_blind_global.proxy_after, 6),
            "two_symbol_default_grid_ber": qpsk_ber(dec_blind_global.symbols_out, a_true),
            "two_symbol_pilot_sym0_gamma": round(dec_pilot_sym0.gamma, 6),
            "two_symbol_pilot_sym0_ber": qpsk_ber(dec_pilot_sym0.symbols_out, a_true),
            "one_symbol_global_grid_gamma": round(dec_1sym_global.gamma, 6),
            "one_symbol_global_grid_sq_dist": round(dec_1sym_global.proxy_after, 6),
            "one_symbol_global_grid_ber": qpsk_ber(dec_1sym_global.symbols_out, a_1sym),
            "small_energy_1e_14_pilot_gamma": round(dec_small.gamma, 6),
            "small_energy_1e_14_pilot_mse_after": dec_small.proxy_after,
        },
    }


def run_synthetic_payload_only_gating_control() -> dict[str, object]:
    """Held-out payload-only gating audit across 8 shared-separator policies & 4 SIR regimes."""
    rng = np.random.default_rng(42)
    n_frames = 400
    k_syms = 128
    pilot_idx = np.arange(0, k_syms, 16)  # 8/128 = 6.25% pilots
    payload_mask = make_payload_mask(k_syms, pilot_idx)  # 120/128 = 93.75% held-out payload!
    rho_p = len(pilot_idx) / k_syms
    snr_db = 14.0
    noise_std = 10.0 ** (-snr_db / 20.0)

    scenarios = [
        {"name": "strong_interferer_accurate_sep_SIR_-6dB", "sir_db": -6.0, "sep_err_scale": 0.25, "scale_bias": 1.0},
        {"name": "ood_interferer_overcancel_SIR_0dB", "sir_db": 0.0, "sep_err_scale": 0.85, "scale_bias": 1.45},
        {"name": "weak_interferer_hallucination_SIR_+9dB", "sir_db": 9.0, "sep_err_scale": 1.60, "scale_bias": 1.20},
        {"name": "clean_channel_artifact_SIR_inf", "sir_db": None, "sep_err_scale": 0.45, "scale_bias": 0.0},
    ]

    policy_names = (
        "raw_bypass",
        "full_cancel",
        "fixed_0.50",
        "blind_evm_hard_switch",
        "blind_evm_continuous",
        "blind_evm_guarded_m0.15",
        "pilot_anchored_6.25pct",
        "pilot_anchored_guarded_m0.15",
    )

    summary: dict[str, object] = {
        "evaluation_protocol": {
            "scoring_scope": "HELD_OUT_PAYLOAD_SYMBOLS_ONLY",
            "total_symbols_per_frame": k_syms,
            "pilot_symbols_per_frame": len(pilot_idx),
            "payload_symbols_scored_per_frame": int(np.sum(payload_mask)),
            "pilot_fraction_rho_p": rho_p,
            "pilot_spectral_efficiency_factor": round(1.0 - rho_p, 4),
            "blind_spectral_efficiency_factor": 1.0,
            "n_frames_per_scenario": n_frames,
        },
        "scenarios": {},
    }

    for sc in scenarios:
        metrics: dict[str, dict[str, float]] = {
            name: {"ber_sum": 0.0, "harm_frames": 0.0, "tie_frames": 0.0, "gamma_sum": 0.0}
            for name in policy_names
        }
        for _ in range(n_frames):
            a = rng.choice(QPSK_UNIT, size=k_syms)
            n = (rng.standard_normal(k_syms) + 1j * rng.standard_normal(k_syms)) * (
                noise_std / np.sqrt(2.0)
            )
            if sc["sir_db"] is None:
                v_true = np.zeros(k_syms, dtype=np.complex128)
                v_hat = (
                    rng.standard_normal(k_syms) + 1j * rng.standard_normal(k_syms)
                ) * (float(sc["sep_err_scale"]) / np.sqrt(2.0))
            else:
                i_std = 10.0 ** (-float(sc["sir_db"]) / 20.0)
                v_true = (
                    rng.standard_normal(k_syms) + 1j * rng.standard_normal(k_syms)
                ) * (i_std / np.sqrt(2.0))
                err = (
                    rng.standard_normal(k_syms) + 1j * rng.standard_normal(k_syms)
                ) * (i_std * float(sc["sep_err_scale"]) / np.sqrt(2.0))
                v_hat = float(sc["scale_bias"]) * v_true + err

            z = a + v_true + n
            ber_raw = qpsk_ber(z, a, eval_mask=payload_mask)

            decisions = {
                "raw_bypass": raw_bypass(z, v_hat),
                "full_cancel": full_cancel(z, v_hat),
                "fixed_0.50": fixed_weight_cancel(z, v_hat, 0.50),
                "blind_evm_hard_switch": blind_evm_hard_switch(z, v_hat),
                "blind_evm_continuous": blind_evm_continuous_shrinkage(z, v_hat, min_rel_gain=0.0),
                "blind_evm_guarded_m0.15": blind_evm_continuous_shrinkage(z, v_hat, min_rel_gain=0.15),
                "pilot_anchored_6.25pct": pilot_anchored_shrinkage(
                    z, v_hat, pilot_idx, a[pilot_idx], min_rel_gain=0.0
                ),
                "pilot_anchored_guarded_m0.15": pilot_anchored_shrinkage(
                    z, v_hat, pilot_idx, a[pilot_idx], min_rel_gain=0.15
                ),
            }
            for pname, dec in decisions.items():
                ber_p = qpsk_ber(dec.symbols_out, a, eval_mask=payload_mask)
                metrics[pname]["ber_sum"] += ber_p
                metrics[pname]["harm_frames"] += 1.0 if ber_p > ber_raw else 0.0
                metrics[pname]["tie_frames"] += 1.0 if ber_p == ber_raw else 0.0
                metrics[pname]["gamma_sum"] += dec.gamma

        summary["scenarios"][str(sc["name"])] = {  # type: ignore[index]
            pname: {
                "mean_payload_ber": round(vals["ber_sum"] / n_frames, 5),
                "payload_harm_rate": round(vals["harm_frames"] / n_frames, 4),
                "payload_tie_rate": round(vals["tie_frames"] / n_frames, 4),
                "mean_gamma": round(vals["gamma_sum"] / n_frames, 3),
                "spectral_efficiency_factor": round(1.0 - rho_p, 4) if "pilot_" in pname else 1.0,
            }
            for pname, vals in metrics.items()
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 6 v1.2 CPU algebraic & scalability audit")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "cpu_phy_mechanism_audit.json",
    )
    args = parser.parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "audit_type": "CPU_ALGEBRAIC_SCALABILITY_AND_SYNTHETIC_CONTROL_AUDIT_NOT_REAL_RF_RECORDINGS",
        "official_physics_and_scalability": run_official_rrc_and_ofdm_audit(),
        "synthetic_payload_only_gating_control": run_synthetic_payload_only_gating_control(),
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

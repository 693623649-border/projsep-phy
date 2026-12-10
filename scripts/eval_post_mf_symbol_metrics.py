#!/usr/bin/env python3
"""Read-only post-matched-filter symbol EVM & effective SINR evaluator for Paper 6 (NB-P6-v14-3 Part 1)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projsep_phy.shrinkage_gates import (
    blind_evm_continuous_shrinkage,
    blind_evm_hard_switch,
    full_cancel,
    make_payload_mask,
    pilot_anchored_dual_shrinkage,
    qpsk_symbols_to_bits,
    raw_bypass,
)
from projsep_phy.subspace_ops import (
    BaseSubspaceOperator,
    OfficialFiniteRRCSubspaceOperator,
    OfficialOFDMSubspaceOperator,
)
from projsep_phy.unfolding_net import PlainResidualSeparator, ProjSepUnfoldingNet

POST_MF_POLICIES: tuple[str, ...] = (
    "raw_bypass",
    "full_cancel",
    "blind_evm_hard_switch",
    "blind_evm_efloor_val_locked",
    "pilot_dual_val_locked",
)


def _load_runner_module() -> ModuleType:
    runner_path = Path(__file__).resolve().parent / "colab_pilot_runner.py"
    spec = importlib.util.spec_from_file_location("colab_pilot_runner", runner_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {runner_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_payload_symbol_metrics(z_out: np.ndarray, a_true: np.ndarray) -> dict[str, float]:
    """Compute post-MF constellation EVM_rms, EVM_dB, effective SINR, and phase-sensitive SI-SINR."""
    z_c = np.asarray(z_out, dtype=np.complex128).ravel()
    a_c = np.asarray(a_true, dtype=np.complex128).ravel()
    if z_c.size == 0 or z_c.shape != a_c.shape:
        raise ValueError(f"Mismatched symbol shapes: z_out={z_c.shape}, a_true={a_c.shape}")

    ref_pow = float(np.mean(np.abs(a_c) ** 2)) + 1e-12
    err_pow = float(np.mean(np.abs(z_c - a_c) ** 2))
    evm_rms = math.sqrt(max(err_pow, 0.0) / ref_pow)
    evm_db = 20.0 * math.log10(max(evm_rms, 1e-12))
    eff_sinr_db = -evm_db

    denom = float(np.real(np.vdot(a_c, a_c))) + 1e-12
    alpha = float(np.real(np.vdot(a_c, z_c))) / denom
    s_proj = alpha * a_c
    e_noise = z_c - s_proj
    p_sig = float(np.real(np.vdot(s_proj, s_proj)))
    p_err = float(np.real(np.vdot(e_noise, e_noise)))
    if p_sig <= 1e-12 or alpha <= 0.0:
        si_sinr_sym_db = -100.0
    elif p_err <= 1e-12:
        si_sinr_sym_db = 100.0
    else:
        si_sinr_sym_db = max(-100.0, min(100.0, 10.0 * math.log10(p_sig / p_err)))

    return {
        "evm_rms": round(evm_rms, 8),
        "evm_db": round(evm_db, 6),
        "eff_sinr_db": round(eff_sinr_db, 6),
        "si_sinr_sym_db": round(si_sinr_sym_db, 6),
    }


def _build_subspace_op(wf: str, rrc_n_symbols: int, ofdm_n_symbols: int) -> BaseSubspaceOperator:
    if wf == "QPSK_RRC":
        return OfficialFiniteRRCSubspaceOperator(
            n_symbols=rrc_n_symbols, sps=16, beta=0.5, span_syms=8, offset=8
        )
    if wf == "OFDM_QPSK":
        return OfficialOFDMSubspaceOperator(
            n_ofdm_syms=ofdm_n_symbols, nfft=64, cp_len=16, guard_lower=4, guard_upper=3, dc_null=True
        )
    raise ValueError(f"Unsupported waveform: {wf}")


def _resolve_checkpoint(
    ckpt_name: str,
    ckpt_dir: Path | None,
    gcs_seed_prefix: str | None,
    runner: ModuleType,
) -> Path:
    if ckpt_dir is not None:
        p = ckpt_dir / ckpt_name
        if p.is_file():
            return p
    if gcs_seed_prefix:
        cache_dir = ckpt_dir if ckpt_dir is not None else Path("/tmp/paper6_post_mf_ckpts")
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_p = cache_dir / ckpt_name
        if local_p.is_file():
            return local_p
        remote_uri = f"{gcs_seed_prefix.rstrip('/')}/{ckpt_name}"
        if runner._gcs_try_download(remote_uri, local_p):
            return local_p
    raise FileNotFoundError(f"Checkpoint {ckpt_name} not found locally in {ckpt_dir} or GCS {gcs_seed_prefix}")


def _mean_metric_dict(rows: list[dict[str, float]]) -> dict[str, float] | None:
    if not rows:
        return None
    keys = rows[0].keys()
    return {k: round(sum(r[k] for r in rows) / len(rows), 6) for k in keys}


def _replay_arch_post_mf(
    *,
    model: nn.Module,
    op: BaseSubspaceOperator,
    pool: Any,
    test_families: list[str],
    eval_seed: int,
    frames_per_sir: int,
    sir_grid: tuple[float | None, ...],
    val_locked_gate_params: dict[str, Any],
    terminal_proj: BaseSubspaceOperator | None,
    expected_overall_eval: dict[str, Any],
    ber_tol: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(eval_seed)
    pilot_idx = np.arange(0, op.n_symbols, 16)
    payload_mask = make_payload_mask(op.n_symbols, pilot_idx)
    n_payload_bits = int(2 * np.sum(payload_mask))

    blind_p = val_locked_gate_params["blind_efloor_val"]
    pilot_p = val_locked_gate_params["pilot_dual_val"]
    b_m = float(blind_p["min_rel_gain"])
    b_r = float(blind_p["min_rms_floor"])
    p_m = float(pilot_p["min_rel_gain"])
    p_d = float(pilot_p["min_cos_gain"])
    p_r = float(pilot_p["min_rms_floor"])

    device = next(model.parameters()).device
    model.eval()
    by_sir: dict[str, dict[str, Any]] = {}
    agg_ber: dict[str, list[float]] = {p: [] for p in POST_MF_POLICIES}
    agg_finite: dict[str, list[dict[str, float]]] = {p: [] for p in POST_MF_POLICIES}
    agg_clean: dict[str, list[dict[str, float]]] = {p: [] for p in POST_MF_POLICIES}
    frame_records: list[dict[str, Any]] = []

    runner = _load_runner_module()
    for sir_db in sir_grid:
        sir_key = "inf_clean" if sir_db is None else f"{int(sir_db):+d}dB"
        y_t, _, syms_np, _, batch_meta = runner.synthesize_exact_sir_batch(
            pool=pool,
            op=op,
            families=test_families,
            split="test",
            batch_size=frames_per_sir,
            sir_values=sir_db,
            snr_db=16.0,
            rng=rng,
            return_meta=True,
        )
        i_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for st in range(0, y_t.shape[0], 16):
                y_dev = y_t[st : st + 16].to(device=device, dtype=torch.float32)
                if isinstance(model, PlainResidualSeparator):
                    _, ic = model(y_dev, terminal_proj=terminal_proj)
                else:
                    _, ic = model(y_dev)
                i_chunks.append(ic.cpu())
        i_hat_np = torch.cat(i_chunks, dim=0).numpy()
        y_np = y_t.numpy()

        sir_rows: dict[str, list[dict[str, float]]] = {p: [] for p in POST_MF_POLICIES}
        for b in range(frames_per_sir):
            y_c = y_np[b, 0] + 1j * y_np[b, 1]
            i_c = i_hat_np[b, 0] + 1j * i_hat_np[b, 1]
            z = op.matched_sample(y_c)
            v_hat = op.matched_sample(i_c)
            a_t = syms_np[b]
            true_bits = qpsk_symbols_to_bits(a_t[payload_mask])
            decs = {
                "raw_bypass": raw_bypass(z, v_hat),
                "full_cancel": full_cancel(z, v_hat),
                "blind_evm_hard_switch": blind_evm_hard_switch(z, v_hat),
                "blind_evm_efloor_val_locked": blind_evm_continuous_shrinkage(
                    z, v_hat, min_rel_gain=b_m, min_rms_floor=b_r
                ),
                "pilot_dual_val_locked": pilot_anchored_dual_shrinkage(
                    z, v_hat, pilot_idx, a_t[pilot_idx], min_rel_gain=p_m, min_cos_gain=p_d, min_rms_floor=p_r
                ),
            }
            rec_metrics: dict[str, dict[str, float]] = {}
            for pname, dec in decs.items():
                est_bits = qpsk_symbols_to_bits(dec.symbols_out[payload_mask])
                ber_p = float(np.sum(est_bits != true_bits) / max(1, n_payload_bits))
                agg_ber[pname].append(ber_p)
                sym_m = compute_payload_symbol_metrics(dec.symbols_out[payload_mask], a_t[payload_mask])
                sir_rows[pname].append(sym_m)
                rec_metrics[pname] = sym_m
                if sir_db is None:
                    agg_clean[pname].append(sym_m)
                else:
                    agg_finite[pname].append(sym_m)

            meta_b = batch_meta[b]
            frame_records.append(
                {
                    "sir_key": sir_key,
                    "sir_db": meta_b["sir_db"],
                    "frame_idx": b,
                    "family": str(meta_b["family"]),
                    "recording_idx": int(meta_b["recording_idx"]),
                    "crop_start": int(meta_b["crop_start"]),
                    "metrics_by_policy": rec_metrics,
                }
            )
        by_sir[sir_key] = {p: _mean_metric_dict(sir_rows[p]) for p in POST_MF_POLICIES}

    ber_audit: dict[str, dict[str, float]] = {}
    for pname in POST_MF_POLICIES:
        recomputed = float(np.mean(agg_ber[pname]))
        expected = float(expected_overall_eval[pname]["mean_payload_ber"])
        diff = abs(recomputed - expected)
        if diff > ber_tol:
            raise ValueError(
                f"BER alignment failure on policy {pname}: recomputed={recomputed:.6f}, "
                f"summary={expected:.6f}, diff={diff:.6e} > tol={ber_tol:.6e}"
            )
        ber_audit[pname] = {
            "recomputed_overall_ber": round(recomputed, 6),
            "summary_overall_ber": round(expected, 6),
            "abs_diff": round(diff, 8),
        }

    return {
        "ber_alignment_audit": ber_audit,
        "overall_finite_sir": {p: _mean_metric_dict(agg_finite[p]) for p in POST_MF_POLICIES},
        "inf_clean": {p: _mean_metric_dict(agg_clean[p]) for p in POST_MF_POLICIES},
        "by_sir": by_sir,
    }, frame_records


def _paired_finite_metric_ci(
    records_ref: list[dict[str, Any]],
    records_cand: list[dict[str, Any]],
    policy_ref: str,
    policy_cand: str,
    metric_key: str,
    runner: ModuleType,
    seed: int = 42,
) -> dict[str, Any]:
    ref_map = {(str(r["sir_key"]), int(r["frame_idx"])): r for r in records_ref if r["sir_db"] is not None}
    cand_map = {(str(r["sir_key"]), int(r["frame_idx"])): r for r in records_cand if r["sir_db"] is not None}
    if set(ref_map.keys()) != set(cand_map.keys()):
        raise ValueError("Mismatched finite-SIR frame grids for paired CI")
    deltas: list[tuple[tuple[str, int], float]] = []
    for k in sorted(ref_map.keys()):
        rr = ref_map[k]
        cr = cand_map[k]
        rec_key = (str(cr["family"]), int(cr["recording_idx"]))
        if rec_key != (str(rr["family"]), int(rr["recording_idx"])) or int(cr["crop_start"]) != int(rr["crop_start"]):
            raise ValueError(f"Frame metadata mismatch at {k}")
        dv = float(cr["metrics_by_policy"][policy_cand][metric_key]) - float(
            rr["metrics_by_policy"][policy_ref][metric_key]
        )
        deltas.append((rec_key, dv))
    pt, lo, hi = runner._recording_cluster_bootstrap_ci(deltas, n_boot=2000, seed=seed)
    return {
        "n_frames": len(deltas),
        "n_unique_recordings": len({rk for rk, _ in deltas}),
        "mean_delta": pt,
        "rec_cluster_ci95": [lo, hi],
    }


def evaluate_post_mf_metrics(
    *,
    data_root: Path,
    manifest_path: Path,
    summary_json: Path,
    ckpt_dir: Path | None,
    gcs_seed_prefix: str | None,
    out_json: Path,
    device_str: str = "auto",
    ber_tol: float = 2e-5,
    rrc_n_symbols: int = 2560,
    ofdm_n_symbols: int = 512,
) -> dict[str, Any]:
    """Replay checkpoints against frozen deterministic splits and verify exact BER alignment."""
    runner = _load_runner_module()
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    if summary.get("runner_version") != "v1.4":
        raise ValueError(f"Expected runner_version='v1.4', got {summary.get('runner_version')!r}")
    seed = int(summary["seed"])
    n_stages = int(summary.get("n_stages", 8))
    hidden_ch = int(summary.get("hidden_ch", 64))

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    pool = runner.RFChallengeRecordingPool(data_root, manifest_path)
    out_splits: dict[str, dict[str, Any]] = {}
    for wf, fam_map in summary["results"].items():
        op = _build_subspace_op(wf, rrc_n_symbols=rrc_n_symbols, ofdm_n_symbols=ofdm_n_symbols)
        out_splits[wf] = {}
        for hf, sp in fam_map.items():
            split_offset = int(runner._SPLIT_SEED_OFFSETS[hf])
            eval_seed = (30001 + seed + split_offset) if hf == "none_id" else (40001 + seed + split_offset)
            test_families = list(sp["test_families"])
            frames_per_sir = int(sp["archs"]["archA_plain_matched6ch"]["eval"]["frames_per_sir"])

            ckpt_a = _resolve_checkpoint(
                f"best_{wf}_{hf}_archA_plain_matched6ch_seed{seed}.pt", ckpt_dir, gcs_seed_prefix, runner
            )
            ckpt_c = _resolve_checkpoint(
                f"best_{wf}_{hf}_archC_projsep_unfolding_seed{seed}.pt", ckpt_dir, gcs_seed_prefix, runner
            )

            model_a = PlainResidualSeparator(n_stages=n_stages, hidden_ch=hidden_ch, input_mode="matched_6ch").to(device)
            model_a.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=True))
            model_c = ProjSepUnfoldingNet(op, n_stages=n_stages, hidden_ch=hidden_ch).to(device)
            model_c.load_state_dict(torch.load(ckpt_c, map_location=device, weights_only=True))

            res_a, rec_a = _replay_arch_post_mf(
                model=model_a,
                op=op,
                pool=pool,
                test_families=test_families,
                eval_seed=eval_seed,
                frames_per_sir=frames_per_sir,
                sir_grid=runner.FULL_SIR_GRID_DB,
                val_locked_gate_params=sp["archs"]["archA_plain_matched6ch"]["eval"]["val_locked_gate_params"],
                terminal_proj=None,
                expected_overall_eval=sp["archs"]["archA_plain_matched6ch"]["eval"]["overall_mean_across_sir"],
                ber_tol=ber_tol,
            )
            res_b, _ = _replay_arch_post_mf(
                model=model_a,
                op=op,
                pool=pool,
                test_families=test_families,
                eval_seed=eval_seed,
                frames_per_sir=frames_per_sir,
                sir_grid=runner.FULL_SIR_GRID_DB,
                val_locked_gate_params=sp["archs"]["archB_plain_terminal_proj_tied"]["eval"]["val_locked_gate_params"],
                terminal_proj=op,
                expected_overall_eval=sp["archs"]["archB_plain_terminal_proj_tied"]["eval"]["overall_mean_across_sir"],
                ber_tol=ber_tol,
            )
            res_c, rec_c = _replay_arch_post_mf(
                model=model_c,
                op=op,
                pool=pool,
                test_families=test_families,
                eval_seed=eval_seed,
                frames_per_sir=frames_per_sir,
                sir_grid=runner.FULL_SIR_GRID_DB,
                val_locked_gate_params=sp["archs"]["archC_projsep_unfolding"]["eval"]["val_locked_gate_params"],
                terminal_proj=None,
                expected_overall_eval=sp["archs"]["archC_projsep_unfolding"]["eval"]["overall_mean_across_sir"],
                ber_tol=ber_tol,
            )

            paired_deltas: dict[str, dict[str, Any]] = {}
            for mkey in ("eff_sinr_db", "evm_db"):
                paired_deltas[f"archC_minus_archA_blind_efloor_val_{mkey}"] = _paired_finite_metric_ci(
                    rec_a, rec_c, "blind_evm_efloor_val_locked", "blind_evm_efloor_val_locked", mkey, runner
                )
                paired_deltas[f"archC_minus_archA_pilot_dual_val_{mkey}"] = _paired_finite_metric_ci(
                    rec_a, rec_c, "pilot_dual_val_locked", "pilot_dual_val_locked", mkey, runner
                )
                paired_deltas[f"archC_blind_efloor_val_minus_raw_{mkey}"] = _paired_finite_metric_ci(
                    rec_c, rec_c, "raw_bypass", "blind_evm_efloor_val_locked", mkey, runner
                )
                paired_deltas[f"archC_pilot_dual_val_minus_raw_{mkey}"] = _paired_finite_metric_ci(
                    rec_c, rec_c, "raw_bypass", "pilot_dual_val_locked", mkey, runner
                )

            out_splits[wf][hf] = {
                "archs": {
                    "archA_plain_matched6ch": res_a,
                    "archB_plain_terminal_proj_tied": res_b,
                    "archC_projsep_unfolding": res_c,
                },
                "paired_finite_sir_deltas": paired_deltas,
            }

    payload = {
        "runner_version": "v1.4",
        "seed": seed,
        "summary_json": str(summary_json),
        "ber_tol": ber_tol,
        "results": out_splits,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Paper 6 post-MF symbol EVM and effective SINR.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--gcs-seed-prefix", type=str, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--ber-tol", type=float, default=2e-5)
    parser.add_argument("--rrc-n-symbols", type=int, default=2560)
    parser.add_argument("--ofdm-n-symbols", type=int, default=512)
    args = parser.parse_args(argv)

    payload = evaluate_post_mf_metrics(
        data_root=args.data_root,
        manifest_path=args.manifest_path,
        summary_json=args.summary_json,
        ckpt_dir=args.ckpt_dir,
        gcs_seed_prefix=args.gcs_seed_prefix,
        out_json=args.out_json,
        device_str=args.device,
        ber_tol=args.ber_tol,
        rrc_n_symbols=args.rrc_n_symbols,
        ofdm_n_symbols=args.ofdm_n_symbols,
    )
    print(f"POST_MF_EVAL_OK seed={payload['seed']} out={args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

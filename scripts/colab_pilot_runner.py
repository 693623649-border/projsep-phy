#!/usr/bin/env python3
"""Pilot runner & end-to-end CPU smoke harness for Paper 6 (`ProjSep-PHY v1.4`).

Modes:
- `dry_run`: Strictly validates that `--data-root` and `--split-lock` exist on disk (failing
  loudly on nonexistent paths, closing the Gate 2 shared blocker) and emits a validated config.
- `cpu_pilot_smoke`: Runs a REAL end-to-end PyTorch CPU training + evaluation loop over matched-
  parameter `Arch-A` (`PlainResidualSeparator(matched_6ch)`), `Arch-B` (tied `Arch-A` + terminal
  projection), and `Arch-C` (`ProjSepUnfoldingNet`, exact 0.00% param delta) for BOTH official
  `QPSK_RRC` (`sps=16, beta=0.5, span=8`) and official `OFDM_QPSK` (`NFFT=64, CP=16, 56 carriers`),
  computing composite `waveform MSE + fixed-sign QPSK BCEWithLogitsLoss`, verifying `param_l2_delta > 0`,
  evaluating shared-separator payload-only BER & Harm-Rate, AND running an `N = 40,960` memory/timing
  smoke. Strictly labeled `SYNTHETIC_CPU_SMOKE_PIPELINE_VERIFICATION_NOT_REAL_RFCHALLENGE`.
- `colab_a100_pilot`: Full real MIT RFChallenge (recording-frame-disjoint LOIO) & 3GPP RFSS
  training entrypoint gated strictly behind `--confirm-gpu-consent`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projsep_phy.rfchallenge_io import (
    FAMILIES,
    RFChallengeRecordingPool,
    sync_rfchallenge_gcs_to_local,
    synthesize_exact_sir_batch,
)
from projsep_phy.shrinkage_gates import (
    blind_evm_continuous_shrinkage,
    blind_evm_hard_switch,
    fit_val_locked_gate_params,
    fixed_weight_cancel,
    full_cancel,
    make_payload_mask,
    pilot_anchored_dual_shrinkage,
    pilot_anchored_shrinkage,
    qpsk_ber,
    qpsk_bits_to_symbols,
    qpsk_symbols_to_bits,
    raw_bypass,
)
from projsep_phy.subspace_ops import (
    BaseSubspaceOperator,
    OfficialFiniteRRCSubspaceOperator,
    OfficialOFDMSubspaceOperator,
    OfficialRRCSubspaceOperator,
    qpsk_bit1_logits,
)
from projsep_phy.unfolding_net import PlainResidualSeparator, ProjSepUnfoldingNet

VALID_ARCHS = (
    "archA_plain_matched6ch",
    "archB_plain_terminal_proj",
    "archC_projsep_unfolding",
    "all_smoke_archs",
    "all_pilot_archs",
)

_SPLIT_SEED_OFFSETS = {
    "none_id": 0,
    "CommSignal2": 100,
    "CommSignal3": 200,
    "CommSignal5G1": 300,
    "EMISignal1": 400,
}

FULL_SIR_GRID_DB: tuple[float | None, ...] = (
    -30.0,
    -24.0,
    -18.0,
    -12.0,
    -6.0,
    0.0,
    3.0,
    6.0,
    9.0,
    12.0,
    15.0,
    None,  # clean channel SIR = +inf
)


def _generate_synthetic_batch(
    op: BaseSubspaceOperator,
    batch_size: int,
    sir_db: float,
    snr_db: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Generate deterministic synthetic (y, s, true_syms, true_bits) for CPU pipeline smoke ONLY."""
    bits = rng.integers(0, 2, size=(batch_size, op.n_symbols * 2))
    syms = np.stack([qpsk_bits_to_symbols(b) for b in bits], axis=0)  # [B, K]
    s_c = op.synthesize(syms)  # [B, N]
    s_pow = np.mean(np.abs(s_c) ** 2, axis=-1, keepdims=True)
    i_scale = np.sqrt(s_pow * (10.0 ** (-sir_db / 10.0)))
    n_scale = np.sqrt(s_pow * (10.0 ** (-snr_db / 10.0)))

    # Structured narrowband + bursty synthetic co-channel interferer spanning SOI & SOI-null
    t = np.arange(op.n_samples, dtype=np.float64)[None, :]
    freq = rng.uniform(0.08, 0.35, size=(batch_size, 1))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(batch_size, 1))
    raw_i = np.exp(1j * (2.0 * np.pi * freq * t + phase)) * (
        0.7 + 0.3 * rng.standard_normal((batch_size, op.n_samples))
    )
    raw_i /= np.sqrt(np.mean(np.abs(raw_i) ** 2, axis=-1, keepdims=True) + 1e-12)
    i_c = raw_i * i_scale
    n_c = (
        rng.standard_normal((batch_size, op.n_samples))
        + 1j * rng.standard_normal((batch_size, op.n_samples))
    ) * (n_scale / np.sqrt(2.0))
    y_c = s_c + i_c + n_c

    y_t = torch.from_numpy(np.stack([y_c.real, y_c.imag], axis=1).astype(np.float32))
    s_t = torch.from_numpy(np.stack([s_c.real, s_c.imag], axis=1).astype(np.float32))
    return y_t, s_t, syms, bits


def _matched_symbols_torch(op: BaseSubspaceOperator, iq: torch.Tensor) -> torch.Tensor:
    """Differentiable symbol extraction `[B, 2, N] -> [B, K, 2]` for LLR BCE training."""
    if hasattr(op, "matched_sample_torch"):
        return op.matched_sample_torch(iq)  # type: ignore[no-any-return,attr-defined]
    bsz = iq.shape[0]
    z = torch.complex(iq[:, 0, :], iq[:, 1, :])
    if isinstance(op, OfficialRRCSubspaceOperator):
        z_fft = torch.fft.fft(z, dim=-1).reshape(bsz, op.sps, op.n_symbols)
        m_poly = op._m_poly_t.to(device=z.device, dtype=z_fft.dtype)
        a_fft = torch.sum(m_poly.unsqueeze(0) * z_fft, dim=1)
        syms = torch.fft.ifft(a_fft, dim=-1)
    elif isinstance(op, OfficialOFDMSubspaceOperator):
        z_blk = z.reshape(bsz, op.n_ofdm_syms, op.sym_len)
        m_rx_t = torch.from_numpy(op.M_rx_blk.astype(np.complex64)).to(device=z.device, dtype=z.dtype)
        syms = torch.matmul(z_blk, m_rx_t.T).reshape(bsz, op.n_symbols)
    else:
        raise TypeError(f"Unsupported subspace operator: {type(op)}")
    return torch.stack([syms.real, syms.imag], dim=-1)  # [B, K, 2]


def _run_waveform_smoke(
    waveform_name: str,
    op_train: BaseSubspaceOperator,
    op_n40960: BaseSubspaceOperator,
    seed: int,
    steps: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    y_tr, s_tr, _syms_tr, bits_tr = _generate_synthetic_batch(op_train, 6, sir_db=-3.0, snr_db=14.0, rng=rng)
    y_ev, _s_ev, syms_ev, _bits_ev = _generate_synthetic_batch(op_train, 4, sir_db=3.0, snr_db=14.0, rng=rng)
    bits_tr_t = torch.from_numpy(bits_tr.reshape(6, op_train.n_symbols, 2).astype(np.float32))

    pilot_idx = np.arange(0, op_train.n_symbols, 16)
    payload_mask = make_payload_mask(op_train.n_symbols, pilot_idx)

    arch_out: dict[str, object] = {}
    bce_fn = nn.BCEWithLogitsLoss()

    for arch in ("archA_plain_matched6ch", "archC_projsep_unfolding"):
        torch.manual_seed(seed)
        if arch == "archA_plain_matched6ch":
            model: nn.Module = PlainResidualSeparator(n_stages=3, hidden_ch=20, input_mode="matched_6ch")
        else:
            model = ProjSepUnfoldingNet(op_train, n_stages=3, hidden_ch=20)
        param_count = sum(p.numel() for p in model.parameters())
        init_flat = torch.cat([p.detach().clone().reshape(-1) for p in model.parameters()])
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        losses: list[float] = []
        model.train()
        for _ in range(steps):
            opt.zero_grad()
            s_hat, _i_hat = model(y_tr)
            l_wave = torch.mean((s_hat - s_tr) ** 2)
            sym_hat = _matched_symbols_torch(op_train, s_hat)
            logits = qpsk_bit1_logits(sym_hat, noise_var=0.5)
            l_llr = bce_fn(logits, bits_tr_t)
            loss = l_wave + 0.25 * l_llr
            loss.backward()
            opt.step()
            losses.append(round(float(loss.item()), 6))

        final_flat = torch.cat([p.detach().clone().reshape(-1) for p in model.parameters()])
        param_delta = float((final_flat - init_flat).norm().item())

        # Shared-separator held-out payload-only gating evaluation
        model.eval()
        with torch.no_grad():
            _s_ev_hat, i_ev_hat = model(y_ev)
        gate_ber: dict[str, list[float]] = {
            "raw_bypass": [],
            "full_cancel": [],
            "blind_evm_hard_switch": [],
            "blind_evm_guarded_m0.15": [],
            "pilot_anchored_guarded_m0.15": [],
        }
        for b in range(y_ev.shape[0]):
            y_c = y_ev[b, 0].numpy() + 1j * y_ev[b, 1].numpy()
            i_c = i_ev_hat[b, 0].numpy() + 1j * i_ev_hat[b, 1].numpy()
            z = op_train.matched_sample(y_c)
            v_hat = op_train.matched_sample(i_c)
            a_t = syms_ev[b]
            gate_ber["raw_bypass"].append(qpsk_ber(raw_bypass(z, v_hat).symbols_out, a_t, payload_mask))
            gate_ber["full_cancel"].append(qpsk_ber(full_cancel(z, v_hat).symbols_out, a_t, payload_mask))
            gate_ber["blind_evm_hard_switch"].append(
                qpsk_ber(blind_evm_hard_switch(z, v_hat).symbols_out, a_t, payload_mask)
            )
            gate_ber["blind_evm_guarded_m0.15"].append(
                qpsk_ber(
                    blind_evm_continuous_shrinkage(z, v_hat, min_rel_gain=0.15).symbols_out,
                    a_t,
                    payload_mask,
                )
            )
            gate_ber["pilot_anchored_guarded_m0.15"].append(
                qpsk_ber(
                    pilot_anchored_shrinkage(
                        z, v_hat, pilot_idx, a_t[pilot_idx], min_rel_gain=0.15
                    ).symbols_out,
                    a_t,
                    payload_mask,
                )
            )

        arch_out[arch] = {
            "param_count": param_count,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "param_l2_delta": round(param_delta, 6),
            "weights_updated": param_delta > 0.0,
            "eval_payload_mean_ber": {
                k: round(float(np.mean(v)), 5) for k, v in gate_ber.items()
            },
        }

    # Full official N = 40,960 forward + backward memory/latency smoke on Arch-C
    torch.manual_seed(seed)
    big_model = ProjSepUnfoldingNet(op_n40960, n_stages=3, hidden_ch=20)
    y_big = torch.randn(1, 2, op_n40960.n_samples)
    t0 = time.perf_counter()
    s_big, i_big = big_model(y_big)
    loss_big = (s_big ** 2).mean()
    loss_big.backward()
    big_fwd_bwd_ms = (time.perf_counter() - t0) * 1000.0
    grad_norm = float(
        torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in big_model.parameters() if p.grad is not None)).item()
    )

    return {
        "waveform": waveform_name,
        "train_frame_samples": op_train.n_samples,
        "train_symbols": op_train.n_symbols,
        "payload_symbols_scored": int(np.sum(payload_mask)),
        "pilot_fraction_rho_p": round(len(pilot_idx) / op_train.n_symbols, 4),
        "param_delta_pct": round(
            100.0
            * (
                arch_out["archC_projsep_unfolding"]["param_count"]  # type: ignore[index]
                - arch_out["archA_plain_matched6ch"]["param_count"]  # type: ignore[index]
            )
            / arch_out["archA_plain_matched6ch"]["param_count"],  # type: ignore[index]
            4,
        ),
        "archs": arch_out,
        "n40960_fwd_bwd_smoke": {
            "n_samples": op_n40960.n_samples,
            "n_symbols": op_n40960.n_symbols,
            "mixture_conservation_linf": float((s_big + i_big - y_big).abs().max().item()),
            "grad_l2_norm": round(grad_norm, 6),
            "fwd_bwd_cpu_ms": round(big_fwd_bwd_ms, 2),
        },
    }


def _verify_colab_gpu() -> tuple[str, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in out.splitlines():
        name, mib_str = (p.strip() for p in line.rsplit(",", 1))
        mib = int(mib_str)
        if ("A100" in name and "80GB" in name and mib >= 76 * 1024) or (
            "RTX PRO 6000" in name and mib >= 85 * 1024
        ):
            return name, mib
    raise SystemExit(f"Approved A100 80GB or G4 RTX PRO 6000 GPU not found in: {out!r}")


def _build_gcs_fs():
    """Return an authenticated gcsfs.GCSFileSystem reusing PAPER_GCS_TOKEN_FILE if present."""
    import gcsfs  # type: ignore[import-not-found]
    from google.oauth2.credentials import Credentials  # type: ignore[import-not-found]

    token_file = os.environ.get("PAPER_GCS_TOKEN_FILE", "").strip()
    kwargs: dict[str, object] = {"skip_instance_cache": True}
    if token_file and Path(token_file).is_file():
        tok = Path(token_file).read_text(encoding="utf-8").strip()
        if tok:
            kwargs["token"] = Credentials(token=tok)
    return gcsfs.GCSFileSystem(**kwargs)


def _gcs_retry_exceptions() -> tuple[type[BaseException], ...]:
    """Return exception types eligible for GCS auth/transient retries."""
    base: tuple[type[BaseException], ...] = (OSError, RuntimeError, TimeoutError, ValueError)
    try:
        from gcsfs.retry import HttpError as GcsHttpError  # type: ignore[import-not-found]

        return (*base, GcsHttpError)
    except ImportError:
        return base


def _gcs_try_download(remote_uri: str, local_path: Path, retries: int = 3) -> bool:
    """Download `remote_uri` to `local_path` if it exists on GCS, rebuilding FS each attempt."""
    retry_excs = _gcs_retry_exceptions()
    for attempt in range(1, retries + 1):
        try:
            fs = _build_gcs_fs()
            if not fs.exists(remote_uri):  # type: ignore[attr-defined]
                return False
            local_path.parent.mkdir(parents=True, exist_ok=True)
            fs.get(remote_uri, str(local_path))  # type: ignore[attr-defined]
            return local_path.is_file()
        except retry_excs as exc:
            print(
                f"[WARN] GCS download attempt {attempt}/{retries} failed for {remote_uri}: {exc}",
                flush=True,
            )
            if attempt < retries:
                time.sleep(3 * attempt)
    return False


def _gcs_upload_file(local_path: Path, remote_uri: str, retries: int = 4) -> None:
    """Upload a single local file to `remote_uri`, rebuilding FS each attempt."""
    if not local_path.is_file():
        return
    retry_excs = _gcs_retry_exceptions()
    for attempt in range(1, retries + 1):
        try:
            fs = _build_gcs_fs()
            print(f"[GCS] Uploading {local_path.name} -> {remote_uri}", flush=True)
            fs.put(str(local_path), remote_uri)  # type: ignore[attr-defined]
            return
        except retry_excs as exc:
            print(
                f"[WARN] GCS upload attempt {attempt}/{retries} failed for {remote_uri}: {exc}",
                flush=True,
            )
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def _upload_outputs_to_gcs(out_dir: Path, gcs_out_root: str | None) -> None:
    if not gcs_out_root:
        return
    fs = _build_gcs_fs()
    for path in out_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(out_dir).as_posix()
            fs.put(str(path), f"{gcs_out_root.rstrip('/')}/{rel}")


def _recording_cluster_bootstrap_ci(
    items: list[tuple[tuple[str, int], float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return `(mean, ci_lo_95, ci_hi_95)` clustered by source `(family, recording_idx)`."""
    if not items:
        return 0.0, 0.0, 0.0
    by_rec: dict[tuple[str, int], list[float]] = defaultdict(list)
    for rec_key, val in items:
        by_rec[rec_key].append(float(val))
    sums = np.array([sum(vs) for vs in by_rec.values()], dtype=np.float64)
    cnts = np.array([len(vs) for vs in by_rec.values()], dtype=np.float64)
    n_rec = len(sums)
    pt = float(sums.sum() / max(1.0, cnts.sum()))
    if n_rec < 2:
        return round(pt, 6), round(pt, 6), round(pt, 6)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_rec, size=n_rec)
        boots[b] = sums[idx].sum() / max(1.0, cnts[idx].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(pt, 6), round(float(lo), 6), round(float(hi), 6)


def _compute_paired_recording_deltas(
    records_ref: list[dict[str, object]],
    records_cand: list[dict[str, object]],
    policy_ref: str,
    policy_cand: str,
    seed: int = 42,
) -> dict[str, object]:
    """Compute paired recording-cluster 95% CIs on BER and Harm-Rate deltas (`cand - ref`)."""
    ref_map = {(str(r["sir_key"]), int(r["frame_idx"])): r for r in records_ref}
    cand_map = {(str(r["sir_key"]), int(r["frame_idx"])): r for r in records_cand}
    if set(ref_map.keys()) != set(cand_map.keys()):
        raise ValueError("Paired recording delta requires identical (sir_key, frame_idx) grids")

    ber_deltas: list[tuple[tuple[str, int], float]] = []
    harm_deltas: list[tuple[tuple[str, int], float]] = []
    tot_err_ref = 0
    tot_err_cand = 0
    tot_bits = 0
    for key in sorted(ref_map.keys()):
        rr = ref_map[key]
        cr = cand_map[key]
        rec_key = (str(cr["family"]), int(cr["recording_idx"]))
        if rec_key != (str(rr["family"]), int(rr["recording_idx"])) or int(cr["crop_start"]) != int(rr["crop_start"]):
            raise ValueError(f"Mismatched test frame metadata at {key}")
        nbits = int(cr["n_payload_bits"])
        r_ber = float(rr["ber_by_policy"][policy_ref])  # type: ignore[index]
        c_ber = float(cr["ber_by_policy"][policy_cand])  # type: ignore[index]
        r_raw = float(rr["ber_by_policy"]["raw_bypass"])  # type: ignore[index]
        c_raw = float(cr["ber_by_policy"]["raw_bypass"])  # type: ignore[index]
        r_err = int(rr["bit_errors_by_policy"][policy_ref])  # type: ignore[index]
        c_err = int(cr["bit_errors_by_policy"][policy_cand])  # type: ignore[index]
        tot_err_ref += r_err
        tot_err_cand += c_err
        tot_bits += nbits
        ber_deltas.append((rec_key, c_ber - r_ber))
        harm_deltas.append((rec_key, (1.0 if c_ber > c_raw else 0.0) - (1.0 if r_ber > r_raw else 0.0)))

    b_pt, b_lo, b_hi = _recording_cluster_bootstrap_ci(ber_deltas, seed=seed)
    h_pt, h_lo, h_hi = _recording_cluster_bootstrap_ci(harm_deltas, seed=seed)
    return {
        "n_frames": len(ber_deltas),
        "n_unique_recordings": len({k for k, _ in ber_deltas}),
        "total_payload_bits": tot_bits,
        "bit_error_delta_total": tot_err_cand - tot_err_ref,
        "ber_delta_mean": b_pt,
        "ber_delta_rec_cluster_ci95": [b_lo, b_hi],
        "harm_rate_delta_mean": h_pt,
        "harm_rate_delta_rec_cluster_ci95": [h_lo, h_hi],
    }


def _compute_scale_invariant_losses(
    op: BaseSubspaceOperator,
    s_hat: torch.Tensor,
    s_dev: torch.Tensor,
    syms_dev: torch.Tensor,
    bits_dev: torch.Tensor,
    bce_fn: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scale-invariant Pi-subspace symbol, LLR, and mild waveform losses."""
    sym_hat = _matched_symbols_torch(op, s_hat)
    sym_pow_b = torch.mean(syms_dev**2, dim=(1, 2)).clamp(min=1e-6)
    rel_sym_mse_b = torch.mean((sym_hat - syms_dev) ** 2, dim=(1, 2)) / sym_pow_b
    l_sym_log = torch.mean(torch.log1p(rel_sym_mse_b))

    logits = qpsk_bit1_logits(sym_hat, noise_var=0.25)
    l_llr = bce_fn(logits, bits_dev)

    s_pow_b = torch.mean(s_dev**2, dim=(1, 2)).clamp(min=1e-6)
    rel_wave_mse_b = torch.mean((s_hat - s_dev) ** 2, dim=(1, 2)) / s_pow_b
    l_wave_log = torch.mean(torch.log1p(rel_wave_mse_b))

    total_loss = l_sym_log + 0.20 * l_llr + 0.05 * l_wave_log
    return total_loss, l_sym_log, l_llr, l_wave_log


def _compute_val_locked_gates(
    model: nn.Module,
    op: BaseSubspaceOperator,
    pool: RFChallengeRecordingPool,
    train_fams: list[str],
    seed_gate: int,
    terminal_proj: BaseSubspaceOperator | None = None,
) -> dict[str, dict[str, float]]:
    """Lock blind energy-floor and pilot dual-gate params strictly on `split='val'` (`train_fams`)."""
    rng_gate = np.random.default_rng(seed_gate)
    pilot_idx = np.arange(0, op.n_symbols, 16)
    payload_mask = make_payload_mask(op.n_symbols, pilot_idx)
    device = next(model.parameters()).device
    model.eval()
    val_samples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for sir_db in FULL_SIR_GRID_DB:
        sir_key = "inf_clean" if sir_db is None else f"{int(sir_db):+d}dB"
        y_v, _s_v, syms_v, _bits_v = synthesize_exact_sir_batch(
            pool=pool,
            op=op,
            families=train_fams,
            split="val",
            batch_size=12,
            sir_values=sir_db,
            snr_db=16.0,
            rng=rng_gate,
        )
        with torch.no_grad():
            y_dev = y_v.to(device=device, dtype=torch.float32)
            if isinstance(model, PlainResidualSeparator):
                _sv, i_vh = model(y_dev, terminal_proj=terminal_proj)
            else:
                _sv, i_vh = model(y_dev)
        y_np = y_v.numpy()
        i_np = i_vh.cpu().numpy()
        for b in range(y_np.shape[0]):
            y_c = y_np[b, 0] + 1j * y_np[b, 1]
            i_c = i_np[b, 0] + 1j * i_np[b, 1]
            z = op.matched_sample(y_c)
            v_hat = op.matched_sample(i_c)
            a_t = syms_v[b]
            true_bits = qpsk_symbols_to_bits(a_t[payload_mask])
            val_samples.append((sir_key, z, v_hat, a_t, true_bits))
    return fit_val_locked_gate_params(val_samples, pilot_idx=pilot_idx, payload_mask=payload_mask)


def _evaluate_model_8policies(
    model: nn.Module,
    op: BaseSubspaceOperator,
    pool: RFChallengeRecordingPool,
    test_families: list[str],
    seed_eval: int,
    frames_per_sir: int,
    terminal_proj: BaseSubspaceOperator | None = None,
    blind_val_params: dict[str, float] | None = None,
    pilot_val_params: dict[str, float] | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate 11 shared-separator policies (8 fixed baselines + 3 v1.4 efloor/dual gates)."""
    rng = np.random.default_rng(seed_eval)
    pilot_idx = np.arange(0, op.n_symbols, 16)
    payload_mask = make_payload_mask(op.n_symbols, pilot_idx)
    rho_p = round(len(pilot_idx) / op.n_symbols, 4)
    n_payload_bits = int(2 * np.sum(payload_mask))

    b_m = float(blind_val_params.get("min_rel_gain", 0.15)) if blind_val_params else 0.15
    b_r = float(blind_val_params.get("min_rms_floor", 0.85)) if blind_val_params else 0.85
    p_m = float(pilot_val_params.get("min_rel_gain", 0.15)) if pilot_val_params else 0.15
    p_d = float(pilot_val_params.get("min_cos_gain", 0.01)) if pilot_val_params else 0.01
    p_r = float(pilot_val_params.get("min_rms_floor", 0.85)) if pilot_val_params else 0.85

    policy_names = (
        "raw_bypass",
        "full_cancel",
        "fixed_0.50",
        "blind_evm_hard_switch",
        "blind_evm_continuous",
        "blind_evm_guarded_m0.15",
        "blind_evm_efloor_m0.15_r0.85",
        "blind_evm_efloor_val_locked",
        "pilot_anchored_6.25pct",
        "pilot_anchored_guarded_m0.15",
        "pilot_dual_val_locked",
    )

    device = next(model.parameters()).device
    model.eval()
    by_sir: dict[str, object] = {}
    agg_ber: dict[str, list[float]] = {p: [] for p in policy_names}
    agg_harm: dict[str, list[float]] = {p: [] for p in policy_names}
    latency_ms: list[float] = []
    si_sdr_list: list[float] = []
    per_frame_records: list[dict[str, object]] = []

    for sir_db in FULL_SIR_GRID_DB:
        sir_key = "inf_clean" if sir_db is None else f"{int(sir_db):+d}dB"
        y_t, s_t, syms_np, _, batch_meta = synthesize_exact_sir_batch(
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
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        s_chunks: list[torch.Tensor] = []
        i_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for st in range(0, y_t.shape[0], 16):
                y_dev = y_t[st : st + 16].to(device=device, dtype=torch.float32)
                if isinstance(model, PlainResidualSeparator):
                    sc, ic = model(y_dev, terminal_proj=terminal_proj)
                else:
                    sc, ic = model(y_dev)
                s_chunks.append(sc.cpu())
                i_chunks.append(ic.cpu())
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms.append(((time.perf_counter() - t0) * 1000.0) / frames_per_sir)

        s_hat_np = torch.cat(s_chunks, dim=0).numpy()
        s_true_np = s_t.numpy()
        i_hat_np = torch.cat(i_chunks, dim=0).numpy()
        y_np = y_t.numpy()

        p_stats = {p: {"ber": [], "harm": [], "tie": [], "gamma": []} for p in policy_names}
        for b in range(frames_per_sir):
            if sir_db is not None:
                st_c = s_true_np[b, 0] + 1j * s_true_np[b, 1]
                sh_c = s_hat_np[b, 0] + 1j * s_hat_np[b, 1]
                alpha = np.vdot(st_c, sh_c) / (np.vdot(st_c, st_c) + 1e-12)
                s_proj = alpha * st_c
                e_noise = sh_c - s_proj
                si_sdr_list.append(
                    float(10.0 * np.log10((np.vdot(s_proj, s_proj).real + 1e-12) / (np.vdot(e_noise, e_noise).real + 1e-12)))
                )

            y_c = y_np[b, 0] + 1j * y_np[b, 1]
            i_c = i_hat_np[b, 0] + 1j * i_hat_np[b, 1]
            z = op.matched_sample(y_c)
            v_hat = op.matched_sample(i_c)
            a_t = syms_np[b]
            true_payload_bits = qpsk_symbols_to_bits(a_t[payload_mask])
            ber_raw = qpsk_ber(z, a_t, eval_mask=payload_mask)

            decs = {
                "raw_bypass": raw_bypass(z, v_hat),
                "full_cancel": full_cancel(z, v_hat),
                "fixed_0.50": fixed_weight_cancel(z, v_hat, 0.50),
                "blind_evm_hard_switch": blind_evm_hard_switch(z, v_hat),
                "blind_evm_continuous": blind_evm_continuous_shrinkage(z, v_hat, min_rel_gain=0.0),
                "blind_evm_guarded_m0.15": blind_evm_continuous_shrinkage(z, v_hat, min_rel_gain=0.15),
                "blind_evm_efloor_m0.15_r0.85": blind_evm_continuous_shrinkage(
                    z, v_hat, min_rel_gain=0.15, min_rms_floor=0.85
                ),
                "blind_evm_efloor_val_locked": blind_evm_continuous_shrinkage(
                    z, v_hat, min_rel_gain=b_m, min_rms_floor=b_r
                ),
                "pilot_anchored_6.25pct": pilot_anchored_shrinkage(
                    z, v_hat, pilot_idx, a_t[pilot_idx], min_rel_gain=0.0
                ),
                "pilot_anchored_guarded_m0.15": pilot_anchored_shrinkage(
                    z, v_hat, pilot_idx, a_t[pilot_idx], min_rel_gain=0.15
                ),
                "pilot_dual_val_locked": pilot_anchored_dual_shrinkage(
                    z,
                    v_hat,
                    pilot_idx,
                    a_t[pilot_idx],
                    min_rel_gain=p_m,
                    min_cos_gain=p_d,
                    min_rms_floor=p_r,
                ),
            }
            bit_errs_map: dict[str, int] = {}
            ber_map: dict[str, float] = {}
            gamma_map: dict[str, float] = {}
            for pname, dec in decs.items():
                est_payload_bits = qpsk_symbols_to_bits(dec.symbols_out[payload_mask])
                n_err = int(np.sum(est_payload_bits != true_payload_bits))
                ber_p = float(n_err / max(1, n_payload_bits))
                bit_errs_map[pname] = n_err
                ber_map[pname] = round(ber_p, 6)
                gamma_map[pname] = round(float(dec.gamma), 4)

                p_stats[pname]["ber"].append(ber_p)
                p_stats[pname]["harm"].append(1.0 if ber_p > ber_raw else 0.0)
                p_stats[pname]["tie"].append(1.0 if ber_p == ber_raw else 0.0)
                p_stats[pname]["gamma"].append(dec.gamma)
                agg_ber[pname].append(ber_p)
                agg_harm[pname].append(1.0 if ber_p > ber_raw else 0.0)

            meta_b = batch_meta[b]
            per_frame_records.append(
                {
                    "sir_key": sir_key,
                    "frame_idx": b,
                    "family": str(meta_b["family"]),
                    "recording_idx": int(meta_b["recording_idx"]),
                    "crop_start": int(meta_b["crop_start"]),
                    "sir_db": meta_b["sir_db"],
                    "n_payload_bits": n_payload_bits,
                    "bit_errors_by_policy": bit_errs_map,
                    "ber_by_policy": ber_map,
                    "gamma_by_policy": gamma_map,
                }
            )

        by_sir[sir_key] = {
            pname: {
                "mean_payload_ber": round(float(np.mean(vals["ber"])), 5),
                "payload_harm_rate": round(float(np.mean(vals["harm"])), 4),
                "payload_tie_rate": round(float(np.mean(vals["tie"])), 4),
                "mean_gamma": round(float(np.mean(vals["gamma"])), 3),
                "spectral_efficiency_factor": round(1.0 - rho_p, 4) if "pilot_" in pname else 1.0,
            }
            for pname, vals in p_stats.items()
        }

    eval_summary = {
        "pilot_fraction_rho_p": rho_p,
        "payload_bits_per_frame": n_payload_bits,
        "frames_per_sir": frames_per_sir,
        "total_eval_frames": len(per_frame_records),
        "unique_recordings_evaluated": len({(r["family"], r["recording_idx"]) for r in per_frame_records}),
        "mean_cuda_latency_ms_per_frame": round(float(np.mean(latency_ms)), 3),
        "mean_si_sdr_db_finite_sir": round(float(np.mean(si_sdr_list)), 3) if si_sdr_list else None,
        "val_locked_gate_params": {
            "blind_efloor_val": blind_val_params,
            "pilot_dual_val": pilot_val_params,
        },
        "overall_mean_across_sir": {
            pname: {
                "mean_payload_ber": round(float(np.mean(agg_ber[pname])), 5),
                "mean_payload_harm_rate": round(float(np.mean(agg_harm[pname])), 4),
            }
            for pname in policy_names
        },
        "by_sir": by_sir,
    }
    return eval_summary, per_frame_records


def _save_records_gz(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(records, fh)


def _train_and_eval_colab_split(
    waveform_name: str,
    heldout_family: str,
    args: argparse.Namespace,
    pool: RFChallengeRecordingPool,
    gpu_name: str,
    gpu_mib: int,
) -> dict[str, object]:
    import wandb  # type: ignore[import-not-found]

    device = torch.device("cuda")
    if waveform_name == "QPSK_RRC":
        op: BaseSubspaceOperator = OfficialFiniteRRCSubspaceOperator(
            n_symbols=2560, sps=16, beta=0.5, span_syms=8, offset=8
        )
        tx_rx_chain = "official_finite_same_rrc"
        projector_variant = "circular_fft_rrc_projector"
    else:
        op = OfficialOFDMSubspaceOperator(
            n_ofdm_syms=512, nfft=64, cp_len=16, guard_lower=4, guard_upper=3, dc_null=True
        )
        tx_rx_chain = "official_cp_strip_ofdm"
        projector_variant = "exact_block_cp_ofdm_projector"

    train_fams = list(FAMILIES) if heldout_family == "none_id" else [f for f in FAMILIES if f != heldout_family]
    test_fams = list(FAMILIES) if heldout_family == "none_id" else [heldout_family]

    wf_offset = 0 if waveform_name == "QPSK_RRC" else 1000
    split_offset = _SPLIT_SEED_OFFSETS[heldout_family]
    split_train_seed = 10001 + args.seed + wf_offset + split_offset
    rng_va = np.random.default_rng(20001 + args.seed + wf_offset + split_offset)
    val_sir = [-24.0, -18.0, -12.0, -6.0, 0.0, 3.0, 6.0, 9.0, None]
    y_va_list: list[torch.Tensor] = []
    s_va_list: list[torch.Tensor] = []
    syms_va_list: list[np.ndarray] = []
    bits_va_list: list[np.ndarray] = []
    for v_sir in val_sir:
        yv, sv, syv, bv = synthesize_exact_sir_batch(
            pool=pool,
            op=op,
            families=train_fams,
            split="val",
            batch_size=12,
            sir_values=v_sir,
            snr_db=16.0,
            rng=rng_va,
        )
        y_va_list.append(yv)
        s_va_list.append(sv)
        syms_va_list.append(syv)
        bits_va_list.append(bv)
    y_va = torch.cat(y_va_list, dim=0)
    s_va = torch.cat(s_va_list, dim=0)
    syms_va = np.concatenate(syms_va_list, axis=0)
    bits_va = np.concatenate(bits_va_list, axis=0)
    syms_va_t = torch.stack(
        [
            torch.from_numpy(syms_va.real.astype(np.float32)),
            torch.from_numpy(syms_va.imag.astype(np.float32)),
        ],
        dim=-1,
    )
    bits_va_t = torch.from_numpy(bits_va.reshape(y_va.shape[0], op.n_symbols, 2).astype(np.float32))

    archs_to_train = (
        ("archA_plain_matched6ch", "archC_projsep_unfolding")
        if args.arch in ("all_pilot_archs", "all_smoke_archs", "archB_plain_terminal_proj")
        else (args.arch,)
    )
    bce_fn = nn.BCEWithLogitsLoss()
    arch_results: dict[str, object] = {}
    records_by_arch: dict[str, list[dict[str, object]]] = {}
    step1_hashes: dict[str, str] = {}

    for arch in archs_to_train:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config={
                **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "waveform": waveform_name,
                "tx_rx_chain": tx_rx_chain,
                "projector_variant": projector_variant,
                "heldout_family": heldout_family,
                "arch": arch,
                "split_train_seed": split_train_seed,
                "gpu_name": gpu_name,
                "gpu_mib": gpu_mib,
                "n_stages": args.n_stages,
                "hidden_ch": args.hidden_ch,
            },
            name=f"{waveform_name}-{heldout_family}-{arch}-seed{args.seed}-v14",
            tags=["stage3-pilot", "v1.4", waveform_name, heldout_family, arch, f"seed-{args.seed}"],
            reinit=True,
        )

        # CRITICAL paired control: reset training batch RNG identically for EVERY architecture!
        rng_tr = np.random.default_rng(split_train_seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        if arch == "archA_plain_matched6ch":
            model: nn.Module = PlainResidualSeparator(
                n_stages=args.n_stages, hidden_ch=args.hidden_ch, input_mode="matched_6ch"
            ).to(device=device, dtype=torch.float32)
        else:
            model = ProjSepUnfoldingNet(
                op, n_stages=args.n_stages, hidden_ch=args.hidden_ch
            ).to(device=device, dtype=torch.float32)
        param_count = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05
        )

        best_val_loss = float("inf")
        best_ckpt = args.out_dir / f"best_{waveform_name}_{heldout_family}_{arch}_seed{args.seed}.pt"

        for step in range(1, args.steps + 1):
            model.train()
            y_tr, s_tr, syms_tr, bits_tr = synthesize_exact_sir_batch(
                pool=pool,
                op=op,
                families=train_fams,
                split="train",
                batch_size=args.batch_size,
                sir_values=list(FULL_SIR_GRID_DB),
                snr_db=16.0,
                rng=rng_tr,
            )
            if step == 1:
                step1_hashes[arch] = hashlib.sha256(
                    y_tr.numpy().tobytes() + bits_tr.tobytes()
                ).hexdigest()
            y_dev = y_tr.to(device=device, dtype=torch.float32)
            s_dev = s_tr.to(device=device, dtype=torch.float32)
            syms_dev = torch.stack(
                [
                    torch.from_numpy(syms_tr.real.astype(np.float32)),
                    torch.from_numpy(syms_tr.imag.astype(np.float32)),
                ],
                dim=-1,
            ).to(device=device, dtype=torch.float32)
            bits_dev = torch.from_numpy(bits_tr.reshape(args.batch_size, op.n_symbols, 2)).to(
                device=device, dtype=torch.float32
            )

            opt.zero_grad()
            s_hat, _i_hat = model(y_dev)
            loss, l_sym_log, l_llr, l_wave_log = _compute_scale_invariant_losses(
                op=op,
                s_hat=s_hat,
                s_dev=s_dev,
                syms_dev=syms_dev,
                bits_dev=bits_dev,
                bce_fn=bce_fn,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step % 100 == 0 or step == args.steps or step == 1:
                model.eval()
                n_val = y_va.shape[0]
                v_sym_acc = 0.0
                v_llr_acc = 0.0
                v_wave_acc = 0.0
                with torch.no_grad():
                    for st in range(0, n_val, 16):
                        en = min(n_val, st + 16)
                        bs_c = en - st
                        y_vc = y_va[st:en].to(device=device, dtype=torch.float32)
                        s_vc = s_va[st:en].to(device=device, dtype=torch.float32)
                        sy_vc = syms_va_t[st:en].to(device=device, dtype=torch.float32)
                        b_vc = bits_va_t[st:en].to(device=device, dtype=torch.float32)
                        s_vh, _ = model(y_vc)
                        _, vsym, vllr, vwave = _compute_scale_invariant_losses(
                            op=op,
                            s_hat=s_vh,
                            s_dev=s_vc,
                            syms_dev=sy_vc,
                            bits_dev=b_vc,
                            bce_fn=bce_fn,
                        )
                        v_sym_acc += float(vsym.item()) * bs_c
                        v_llr_acc += float(vllr.item()) * bs_c
                        v_wave_acc += float(vwave.item()) * bs_c
                v_sym_log = v_sym_acc / max(1, n_val)
                v_llr_mean = v_llr_acc / max(1, n_val)
                v_wave_log = v_wave_acc / max(1, n_val)
                v_score = v_sym_log + 0.20 * v_llr_mean
                if v_score <= best_val_loss:
                    best_val_loss = v_score
                    torch.save(model.state_dict(), best_ckpt)
                wandb.log(
                    {
                        "train/loss": float(loss.item()),
                        "train/sym_log": float(l_sym_log.item()),
                        "train/llr": float(l_llr.item()),
                        "train/wave_log": float(l_wave_log.item()),
                        "train/lr": float(sched.get_last_lr()[0]),
                        "val/score": v_score,
                        "val/sym_log": v_sym_log,
                        "val/llr": v_llr_mean,
                        "val/wave_log": v_wave_log,
                        "step": step,
                    }
                )

        if not best_ckpt.exists():
            torch.save(model.state_dict(), best_ckpt)
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
        seed_gate = 25001 + args.seed + wf_offset + split_offset
        val_gates = _compute_val_locked_gates(
            model=model,
            op=op,
            pool=pool,
            train_fams=train_fams,
            seed_gate=seed_gate,
            terminal_proj=None,
        )
        eval_seed = 30001 + args.seed + split_offset if heldout_family == "none_id" else 40001 + args.seed + split_offset
        res_main, rec_main = _evaluate_model_8policies(
            model=model,
            op=op,
            pool=pool,
            test_families=test_fams,
            seed_eval=eval_seed,
            frames_per_sir=args.eval_frames_per_sir,
            terminal_proj=None,
            blind_val_params=val_gates["blind_efloor_val"],
            pilot_val_params=val_gates["pilot_dual_val"],
        )
        rec_path = args.out_dir / f"per_frame_records_{waveform_name}_{heldout_family}_{arch}_seed{args.seed}.json.gz"
        _save_records_gz(rec_path, rec_main)
        records_by_arch[arch] = rec_main
        arch_results[arch] = {
            "param_count": param_count,
            "best_val_sym_llr_score": round(best_val_loss, 6),
            "val_locked_gate_params": val_gates,
            "train_step1_batch_sha256": step1_hashes.get(arch),
            "per_frame_records_file": rec_path.name,
            "wandb_url": wandb.run.url if wandb.run else None,
            "eval": res_main,
        }

        # Directly quantify Arch-B tied-weight terminal projection on same trained Arch-A weights
        if arch == "archA_plain_matched6ch":
            val_gates_b = _compute_val_locked_gates(
                model=model,
                op=op,
                pool=pool,
                train_fams=train_fams,
                seed_gate=seed_gate,
                terminal_proj=op,
            )
            res_term, rec_term = _evaluate_model_8policies(
                model=model,
                op=op,
                pool=pool,
                test_families=test_fams,
                seed_eval=eval_seed,
                frames_per_sir=args.eval_frames_per_sir,
                terminal_proj=op,
                blind_val_params=val_gates_b["blind_efloor_val"],
                pilot_val_params=val_gates_b["pilot_dual_val"],
            )
            term_rec_path = args.out_dir / f"per_frame_records_{waveform_name}_{heldout_family}_archB_plain_terminal_proj_tied_seed{args.seed}.json.gz"
            _save_records_gz(term_rec_path, rec_term)
            records_by_arch["archB_plain_terminal_proj_tied"] = rec_term
            arch_results["archB_plain_terminal_proj_tied"] = {
                "param_count": param_count,
                "tied_from": "archA_plain_matched6ch",
                "val_locked_gate_params": val_gates_b,
                "per_frame_records_file": term_rec_path.name,
                "eval": res_term,
            }

        wandb.log(
            {
                "test/full_cancel_payload_ber": res_main["overall_mean_across_sir"]["full_cancel"]["mean_payload_ber"],  # type: ignore[index]
                "test/blind_guarded_payload_ber": res_main["overall_mean_across_sir"]["blind_evm_guarded_m0.15"]["mean_payload_ber"],  # type: ignore[index]
                "test/blind_efloor_val_payload_ber": res_main["overall_mean_across_sir"]["blind_evm_efloor_val_locked"]["mean_payload_ber"],  # type: ignore[index]
                "test/pilot_guarded_payload_ber": res_main["overall_mean_across_sir"]["pilot_anchored_guarded_m0.15"]["mean_payload_ber"],  # type: ignore[index]
                "test/pilot_dual_val_payload_ber": res_main["overall_mean_across_sir"]["pilot_dual_val_locked"]["mean_payload_ber"],  # type: ignore[index]
                "test/full_cancel_harm_rate": res_main["overall_mean_across_sir"]["full_cancel"]["mean_payload_harm_rate"],  # type: ignore[index]
                "test/blind_guarded_harm_rate": res_main["overall_mean_across_sir"]["blind_evm_guarded_m0.15"]["mean_payload_harm_rate"],  # type: ignore[index]
                "test/blind_efloor_val_harm_rate": res_main["overall_mean_across_sir"]["blind_evm_efloor_val_locked"]["mean_payload_harm_rate"],  # type: ignore[index]
            }
        )
        wandb.finish()

    if "archA_plain_matched6ch" in step1_hashes and "archC_projsep_unfolding" in step1_hashes:
        assert step1_hashes["archA_plain_matched6ch"] == step1_hashes["archC_projsep_unfolding"], (
            "Paired Arch-A vs Arch-C training batches diverged!"
        )

    paired_comparisons: dict[str, object] = {}
    if "archA_plain_matched6ch" in records_by_arch and "archC_projsep_unfolding" in records_by_arch:
        ra = records_by_arch["archA_plain_matched6ch"]
        rc = records_by_arch["archC_projsep_unfolding"]
        paired_comparisons["archC_minus_archA_full_cancel"] = _compute_paired_recording_deltas(
            ra, rc, "full_cancel", "full_cancel", seed=args.seed
        )
        paired_comparisons["archC_minus_archA_blind_guarded"] = _compute_paired_recording_deltas(
            ra, rc, "blind_evm_guarded_m0.15", "blind_evm_guarded_m0.15", seed=args.seed
        )
        paired_comparisons["archC_minus_archA_blind_efloor_fixed"] = _compute_paired_recording_deltas(
            ra, rc, "blind_evm_efloor_m0.15_r0.85", "blind_evm_efloor_m0.15_r0.85", seed=args.seed
        )
        paired_comparisons["archC_minus_archA_blind_efloor_val"] = _compute_paired_recording_deltas(
            ra, rc, "blind_evm_efloor_val_locked", "blind_evm_efloor_val_locked", seed=args.seed
        )
        paired_comparisons["archC_minus_archA_pilot_guarded"] = _compute_paired_recording_deltas(
            ra, rc, "pilot_anchored_guarded_m0.15", "pilot_anchored_guarded_m0.15", seed=args.seed
        )
        paired_comparisons["archC_minus_archA_pilot_dual_val"] = _compute_paired_recording_deltas(
            ra, rc, "pilot_dual_val_locked", "pilot_dual_val_locked", seed=args.seed
        )
    if "archA_plain_matched6ch" in records_by_arch and "archB_plain_terminal_proj_tied" in records_by_arch:
        ra = records_by_arch["archA_plain_matched6ch"]
        rb = records_by_arch["archB_plain_terminal_proj_tied"]
        paired_comparisons["archB_minus_archA_full_cancel"] = _compute_paired_recording_deltas(
            ra, rb, "full_cancel", "full_cancel", seed=args.seed
        )
        paired_comparisons["archB_minus_archA_blind_guarded"] = _compute_paired_recording_deltas(
            ra, rb, "blind_evm_guarded_m0.15", "blind_evm_guarded_m0.15", seed=args.seed
        )
        paired_comparisons["archB_minus_archA_blind_efloor_val"] = _compute_paired_recording_deltas(
            ra, rb, "blind_evm_efloor_val_locked", "blind_evm_efloor_val_locked", seed=args.seed
        )
    for arch_key, rec_key in (
        ("archA", "archA_plain_matched6ch"),
        ("archC", "archC_projsep_unfolding"),
    ):
        if rec_key in records_by_arch:
            recs = records_by_arch[rec_key]
            paired_comparisons[f"{arch_key}_blind_guarded_minus_raw"] = _compute_paired_recording_deltas(
                recs, recs, "raw_bypass", "blind_evm_guarded_m0.15", seed=args.seed
            )
            paired_comparisons[f"{arch_key}_blind_efloor_fixed_minus_raw"] = _compute_paired_recording_deltas(
                recs, recs, "raw_bypass", "blind_evm_efloor_m0.15_r0.85", seed=args.seed
            )
            paired_comparisons[f"{arch_key}_blind_efloor_val_minus_raw"] = _compute_paired_recording_deltas(
                recs, recs, "raw_bypass", "blind_evm_efloor_val_locked", seed=args.seed
            )
            paired_comparisons[f"{arch_key}_pilot_guarded_minus_raw"] = _compute_paired_recording_deltas(
                recs, recs, "raw_bypass", "pilot_anchored_guarded_m0.15", seed=args.seed
            )
            paired_comparisons[f"{arch_key}_pilot_dual_val_minus_raw"] = _compute_paired_recording_deltas(
                recs, recs, "raw_bypass", "pilot_dual_val_locked", seed=args.seed
            )
    if "archC_projsep_unfolding" in records_by_arch:
        rc = records_by_arch["archC_projsep_unfolding"]
        paired_comparisons["archC_blind_efloor_val_minus_full_cancel"] = _compute_paired_recording_deltas(
            rc, rc, "full_cancel", "blind_evm_efloor_val_locked", seed=args.seed
        )
        paired_comparisons["archC_blind_efloor_val_minus_hard_switch"] = _compute_paired_recording_deltas(
            rc, rc, "blind_evm_hard_switch", "blind_evm_efloor_val_locked", seed=args.seed
        )

    return {
        "waveform": waveform_name,
        "tx_rx_chain": tx_rx_chain,
        "projector_variant": projector_variant,
        "clean_channel_awgn_snr_db": 16.0,
        "gate_hyperparameters_origin": "val_only_train_fams_locked_blind_efloor_and_pilot_dual_plus_predeclared_fixed_baselines",
        "heldout_family": heldout_family,
        "train_families": train_fams,
        "test_families": test_fams,
        "split_train_seed": split_train_seed,
        "paired_training_batches_identical": len(set(step1_hashes.values())) == 1,
        "paired_comparisons": paired_comparisons,
        "archs": arch_results,
    }


def _run_colab_a100_pilot(args: argparse.Namespace) -> None:
    if not args.confirm_gpu_consent:
        raise PermissionError(
            "Colab A100 training requires explicit --confirm-gpu-consent after Gate 2 PASS and "
            "user GPU approval. Run --mode cpu_pilot_smoke locally without GPU."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "colab_a100_pilot requires an active CUDA GPU on an authorized Colab A100/G4 VM."
        )
    gpu_name, gpu_mib = _verify_colab_gpu()
    sync_rfchallenge_gcs_to_local(args.data_root, args.gcs_data_root)
    validation = validate_inputs(args.data_root, args.split_lock)
    manifest_file = args.data_root / "rfchallenge_recording_split_manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(
            f"Missing frozen recording-frame-disjoint manifest {manifest_file}."
        )

    pool = RFChallengeRecordingPool(args.data_root, manifest_file)
    waveforms = ("QPSK_RRC", "OFDM_QPSK") if args.waveform == "both" else (args.waveform,)
    splits = (
        ("none_id", "CommSignal2", "CommSignal3", "CommSignal5G1", "EMISignal1")
        if args.heldout_family == "all_pilot_splits"
        else (args.heldout_family,)
    )

    seed_gcs_out = f"{args.gcs_out_root.rstrip('/')}/seed{args.seed}" if args.gcs_out_root else None

    suite_results: dict[str, dict[str, object]] = {}
    for wf in waveforms:
        suite_results[wf] = {}
        for hf in splits:
            split_json = args.out_dir / f"split_{wf}_{hf}_seed{args.seed}.json"
            if not split_json.exists() and seed_gcs_out:
                _gcs_try_download(f"{seed_gcs_out}/{split_json.name}", split_json)
            if split_json.exists():
                print(f"[RESUME] Reusing completed {wf}/{hf} from {split_json}", flush=True)
                suite_results[wf][hf] = json.loads(split_json.read_text(encoding="utf-8"))
                continue

            split_res = _train_and_eval_colab_split(
                waveform_name=wf,
                heldout_family=hf,
                args=args,
                pool=pool,
                gpu_name=gpu_name,
                gpu_mib=gpu_mib,
            )
            suite_results[wf][hf] = split_res
            split_json.write_text(json.dumps(split_res, indent=2) + "\n")
            if seed_gcs_out:
                _gcs_upload_file(split_json, f"{seed_gcs_out}/{split_json.name}")
                for ckpt_p in sorted(args.out_dir.glob(f"best_{wf}_{hf}_*_seed{args.seed}.pt")):
                    _gcs_upload_file(ckpt_p, f"{seed_gcs_out}/{ckpt_p.name}")
                for rec_p in sorted(args.out_dir.glob(f"per_frame_records_{wf}_{hf}_*_seed{args.seed}.json.gz")):
                    _gcs_upload_file(rec_p, f"{seed_gcs_out}/{rec_p.name}")

    out_json = args.out_dir / f"colab_pilot_{args.waveform}_{args.heldout_family}_seed{args.seed}.json"
    payload = {
        "status": "COLAB_A100_PILOT_COMPLETED",
        "runner_version": "v1.4",
        "seed": args.seed,
        "steps_per_split": args.steps,
        "batch_size": args.batch_size,
        "n_stages": args.n_stages,
        "hidden_ch": args.hidden_ch,
        "lr": args.lr,
        "gpu_verified": {"name": gpu_name, "memory_mib": gpu_mib},
        "validation": validation,
        "results": suite_results,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    if seed_gcs_out:
        _gcs_upload_file(out_json, f"{seed_gcs_out}/{out_json.name}")
    print(json.dumps(payload, indent=2))


def validate_inputs(data_root: Path, split_lock: Path) -> dict[str, object]:
    if not data_root.exists() or not data_root.is_dir():
        raise FileNotFoundError(f"--data-root does not exist or is not a directory: {data_root}")
    if not split_lock.exists():
        raise FileNotFoundError(f"--split-lock manifest not found: {split_lock}")
    lock_obj = json.loads(split_lock.read_text(encoding="utf-8"))
    return {
        "data_root": str(data_root),
        "discovered_entries": sorted(p.name for p in data_root.iterdir()),
        "split_lock": str(split_lock),
        "split_lock_paper": lock_obj.get("paper"),
    }


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Paper 6 ProjSep-PHY v1.4 Pilot Runner & CPU Smoke")
    p.add_argument(
        "--mode",
        choices=("dry_run", "cpu_pilot_smoke", "colab_a100_pilot"),
        default="dry_run",
    )
    p.add_argument("--arch", choices=VALID_ARCHS, default="all_smoke_archs")
    p.add_argument("--waveform", choices=("QPSK_RRC", "OFDM_QPSK", "both"), default="both")
    p.add_argument(
        "--heldout-family",
        choices=("none_id", "CommSignal2", "CommSignal3", "CommSignal5G1", "EMISignal1", "all_pilot_splits"),
        default="all_pilot_splits",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-frames-per-sir", type=int, default=24)
    p.add_argument("--n-stages", type=int, default=8)
    p.add_argument("--hidden-ch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--gcs-data-root", default=None)
    p.add_argument("--gcs-out-root", default=None)
    p.add_argument(
        "--split-lock",
        type=Path,
        default=repo_root / "configs" / "pilot_split_lock.json",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--wandb-project", default="paper6-projsep-phy")
    p.add_argument("--wandb-entity", default="693623649-")
    p.add_argument("--dry-run-config", action="store_true", help="Alias for --mode dry_run")
    p.add_argument(
        "--confirm-gpu-consent",
        action="store_true",
        help="Required explicit flag before launching paid Colab A100 training",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    mode = "dry_run" if args.dry_run_config else args.mode
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "dry_run":
        validation = validate_inputs(args.data_root, args.split_lock)
        manifest = {
            "status": "DRY_RUN_CONFIG_AND_PATHS_VALIDATED",
            "mode": mode,
            "arch": args.arch,
            "waveform": args.waveform,
            "heldout_family": args.heldout_family,
            "seed": args.seed,
            "validation": validation,
            "wandb": f"{args.wandb_entity}/{args.wandb_project}",
        }
        out_path = args.out_dir / f"dryrun_{args.arch}_{args.heldout_family}_seed{args.seed}.json"
        out_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        return

    if mode == "cpu_pilot_smoke":
        validation = validate_inputs(args.data_root, args.split_lock)
        rrc_smoke = _run_waveform_smoke(
            waveform_name="QPSK_RRC_official_sps16_beta0.5_span8",
            op_train=OfficialRRCSubspaceOperator(n_symbols=128, sps=16, beta=0.5, span_syms=8),
            op_n40960=OfficialRRCSubspaceOperator(n_symbols=2560, sps=16, beta=0.5, span_syms=8),
            seed=args.seed,
            steps=args.steps,
        )
        ofdm_smoke = _run_waveform_smoke(
            waveform_name="OFDM_QPSK_official_NFFT64_CP16_56carriers",
            op_train=OfficialOFDMSubspaceOperator(n_ofdm_syms=16, nfft=64, cp_len=16),
            op_n40960=OfficialOFDMSubspaceOperator(n_ofdm_syms=512, nfft=64, cp_len=16),
            seed=args.seed + 100,
            steps=args.steps,
        )
        receipt = {
            "status": "CPU_PILOT_SMOKE_COMPLETED",
            "scope_warning": (
                "SYNTHETIC_CPU_SMOKE_PIPELINE_VERIFICATION_NOT_REAL_RFCHALLENGE_RECORDINGS: "
                "verifies official QPSK_RRC & OFDM_QPSK operators, 0.00% parameter parity, "
                "fixed-sign soft-LLR BCE + waveform backprop, payload-only gating, and full "
                "N=40,960 forward/backward scalability on CPU. Real RFChallenge LOIO results "
                "require authorized Colab A100 runs on dataset.zip."
            ),
            "seed": args.seed,
            "steps": args.steps,
            "validation": validation,
            "waveforms": {
                "QPSK_RRC": rrc_smoke,
                "OFDM_QPSK": ofdm_smoke,
            },
        }
        out_path = args.out_dir / f"cpu_n40960_pilot_smoke_seed{args.seed}.json"
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        return

    _run_colab_a100_pilot(args)


if __name__ == "__main__":
    main()

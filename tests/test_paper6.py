"""Comprehensive unit & Gate 2-Pre-Pilot regression tests for Paper 6 (`ProjSep-PHY v1.2`)."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

from projsep_phy.shrinkage_gates import (
    QPSK_PM1,
    QPSK_UNIT,
    blind_evm_continuous_shrinkage,
    blind_evm_hard_switch,
    fit_val_locked_gate_params,
    make_payload_mask,
    pilot_anchored_dual_shrinkage,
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


def test_official_rrc_n40960_loopback_projection_and_mismatch() -> None:
    op = OfficialRRCSubspaceOperator(n_symbols=2560, sps=16, beta=0.5, span_syms=8, offset=8)
    assert op.n_samples == 40960
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=op.n_symbols * 2)
    syms = qpsk_bits_to_symbols(bits)

    # Exact noiseless bit loopback under BOTH official linear-conv and FFT operator
    wave_lin = official_rrc_modulate(syms, sps=16, beta=0.5, span_syms=8, offset=8)
    rx_lin = official_rrc_demodulate(wave_lin, sps=16, beta=0.5, span_syms=8, offset=8)
    assert qpsk_ber(rx_lin, syms) == 0.0

    wave_fft = op.synthesize(syms)
    rx_fft = op.matched_sample(wave_fft)
    assert qpsk_ber(rx_fft, syms) == 0.0
    assert float(np.max(np.abs(rx_fft - syms))) < 1e-12
    assert float(np.max(np.abs(wave_lin[128:-128] - wave_fft[128:-128]))) < 1e-12

    # Exact MP=M terminal projection vacuity on RRC
    i_rand = rng.standard_normal(op.n_samples) + 1j * rng.standard_normal(op.n_samples)
    assert float(np.max(np.abs(op.matched_sample(op.project_in_np(i_rand)) - op.matched_sample(i_rand)))) < 1e-13

    # Exact synchronization boundaries (aligned < 1e-14, timing/CFO > 0.10)
    leak = measure_rrc_mismatch_leakage(op, syms)
    assert leak["aligned_leakage"] < 1e-14
    assert leak["timing_plus_1_sample_leakage"] > 0.05
    assert leak["cfo_0p10_cyc_per_sym_leakage"] > 0.10


def test_official_ofdm_n40960_loopback_and_cp_strip_nonvacuity() -> None:
    op = OfficialOFDMSubspaceOperator(n_ofdm_syms=512, nfft=64, cp_len=16, guard_lower=4, guard_upper=3)
    assert op.n_samples == 40960
    assert op.n_active == 56
    assert op.n_symbols == 512 * 56

    rng = np.random.default_rng(11)
    bits = rng.integers(0, 2, size=op.n_symbols * 2)
    syms = qpsk_bits_to_symbols(bits)
    wave = op.synthesize(syms)
    rx = op.matched_sample(wave)
    assert qpsk_ber(rx, syms) == 0.0
    assert float(np.max(np.abs(rx - syms))) < 1e-12
    assert float(np.linalg.norm(op.project_null_np(wave)) / np.linalg.norm(wave)) < 1e-14

    # Gate 2 exact mathematical theorem: ||M_rx Pi - M_rx||_2 = 1/sqrt(2), whereas ||M^+ Pi - M^+||_2 < 1e-14
    mrx_diff = float(np.linalg.norm(op.M_rx_blk @ op.Pi_blk - op.M_rx_blk, ord=2))
    mpinv_diff = float(np.linalg.norm(op.M_pinv_blk @ op.Pi_blk - op.M_pinv_blk, ord=2))
    assert math.isclose(mrx_diff, 1.0 / math.sqrt(2.0), rel_tol=1e-12)
    assert mpinv_diff < 1e-14


def test_soft_llr_bit_convention_zero_errors_under_bce_with_logits() -> None:
    # Gate 2 regression: previously 8/8 bits were inverted! Now MUST be 0/8 errors.
    qpsk_t = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=torch.float32
    ) / math.sqrt(2.0)
    true_bits = qpsk_symbols_to_bits(QPSK_UNIT)
    logits = qpsk_bit1_logits(qpsk_t, noise_var=0.5)
    pred_bits = (logits > 0.0).to(torch.int64).reshape(-1).numpy()
    assert int(np.sum(pred_bits != true_bits)) == 0
    loss = float(nn.BCEWithLogitsLoss()(logits, torch.from_numpy(true_bits.astype(np.float32)).reshape(4, 2)).item())
    assert loss < 0.05


def test_exact_zero_param_parity_and_tied_weight_terminal_proj() -> None:
    rrc_op = OfficialRRCSubspaceOperator(n_symbols=128, sps=16, beta=0.5, span_syms=8)
    ofdm_op = OfficialOFDMSubspaceOperator(n_ofdm_syms=16, nfft=64, cp_len=16)

    unfold_rrc = ProjSepUnfoldingNet(rrc_op, n_stages=3, hidden_ch=24).eval()
    plain_6ch = PlainResidualSeparator(n_stages=3, hidden_ch=24, input_mode="matched_6ch").eval()
    # Gate 2 regression: EXACT 0.00% parameter count difference!
    assert sum(p.numel() for p in unfold_rrc.parameters()) == sum(p.numel() for p in plain_6ch.parameters())
    plain_6ch.load_state_dict(unfold_rrc.state_dict())

    torch.manual_seed(0)
    y_rrc = torch.randn(2, 2, rrc_op.n_samples)
    y_ofdm = torch.randn(2, 2, ofdm_op.n_samples)
    with torch.no_grad():
        s_u, i_u = unfold_rrc(y_rrc)
        assert float((s_u + i_u - y_rrc).abs().max().item()) < 1e-6
        s_p0, _ = plain_6ch(y_rrc, terminal_proj=None)
        s_p1, _ = plain_6ch(y_rrc, terminal_proj=rrc_op)
        # Tied-weight terminal projection is vacuous on RRC
        sp0_c = s_p0[0, 0].numpy() + 1j * s_p0[0, 1].numpy()
        sp1_c = s_p1[0, 0].numpy() + 1j * s_p1[0, 1].numpy()
        assert float(np.max(np.abs(rrc_op.matched_sample(sp0_c) - rrc_op.matched_sample(sp1_c)))) < 1e-5

        # Tied-weight terminal projection is NON-vacuous on official CP-strip OFDM!
        so0, _ = plain_6ch(y_ofdm, terminal_proj=None)
        so1, _ = plain_6ch(y_ofdm, terminal_proj=ofdm_op)
        so0_c = so0[0, 0].numpy() + 1j * so0[0, 1].numpy()
        so1_c = so1[0, 0].numpy() + 1j * so1[0, 1].numpy()
        assert float(np.max(np.abs(ofdm_op.matched_sample(so0_c) - ofdm_op.matched_sample(so1_c)))) > 1e-3


def test_gate1_witness_small_energy_pilot_and_payload_mask() -> None:
    a_true = np.array([1 + 1j, 1 + 1j], dtype=np.complex128)
    z_obs = np.array([0.1 + 1j, 2.0 + 1j], dtype=np.complex128)
    v_est = np.array([0.5 + 0j, 1.0 + 0j], dtype=np.complex128)

    dec_raw = raw_bypass(z_obs, v_est, constellation=QPSK_PM1)
    dec_fixed = blind_evm_continuous_shrinkage(
        z_obs, v_est, constellation=QPSK_PM1, fixed_initial_decision=True
    )
    dec_global = blind_evm_continuous_shrinkage(
        z_obs, v_est, constellation=QPSK_PM1, fixed_initial_decision=False
    )
    assert math.isclose(dec_raw.proxy_after, 1.81, rel_tol=1e-9)
    assert math.isclose(dec_fixed.gamma, 0.44, rel_tol=1e-9)
    assert math.isclose(dec_fixed.proxy_after, 1.088, rel_tol=1e-9)
    assert qpsk_ber(dec_raw.symbols_out, a_true) == 0.0
    assert qpsk_ber(dec_fixed.symbols_out, a_true) == 0.25
    assert math.isclose(dec_global.gamma, 1.0, rel_tol=1e-9)

    # Gate 2 small-energy pilot regression (`1e-14` pilot energy MUST NOT drop to gamma=0)
    z_small = np.array([1e-7 + 1e-7j, 1e-7 - 1e-7j], dtype=np.complex128)
    a_small = np.array([0.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
    dec_small = pilot_anchored_shrinkage(
        z_small, z_small.copy(), pilot_indices=np.array([0]), pilot_symbols=a_small[:1]
    )
    assert math.isclose(dec_small.gamma, 1.0, rel_tol=1e-9)
    assert dec_small.proxy_after < 1e-28

    # Payload-only mask strictly excludes pilot indices
    p_idx = np.array([0, 16, 32])
    mask = make_payload_mask(64, p_idx)
    assert int(np.sum(mask)) == 61 and not any(mask[p_idx])

    # Guarded continuous shrinkage snaps to gamma=0 on clean channel with tiny noise
    rng = np.random.default_rng(123)
    a_clean = rng.choice(QPSK_UNIT, size=64)
    v_art = (rng.standard_normal(64) + 1j * rng.standard_normal(64)) * 0.2
    dec_guard = blind_evm_continuous_shrinkage(a_clean, v_art, min_rel_gain=0.15)
    assert dec_guard.gamma == 0.0
    assert blind_evm_hard_switch(a_clean, v_art).gamma == 0.0


def test_colab_pilot_runner_rejects_missing_data_root(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "colab_pilot_runner.py"
    bad_proc = subprocess.run(
        [
            "python3",
            str(script),
            "--dry-run-config",
            "--data-root",
            str(tmp_path / "missing_rf_dir"),
            "--out-dir",
            str(tmp_path / "out_bad"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0


def test_rfchallenge_io_manifest_isolation_and_exact_sir(tmp_path: Path) -> None:
    import h5py  # type: ignore[import-not-found]

    from projsep_phy.rfchallenge_io import (
        FAMILIES,
        RFChallengeRecordingPool,
        synthesize_exact_sir_batch,
    )

    n_len = 2560 * 16  # 40960
    rng = np.random.default_rng(99)
    fams_meta: dict[str, object] = {}
    tv_dir = tmp_path / "dataset" / "interferenceset_frame"
    te_dir = tmp_path / "dataset" / "testset1_frame"
    tv_dir.mkdir(parents=True, exist_ok=True)
    te_dir.mkdir(parents=True, exist_ok=True)

    for fam in FAMILIES:
        # Deliberately scale alternating frames by 0.5x vs 2.5x power (mimicking 5G1/EMI variance)
        arr_tv = (rng.standard_normal((4, n_len + 128)) + 1j * rng.standard_normal((4, n_len + 128))).astype(
            np.complex64
        )
        arr_tv[1] *= 2.5
        arr_tv[2] *= 0.5
        arr_te = (rng.standard_normal((2, n_len + 128)) + 1j * rng.standard_normal((2, n_len + 128))).astype(
            np.complex64
        ) * 1.8
        with h5py.File(tv_dir / f"{fam}_raw_data.h5", "w") as f:
            f.create_dataset("dataset", data=arr_tv)
        with h5py.File(te_dir / f"{fam}_test1_raw_data.h5", "w") as f:
            f.create_dataset("dataset", data=arr_te)
        fams_meta[fam] = {
            "trainval_h5_rel": f"dataset/interferenceset_frame/{fam}_raw_data.h5",
            "test_h5_rel": f"dataset/testset1_frame/{fam}_test1_raw_data.h5",
            "train_indices": [0, 1],
            "val_indices": [2, 3],
            "test_indices": [0, 1],
        }

    mf_path = tmp_path / "rfchallenge_recording_split_manifest.json"
    import json

    mf_path.write_text(
        json.dumps(
            {
                "zero_overlap_verified": True,
                "slice_length_samples": n_len,
                "families": fams_meta,
            }
        )
    )
    pool = RFChallengeRecordingPool(tmp_path, mf_path)
    op = OfficialRRCSubspaceOperator(n_symbols=2560, sps=16, beta=0.5, span_syms=8)
    y_t, s_t, _, _ = synthesize_exact_sir_batch(
        pool=pool,
        op=op,
        families=["CommSignal5G1"],
        split="test",
        batch_size=2,
        sir_values=-6.0,
        snr_db=60.0,
        rng=rng,
    )
    s_c = s_t.numpy()[:, 0] + 1j * s_t.numpy()[:, 1]
    i_c = (y_t.numpy()[:, 0] + 1j * y_t.numpy()[:, 1]) - s_c
    realized_sir_db = 10.0 * np.log10(np.mean(np.abs(s_c) ** 2, axis=-1) / np.mean(np.abs(i_c) ** 2, axis=-1))
    assert np.allclose(realized_sir_db, -6.0, atol=0.05)


def test_v13_official_finite_rrc_operator_and_torch_matched_filter() -> None:
    from projsep_phy.subspace_ops import OfficialFiniteRRCSubspaceOperator

    op = OfficialFiniteRRCSubspaceOperator(n_symbols=2560, sps=16, beta=0.5, span_syms=8, offset=8)
    rng = np.random.default_rng(31)
    syms = qpsk_bits_to_symbols(rng.integers(0, 2, size=op.n_symbols * 2))
    tx_op = op.synthesize(syms)
    tx_ref = official_rrc_modulate(syms, sps=16, beta=0.5, span_syms=8, offset=8)
    assert float(np.max(np.abs(tx_op - tx_ref))) == 0.0

    rx_np = op.matched_sample(tx_op)
    assert qpsk_ber(rx_np, syms) == 0.0

    # Differentiable PyTorch finite `same`-convolution RX matches NumPy demodulator within float32 precision
    iq_t = torch.from_numpy(np.stack([tx_op.real, tx_op.imag], axis=0)[None].astype(np.float32)).requires_grad_(True)
    sym_t = op.matched_sample_torch(iq_t)
    sym_t_np = sym_t[0, :, 0].detach().numpy() + 1j * sym_t[0, :, 1].detach().numpy()
    assert float(np.max(np.abs(sym_t_np - rx_np))) < 1e-5
    (sym_t ** 2).mean().backward()
    assert iq_t.grad is not None and float(iq_t.grad.norm().item()) > 0.0


def test_v13_shared_train_batch_rng_and_paired_recording_deltas(tmp_path: Path) -> None:
    import hashlib
    import importlib.util
    import json

    import h5py  # type: ignore[import-not-found]

    from projsep_phy.rfchallenge_io import (
        FAMILIES,
        RFChallengeRecordingPool,
        synthesize_exact_sir_batch,
    )

    n_len = 40960
    rng = np.random.default_rng(77)
    tv_dir = tmp_path / "dataset" / "interferenceset_frame"
    te_dir = tmp_path / "dataset" / "testset1_frame"
    tv_dir.mkdir(parents=True, exist_ok=True)
    te_dir.mkdir(parents=True, exist_ok=True)
    fams_meta = {}
    for fam in FAMILIES:
        arr_tv = (rng.standard_normal((4, n_len)) + 1j * rng.standard_normal((4, n_len))).astype(np.complex64)
        arr_te = (rng.standard_normal((2, n_len)) + 1j * rng.standard_normal((2, n_len))).astype(np.complex64)
        with h5py.File(tv_dir / f"{fam}_raw_data.h5", "w") as f:
            f.create_dataset("dataset", data=arr_tv)
        with h5py.File(te_dir / f"{fam}_test1_raw_data.h5", "w") as f:
            f.create_dataset("dataset", data=arr_te)
        fams_meta[fam] = {
            "trainval_h5_rel": f"dataset/interferenceset_frame/{fam}_raw_data.h5",
            "test_h5_rel": f"dataset/testset1_frame/{fam}_test1_raw_data.h5",
            "train_indices": [0, 1],
            "val_indices": [2, 3],
            "test_indices": [0, 1],
        }
    mf_path = tmp_path / "rfchallenge_recording_split_manifest.json"
    mf_path.write_text(json.dumps({"zero_overlap_verified": True, "slice_length_samples": n_len, "families": fams_meta}))
    pool = RFChallengeRecordingPool(tmp_path, mf_path)
    op = OfficialOFDMSubspaceOperator(n_ofdm_syms=512, nfft=64, cp_len=16)

    # Identical RNG reset yields identical SHA-256 batches + recording metadata
    y1, _, _, b1, meta1 = synthesize_exact_sir_batch(
        pool, op, ["CommSignal2", "CommSignal3"], "train", 2, [0.0, 3.0], 16.0, np.random.default_rng(10043), return_meta=True
    )
    y2, _, _, b2, meta2 = synthesize_exact_sir_batch(
        pool, op, ["CommSignal2", "CommSignal3"], "train", 2, [0.0, 3.0], 16.0, np.random.default_rng(10043), return_meta=True
    )
    h1 = hashlib.sha256(y1.numpy().tobytes() + b1.tobytes()).hexdigest()
    h2 = hashlib.sha256(y2.numpy().tobytes() + b2.tobytes()).hexdigest()
    assert h1 == h2 and len(meta1) == 2 and meta1 == meta2
    assert {"frame_idx", "family", "recording_idx", "crop_start", "sir_db"} <= set(meta1[0].keys())

    # Paired recording-cluster delta CI sanity check
    spec = importlib.util.spec_from_file_location(
        "colab_pilot_runner",
        Path(__file__).resolve().parents[1] / "scripts" / "colab_pilot_runner.py",
    )
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    recs_ref = [
        {
            "sir_key": "+0dB",
            "frame_idx": i,
            "family": "EMISignal1",
            "recording_idx": i // 2,
            "crop_start": 0,
            "n_payload_bits": 1000,
            "bit_errors_by_policy": {"raw_bypass": 100, "blind_evm_guarded_m0.15": 120},
            "ber_by_policy": {"raw_bypass": 0.10, "blind_evm_guarded_m0.15": 0.12},
        }
        for i in range(6)
    ]
    recs_cand = [
        {
            **r,
            "bit_errors_by_policy": {"raw_bypass": 100, "blind_evm_guarded_m0.15": 40},
            "ber_by_policy": {"raw_bypass": 0.10, "blind_evm_guarded_m0.15": 0.04},
        }
        for r in recs_ref
    ]
    d = runner._compute_paired_recording_deltas(recs_ref, recs_cand, "blind_evm_guarded_m0.15", "blind_evm_guarded_m0.15", seed=42)
    assert d["n_unique_recordings"] == 3 and d["bit_error_delta_total"] == -480
    assert math.isclose(d["ber_delta_mean"], -0.08, abs_tol=1e-6)
    assert math.isclose(d["harm_rate_delta_mean"], -1.0, abs_tol=1e-6)


def test_gcs_upload_and_download_rebuild_fs_on_401(tmp_path: Path, monkeypatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "colab_pilot_runner",
        Path(__file__).resolve().parents[1] / "scripts" / "colab_pilot_runner.py",
    )
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    local_src = tmp_path / "split.json"
    local_src.write_text('{"ok": true}\n', encoding="utf-8")
    dl_dst = tmp_path / "dl" / "split.json"
    token_file = tmp_path / "tok"
    token_file.write_text("stale_tok\n", encoding="utf-8")
    monkeypatch.setenv("PAPER_GCS_TOKEN_FILE", str(token_file))
    monkeypatch.setattr(runner.time, "sleep", lambda _s: None)

    seen: list[str] = []

    class _FakeFS:
        def __init__(self, tok: str) -> None:
            self.tok = tok

        def put(self, src: str, uri: str) -> None:
            del src, uri
            if self.tok == "stale_tok":
                token_file.write_text("fresh_tok\n", encoding="utf-8")
                raise OSError("Invalid Credentials, 401")

        def exists(self, uri: str) -> bool:
            del uri
            return True

        def get(self, uri: str, dst: str) -> None:
            del uri
            if self.tok == "stale_tok":
                token_file.write_text("fresh_tok\n", encoding="utf-8")
                raise OSError("Invalid Credentials, 401")
            Path(dst).write_text("ok", encoding="utf-8")

    def _fake_build():
        tok = token_file.read_text(encoding="utf-8").strip()
        seen.append(tok)
        return _FakeFS(tok)

    monkeypatch.setattr(runner, "_build_gcs_fs", _fake_build)
    runner._gcs_upload_file(local_src, "gs://bucket/split.json", retries=2)
    assert seen == ["stale_tok", "fresh_tok"]

    seen.clear()
    token_file.write_text("stale_tok\n", encoding="utf-8")
    assert runner._gcs_try_download("gs://bucket/split.json", dl_dst, retries=2) is True
    assert dl_dst.read_text(encoding="utf-8") == "ok"
    assert seen == ["stale_tok", "fresh_tok"]


def test_v14_b_p6_1_internal_rms_norm_exact_conservation_and_8stage64ch_parity() -> None:
    torch.manual_seed(42)
    op = OfficialOFDMSubspaceOperator(n_ofdm_syms=16, nfft=64, cp_len=16)
    arch_a = PlainResidualSeparator(n_stages=8, hidden_ch=64, input_mode="matched_6ch")
    arch_c = ProjSepUnfoldingNet(op, n_stages=8, hidden_ch=64)

    pa = sum(p.numel() for p in arch_a.parameters())
    pc = sum(p.numel() for p in arch_c.parameters())
    assert pa == pc

    base_y = torch.randn(2, 2, op.n_samples)
    for scale in (1e-3, 1.0, 1e3):
        y_scaled = base_y * scale
        for net in (arch_a, arch_c):
            net.zero_grad()
            s_hat, i_hat = net(y_scaled)
            err = float((s_hat + i_hat - y_scaled).abs().max().item())
            assert err < 1e-4 * max(1.0, scale)
            loss = torch.mean(s_hat**2)
            loss.backward()
            grad_norm = math.sqrt(sum(float((p.grad**2).sum().item()) for p in net.parameters() if p.grad is not None))
            assert grad_norm > 0.0


def test_v14_b_p6_2_energy_floor_blocks_zero_collapse_and_val_only_locking() -> None:
    rng = np.random.default_rng(123)
    n_syms = 256
    pilot_idx = np.arange(0, n_syms, 16)
    payload_mask = make_payload_mask(n_syms, pilot_idx)

    bits_true = rng.integers(0, 2, size=n_syms * 2)
    a_t = qpsk_bits_to_symbols(bits_true)
    # Strong independent interference (SIR <= -18 dB, rms > 6.0) where over-subtraction (v_hat = z) shrinks constellation < 0.85
    interf = 6.0 * (rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms))
    z_col = a_t + interf
    assert float(np.sqrt(np.mean(np.abs(z_col) ** 2))) > 2.0
    v_over = z_col.copy()

    dec_unguarded = blind_evm_continuous_shrinkage(z_col, v_over, min_rel_gain=0.15, min_rms_floor=0.0)
    rms_unguarded = float(np.sqrt(np.mean(np.abs(dec_unguarded.symbols_out) ** 2)))
    assert dec_unguarded.gamma > 0.90
    assert rms_unguarded < 0.85

    dec_efloor = blind_evm_continuous_shrinkage(z_col, v_over, min_rel_gain=0.15, min_rms_floor=0.85)
    rms_efloor = float(np.sqrt(np.mean(np.abs(dec_efloor.symbols_out) ** 2)))
    assert dec_efloor.gamma == 0.0 or rms_efloor >= 0.85 - 1e-6

    dec_dual = pilot_anchored_dual_shrinkage(
        z_col,
        v_over,
        pilot_idx,
        a_t[pilot_idx],
        min_rel_gain=0.15,
        min_cos_gain=0.01,
        min_rms_floor=0.85,
    )
    assert dec_dual.gamma == 0.0

    # Val-only fitting keeps clean-channel harm <= 0.01
    val_samples = []
    for _ in range(10):
        b_c = rng.integers(0, 2, size=n_syms * 2)
        a_c = qpsk_bits_to_symbols(b_c)
        z_c = a_c + 0.05 * (rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms))
        v_c = 0.4 * a_c + 0.2 * (rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms))
        val_samples.append(("inf_clean", z_c, v_c, a_c, qpsk_symbols_to_bits(a_c[payload_mask])))

        b_i = rng.integers(0, 2, size=n_syms * 2)
        a_i = qpsk_bits_to_symbols(b_i)
        v_true = 2.0 * (rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms))
        z_i = a_i + v_true
        val_samples.append(("-6dB", z_i, v_true * 0.95, a_i, qpsk_symbols_to_bits(a_i[payload_mask])))

    locked = fit_val_locked_gate_params(val_samples, pilot_idx=pilot_idx, payload_mask=payload_mask)
    assert locked["blind_efloor_val"]["val_clean_harm"] <= 0.01
    assert locked["pilot_dual_val"]["val_clean_harm"] <= 0.01

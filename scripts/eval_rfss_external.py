#!/usr/bin/env python3
"""External 3GPP RFSS (arXiv:2508.12106v2 / Chrishao/rfss) evaluator for Paper 6 (NB-P6-v14-3 Part 2)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-not-found]
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment  # type: ignore[import-not-found]
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projsep_phy.subspace_ops import mixture_consistent_split
from projsep_phy.unfolding_net import PlainResidualSeparator, _ResidualBlock1D

SEGMENT_LEN = 7680
OFFICIAL_SPLITS: dict[str, tuple[int, int]] = {
    "train": (0, 70000),
    "val": (70000, 85000),
    "test": (85000, 100000),
}
SNR_BINS: tuple[tuple[str, float, float], ...] = (
    ("[-10, 0)", -10.0, 0.0),
    ("[0, 10)", 0.0, 10.0),
    ("[10, 20)", 10.0, 20.0),
    ("[20, 30)", 20.0, 30.0),
    ("[30, 40]", 30.0, 40.001),
)


def compute_si_sinr(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Phase-sensitive zero-mean SI-SINR (dB), aligned with dataset_RFSS + 180-deg flip guard."""
    length = min(len(estimate), len(reference))
    if length == 0:
        return -100.0
    s_hat = np.asarray(estimate[:length], dtype=np.complex128)
    s = np.asarray(reference[:length], dtype=np.complex128)
    s_hat = s_hat - s_hat.mean()
    s = s - s.mean()

    ref_power = float(np.real(np.dot(s.conj(), s)))
    if ref_power < 1e-12:
        return -100.0

    dot = float(np.real(np.dot(s_hat.conj(), s)))
    if dot <= 0.0:
        return -100.0
    s_target = (dot / ref_power) * s
    e_noise = s_hat - s_target

    target_power = float(np.real(np.dot(s_target.conj(), s_target)))
    noise_power = float(np.real(np.dot(e_noise.conj(), e_noise)))
    if target_power < 1e-12:
        return -100.0
    if noise_power < 1e-12:
        return 100.0
    return float(max(-100.0, min(100.0, 10.0 * np.log10(target_power / noise_power))))


def permutation_invariant_si_sinr(
    estimates: list[np.ndarray],
    references: list[np.ndarray],
) -> tuple[float, list[int]]:
    """Optimal Hungarian assignment over zero-mean phase-sensitive SI-SINR."""
    n = min(len(estimates), len(references))
    if n == 0:
        return -100.0, []
    mat = np.full((n, n), -100.0, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            mat[i, j] = compute_si_sinr(estimates[i], references[j])
    row_ind, col_ind = linear_sum_assignment(-mat)
    return float(mat[row_ind, col_ind].mean()), [int(c) for c in col_ind]


def _complex_linear_resample(sig: np.ndarray, new_len: int) -> np.ndarray:
    """Complex 1D linear interpolation matching PyTorch F.interpolate(align_corners=True)."""
    if len(sig) == new_len or new_len <= 1 or len(sig) <= 1:
        if len(sig) >= new_len:
            return np.asarray(sig[:new_len], dtype=np.complex128)
        out = np.zeros(new_len, dtype=np.complex128)
        out[: len(sig)] = sig
        return out
    x_old = np.linspace(0.0, 1.0, len(sig), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    re = np.interp(x_new, x_old, sig.real)
    im = np.interp(x_new, x_old, sig.imag)
    return re + 1j * im


def _normalize_power_np(sig: np.ndarray, target_power_db: float) -> np.ndarray:
    cur_pow = float(np.mean(np.abs(sig) ** 2))
    if cur_pow < 1e-12:
        return sig
    target_pow = 10.0 ** (float(target_power_db) / 10.0)
    return sig * np.sqrt(target_pow / cur_pow)


def build_aligned_references(source_block: np.ndarray, meta: dict[str, Any], signal_len: int) -> np.ndarray:
    """Rebuild exact per-source aligned references matching Chrishao/rfss `utils_mixing.py`."""
    mixing = meta["mixing_params"]
    sources = meta["sources"]
    rates = [float(src["signal_params"]["sample_rate"]) for src in sources]
    mix_rate = max(rates)
    freq_offsets = mixing.get("frequency_offsets_hz", [0.0] * len(sources))
    power_ratios = mixing.get("power_ratios_db", [0.0] * len(sources))
    mixing_mode = str(mixing.get("mixing_mode", "co-channel"))

    out = np.zeros((len(sources), signal_len), dtype=np.complex128)
    t_vec = np.arange(signal_len, dtype=np.float64) / mix_rate
    for i, rate in enumerate(rates):
        row = np.asarray(source_block[i], dtype=np.complex128)
        nonzero = np.nonzero(row)[0]
        native_len = int(nonzero[-1]) + 1 if len(nonzero) else 1
        sig = row[:native_len]
        if abs(rate - mix_rate) > 1.0:
            new_len = max(1, round((native_len / rate) * mix_rate))
            sig = _complex_linear_resample(sig, new_len)

        padded = np.zeros(signal_len, dtype=np.complex128)
        copy_len = min(len(sig), signal_len)
        padded[:copy_len] = sig[:copy_len]

        f_off = float(freq_offsets[i]) if mixing_mode == "adjacent-channel" else 0.0
        if abs(f_off) > 0.0:
            padded = padded * np.exp(1j * 2.0 * np.pi * f_off * t_vec)

        out[i] = _normalize_power_np(padded, float(power_ratios[i]))
    return out


def extract_rfss_segment(
    mixed: np.ndarray,
    refs: np.ndarray,
    idx: int,
    segment_len: int = SEGMENT_LEN,
    crop_seed: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract aligned window matching `dataset_RFSS/check/eval_all.py`."""
    length = len(mixed)
    seg = min(length, segment_len)
    start = 0
    if crop_seed is not None and length > segment_len:
        start = int(np.random.RandomState([int(crop_seed), int(idx)]).randint(0, length - segment_len + 1))
    return mixed[start : start + seg], refs[:, start : start + seg]


def estimate_band_fraction(meta: dict[str, Any], source_idx: int = 0) -> float:
    """Compute normalized baseband support fraction `(0, 1]` of source `source_idx` at mixture rate."""
    sources = meta.get("sources", [])
    if not sources or source_idx >= len(sources):
        return 0.5
    rates = [float(s["signal_params"]["sample_rate"]) for s in sources]
    mix_rate = max(rates)
    src_rate = float(sources[source_idx]["signal_params"]["sample_rate"])
    return float(max(0.05, min(1.0, src_rate / max(mix_rate, 1.0))))


def build_spectral_band_mask(n_samples: int, band_fraction: float, center_norm_hz: float = 0.0) -> torch.Tensor:
    """Construct orthonormal `[N]` FFT frequency-support mask for spectral subspace Pi_band."""
    freqs = np.fft.fftfreq(n_samples)  # [-0.5, 0.5)
    # Circular frequency distance in [-0.5, 0.5]
    dist = np.abs(((freqs - center_norm_hz + 0.5) % 1.0) - 0.5)
    mask = (dist <= 0.5 * band_fraction).astype(np.float32)
    return torch.from_numpy(mask)


def spectral_decompose_torch(iq: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthogonal Fourier subspace split `[B, 2, N] -> (Pi_band(r), Pi_perp_band(r))`."""
    z = torch.complex(iq[:, 0, :], iq[:, 1, :])
    z_f = torch.fft.fft(z, dim=-1)
    m = mask.to(device=z.device, dtype=z_f.real.dtype)
    if m.ndim == 1:
        m = m.unsqueeze(0)
    proj = torch.fft.ifft(z_f * m, dim=-1)
    in_sub = torch.stack([proj.real, proj.imag], dim=1).to(dtype=iq.dtype)
    return in_sub, iq - in_sub


class RFSSProjSepUnfoldingNet(nn.Module):
    """Arch-C: Spectral-band subspace Deep Unfolding (0.00% param delta vs PlainResidualSeparator)."""

    def __init__(self, n_stages: int = 8, hidden_ch: int = 64, default_band_fraction: float = 0.5) -> None:
        super().__init__()
        self.default_band_fraction = default_band_fraction
        self.stages = nn.ModuleList(
            [
                _ResidualBlock1D(in_ch=6, hidden_ch=hidden_ch, out_ch=2, dilation=2 ** (idx % 8))
                for idx in range(n_stages)
            ]
        )

    def forward(
        self, y: torch.Tensor, band_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = torch.sqrt(torch.mean(y * y, dim=(1, 2), keepdim=True)).clamp(min=1e-6)
        y_norm = y / scale
        if band_mask is None:
            band_mask = build_spectral_band_mask(y.shape[-1], self.default_band_fraction)
        i_est = torch.zeros_like(y_norm)
        for stage in self.stages:
            r = y_norm - i_est
            r_in, r_null = spectral_decompose_torch(r, band_mask)
            inp = torch.cat([r_in, r_null, i_est], dim=1)
            i_est = i_est + stage(inp)
        s_tilde = y_norm - i_est
        s_unit, i_unit = mixture_consistent_split(y_norm, s_tilde, i_est, alpha=0.5)
        return s_unit * scale, i_unit * scale


def shrink_rfss_waveform(
    y_c: np.ndarray,
    i_c: np.ndarray,
    *,
    min_rel_gain: float = 0.05,
    min_rms_ratio: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Blind mixture-energy consistency shrinkage `s_safe = y - gamma * i_hat` (zero test labels)."""
    p_y = float(np.real(np.vdot(y_c, y_c)))
    p_i = float(np.real(np.vdot(i_c, i_c)))
    if p_y < 1e-12 or p_i < 1e-12:
        return y_c.copy(), 0.0

    # Least-squares step minimizing mixture cancellation residual ||y - gamma * i_hat||^2
    dot = float(np.real(np.vdot(i_c, y_c)))
    gamma_ls = float(max(0.0, min(1.0, dot / p_i)))
    s_cand = y_c - gamma_ls * i_c
    p_cand = float(np.real(np.vdot(s_cand, s_cand)))
    rel_gain = (p_y - p_cand) / (p_y + 1e-12)
    rms_ratio = float(np.sqrt(max(p_cand, 0.0) / (p_y + 1e-12)))

    if rel_gain <= min_rel_gain or rms_ratio < min_rms_ratio:
        return y_c.copy(), 0.0

    weight = min(1.0, max(0.0, (rel_gain - min_rel_gain) / max(1e-6, 1.0 - min_rel_gain)))
    gamma = float(gamma_ls * np.sqrt(weight))
    return y_c - gamma * i_c, gamma


def fit_rfss_val_shrinkage(
    val_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    max_val_harm: float = 0.05,
) -> dict[str, float]:
    """Grid-search `(min_rel_gain, min_rms_ratio)` strictly on validation tuples `(y, s1, s2, i_hat)`."""
    best: dict[str, float] | None = None
    fallback: dict[str, float] | None = None
    for min_rel in (0.0, 0.05, 0.10, 0.20, 0.35):
        for min_rms in (0.10, 0.25, 0.45, 0.65, 0.80):
            gains: list[float] = []
            harms: list[float] = []
            for y_c, r0, r1, i_c in val_records:
                base_in = float(np.mean([compute_si_sinr(y_c, r0), compute_si_sinr(y_c, r1)]))
                s_safe, _ = shrink_rfss_waveform(y_c, i_c, min_rel_gain=min_rel, min_rms_ratio=min_rms)
                i_safe = y_c - s_safe
                sep_score, _ = permutation_invariant_si_sinr([s_safe, i_safe], [r0, r1])
                gains.append(sep_score - base_in)
                harms.append(1.0 if sep_score < base_in - 1e-6 else 0.0)
            cand = {
                "min_rel_gain": min_rel,
                "min_rms_ratio": min_rms,
                "val_mean_gain_db": round(float(np.mean(gains)), 5),
                "val_harm_rate": round(float(np.mean(harms)), 5),
            }
            if fallback is None or cand["val_mean_gain_db"] > fallback["val_mean_gain_db"]:
                fallback = cand
            if cand["val_harm_rate"] <= max_val_harm and (
                best is None or cand["val_mean_gain_db"] > best["val_mean_gain_db"]
            ):
                best = cand
    chosen = best if best is not None else fallback
    assert chosen is not None
    return chosen


def _load_rfss_samples(
    h5_handle: Any,
    start_idx: int,
    end_idx: int,
    max_samples: int,
    segment_len: int,
    crop_seed: int | None,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Stream strictly 2-source samples from `[start_idx, end_idx)` without bulk loading."""
    total_avail = int(h5_handle.attrs.get("actual_samples", len(h5_handle["signal_lengths"])))
    hi = min(end_idx, total_avail)
    if start_idx >= hi:
        return []
    candidates = np.arange(start_idx, hi)
    if len(candidates) > max_samples * 3:
        candidates = rng.choice(candidates, size=min(len(candidates), max_samples * 4), replace=False)

    out: list[dict[str, Any]] = []
    for idx in candidates:
        idx_i = int(idx)
        meta = json.loads(h5_handle["metadata"][idx_i])
        if int(meta["num_sources"]) != 2:
            continue
        length = int(h5_handle["signal_lengths"][idx_i])
        if length < 16:
            continue
        refs = build_aligned_references(h5_handle["source_signals"][idx_i, :2], meta, length)
        mixed = np.asarray(h5_handle["mixed_signals"][idx_i, :length], dtype=np.complex128)
        seg_m, seg_r = extract_rfss_segment(mixed, refs, idx_i, segment_len=segment_len, crop_seed=crop_seed)
        if len(seg_m) < segment_len:
            pad_len = segment_len - len(seg_m)
            seg_m = np.pad(seg_m, (0, pad_len))
            seg_r = np.pad(seg_r, ((0, 0), (0, pad_len)))
        out.append({"idx": idx_i, "meta": meta, "mixed": seg_m, "refs": seg_r})
        if len(out) >= max_samples:
            break
    return out


def _pi_si_sinr_loss(
    s1_hat: torch.Tensor, s2_hat: torch.Tensor, r0: torch.Tensor, r1: torch.Tensor
) -> torch.Tensor:
    """Scale-invariant permutation-invariant real-projection SNR loss for 2-source training."""

    def _pair_loss(sh: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        sh_c = sh - sh.mean(dim=-1, keepdim=True)
        st_c = st - st.mean(dim=-1, keepdim=True)
        dot = torch.sum(sh_c * st_c, dim=(1, 2), keepdim=True).clamp(min=0.0)
        ref_pow = torch.sum(st_c * st_c, dim=(1, 2), keepdim=True).clamp(min=1e-8)
        alpha = dot / ref_pow
        proj = alpha * st_c
        err = sh_c - proj
        num = torch.sum(proj * proj, dim=(1, 2)).clamp(min=1e-8)
        den = torch.sum(err * err, dim=(1, 2)).clamp(min=1e-8)
        return -10.0 * torch.log10(num / den)

    l_p1 = 0.5 * (_pair_loss(s1_hat, r0) + _pair_loss(s2_hat, r1))
    l_p2 = 0.5 * (_pair_loss(s1_hat, r1) + _pair_loss(s2_hat, r0))
    return torch.mean(torch.minimum(l_p1, l_p2))


def _bootstrap_ci95(values: list[float], n_boot: int = 2000, seed: int = 0) -> list[float]:
    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2:
        v = round(float(arr[0]), 5)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def _open_rfss_h5(h5_path: Path | None, hf_repo: str | None, hf_file: str):
    if h5_path is not None:
        return h5py.File(h5_path, "r"), None
    if hf_repo:
        import fsspec  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_url  # type: ignore[import-not-found]

        url = hf_hub_url(repo_id=hf_repo, filename=hf_file, repo_type="dataset")
        fs = fsspec.filesystem("http")
        remote_f = fs.open(url, "rb")
        return h5py.File(remote_f, "r"), remote_f
    raise ValueError("Provide either --h5-path or --hf-repo")


def run_rfss_benchmark(
    *,
    h5_path: Path | None,
    hf_repo: str | None,
    hf_file: str,
    out_json: Path,
    seed: int = 42,
    steps: int = 200,
    batch_size: int = 4,
    n_stages: int = 8,
    hidden_ch: int = 64,
    lr: float = 1e-3,
    n_train: int = 256,
    n_val: int = 64,
    n_test: int = 200,
    segment_len: int = SEGMENT_LEN,
    split_bounds: dict[str, tuple[int, int]] | None = None,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Train & evaluate capacity-matched Arch-A vs Arch-C + val-locked shrinkage on RFSS 2-source mixtures."""
    bounds = split_bounds if split_bounds is not None else OFFICIAL_SPLITS
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else torch.device(device_str)

    h5f, remote_handle = _open_rfss_h5(h5_path, hf_repo, hf_file)
    try:
        train_s = _load_rfss_samples(h5f, *bounds["train"], max_samples=n_train, segment_len=segment_len, crop_seed=seed, rng=rng)
        val_s = _load_rfss_samples(h5f, *bounds["val"], max_samples=n_val, segment_len=segment_len, crop_seed=0, rng=rng)
        test_s = _load_rfss_samples(h5f, *bounds["test"], max_samples=n_test, segment_len=segment_len, crop_seed=0, rng=rng)
    finally:
        h5f.close()
        if remote_handle is not None:
            remote_handle.close()

    if not train_s or not val_s or not test_s:
        raise ValueError(f"Insufficient 2-source RFSS samples: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}")

    arch_a = PlainResidualSeparator(n_stages=n_stages, hidden_ch=hidden_ch, input_mode="matched_6ch").to(device)
    arch_c = RFSSProjSepUnfoldingNet(n_stages=n_stages, hidden_ch=hidden_ch, default_band_fraction=0.5).to(device)
    pa = sum(p.numel() for p in arch_a.parameters())
    pc = sum(p.numel() for p in arch_c.parameters())
    if pa != pc:
        raise AssertionError(f"Expected 0% param parity between Arch-A ({pa}) and Arch-C ({pc})")

    def _to_tensors(samples: list[dict[str, Any]]):
        y_arr = np.stack([np.stack([s["mixed"].real, s["mixed"].imag], axis=0) for s in samples]).astype(np.float32)
        r0_arr = np.stack([np.stack([s["refs"][0].real, s["refs"][0].imag], axis=0) for s in samples]).astype(np.float32)
        r1_arr = np.stack([np.stack([s["refs"][1].real, s["refs"][1].imag], axis=0) for s in samples]).astype(np.float32)
        masks = torch.stack(
            [build_spectral_band_mask(segment_len, estimate_band_fraction(s["meta"], 0)) for s in samples]
        )
        return torch.from_numpy(y_arr), torch.from_numpy(r0_arr), torch.from_numpy(r1_arr), masks

    tr_y, tr_r0, tr_r1, tr_m = _to_tensors(train_s)

    results_by_arch: dict[str, Any] = {}
    for arch_name, model in (("archA_plain_matched6ch", arch_a), ("archC_spectral_unfolding", arch_c)):
        torch.manual_seed(seed)
        tr_rng = np.random.default_rng(seed + 17)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            idx_b = tr_rng.integers(0, len(train_s), size=min(batch_size, len(train_s)))
            yb = tr_y[idx_b].to(device)
            r0b = tr_r0[idx_b].to(device)
            r1b = tr_r1[idx_b].to(device)
            mb = tr_m[idx_b].to(device)
            opt.zero_grad()
            if isinstance(model, RFSSProjSepUnfoldingNet):
                s1, s2 = model(yb, band_mask=mb)
            else:
                s1, s2 = model(yb)
            loss = _pi_si_sinr_loss(s1, s2, r0b, r1b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()

        def _infer(
            samples: list[dict[str, Any]], mdl: nn.Module = model
        ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
            sy, _, _, sm = _to_tensors(samples)
            i_preds: list[np.ndarray] = []
            with torch.no_grad():
                for st in range(0, len(samples), 8):
                    yb = sy[st : st + 8].to(device)
                    mb = sm[st : st + 8].to(device)
                    if isinstance(mdl, RFSSProjSepUnfoldingNet):
                        _, i_hat = mdl(yb, band_mask=mb)
                    else:
                        _, i_hat = mdl(yb)
                    ih = i_hat.cpu().numpy()
                    for k in range(ih.shape[0]):
                        i_preds.append(ih[k, 0] + 1j * ih[k, 1])
            return [(s["mixed"], s["refs"][0], s["refs"][1], i_preds[idx_s]) for idx_s, s in enumerate(samples)]

        val_pairs = _infer(val_s)
        gate_cfg = fit_rfss_val_shrinkage(val_pairs, max_val_harm=0.05)

        test_pairs = _infer(test_s)
        gains_full: list[float] = []
        gains_safe: list[float] = []
        harms_full: list[float] = []
        harms_safe: list[float] = []
        by_mode: dict[str, list[float]] = {"co-channel": [], "adjacent-channel": []}
        by_imp: dict[str, list[float]] = {"clean": [], "single": [], "multiple": []}

        for s_item, (y_c, r0, r1, i_c) in zip(test_s, test_pairs, strict=True):
            base_in = float(np.mean([compute_si_sinr(y_c, r0), compute_si_sinr(y_c, r1)]))
            raw_sep, _ = permutation_invariant_si_sinr([y_c - i_c, i_c], [r0, r1])
            s_safe, _ = shrink_rfss_waveform(
                y_c,
                i_c,
                min_rel_gain=gate_cfg["min_rel_gain"],
                min_rms_ratio=gate_cfg["min_rms_ratio"],
            )
            safe_sep, _ = permutation_invariant_si_sinr([s_safe, y_c - s_safe], [r0, r1])
            g_f = raw_sep - base_in
            g_s = safe_sep - base_in
            gains_full.append(g_f)
            gains_safe.append(g_s)
            harms_full.append(1.0 if g_f < -1e-6 else 0.0)
            harms_safe.append(1.0 if g_s < -1e-6 else 0.0)

            mode = str(s_item["meta"]["mixing_params"].get("mixing_mode", "co-channel"))
            if mode in by_mode:
                by_mode[mode].append(g_s)
            imp_modes = {str(src.get("impairment_params", {}).get("mode", "clean")) for src in s_item["meta"]["sources"]}
            imp_key = "multiple" if "multiple" in imp_modes else ("single" if "single" in imp_modes else "clean")
            by_imp[imp_key].append(g_s)

        results_by_arch[arch_name] = {
            "param_count": pa if arch_name == "archA_plain_matched6ch" else pc,
            "val_locked_gate": gate_cfg,
            "full_cancel": {
                "mean_delta_pi_si_sinr_db": round(float(np.mean(gains_full)), 5),
                "ci95_delta_db": _bootstrap_ci95(gains_full),
                "harm_rate": round(float(np.mean(harms_full)), 5),
            },
            "val_locked_safe": {
                "mean_delta_pi_si_sinr_db": round(float(np.mean(gains_safe)), 5),
                "ci95_delta_db": _bootstrap_ci95(gains_safe),
                "harm_rate": round(float(np.mean(harms_safe)), 5),
                "by_mixing_mode": {k: round(float(np.mean(v)), 5) if v else None for k, v in by_mode.items()},
                "by_impairment": {k: round(float(np.mean(v)), 5) if v else None for k, v in by_imp.items()},
            },
        }

    payload = {
        "benchmark": "3GPP_RFSS_2SRC_EXTERNAL",
        "source_citation": "arXiv:2508.12106v2",
        "seed": seed,
        "segment_len": segment_len,
        "n_train": len(train_s),
        "n_val": len(val_s),
        "n_test": len(test_s),
        "param_delta_pct": 0.0,
        "archs": results_by_arch,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="External 3GPP RFSS waveform PI-SI-SINR benchmark for Paper 6.")
    parser.add_argument("--h5-path", type=Path, default=None, help="Local HDF5 path on Colab VM.")
    parser.add_argument("--hf-repo", type=str, default=None, help="Remote HF repo e.g. Chrishao/rfss.")
    parser.add_argument("--hf-file", type=str, default="data/rfss_dataset.h5")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-stages", type=int, default=8)
    parser.add_argument("--hidden-ch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)

    payload = run_rfss_benchmark(
        h5_path=args.h5_path,
        hf_repo=args.hf_repo,
        hf_file=args.hf_file,
        out_json=args.out_json,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        n_stages=args.n_stages,
        hidden_ch=args.hidden_ch,
        lr=args.lr,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        device_str=args.device,
    )
    print(f"RFSS_EXTERNAL_OK test={payload['n_test']} out={args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

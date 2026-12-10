"""Scalable matrix-free physical-layer SOI subspace operators for Paper 6 (`ProjSep-PHY v1.2`).

Matches official MIT RFChallenge (`ab1d51b8846ea5e7969d466cd84d51136691a432`) waveform parameters
for BOTH `QPSK_RRC` (`sps=16, beta=0.5, span=8, offset=8`) and `OFDM_QPSK` (`NFFT=64, CP=16,
56 active data subcarriers`) at full `N = 40,960` frame length in O(N log N) / O(N) time and
< 5 MB RAM (eliminating the 25 GiB dense N x N matrix blocker).

Explicitly distinguishes:
- RRC matched-filter sampler `M = (H^H H)^{-1} H^H`: `||M Pi - M||_2 < 1e-14` (terminal projection
  is algebraically vacuous).
- Official CP-OFDM CP-strip FFT receiver `M_rx`: `||M_rx Pi - M_rx||_2 = 1/sqrt(2) ≈ 0.70710678`
  (terminal projection onto the 80-sample CP-included SOI subspace IS non-vacuous because it
  couples CP-only interference into the tail; whereas Moore-Penrose `M^+` satisfies `M^+ Pi = M^+`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn.functional as F


def rrc_impulse_response(num_taps: int, sps: int, beta: float = 0.5) -> np.ndarray:
    """Unit-energy Root-Raised Cosine (RRC) pulse-shaping filter (official RFChallenge beta=0.5)."""
    if num_taps % 2 == 0:
        raise ValueError("num_taps must be odd for symmetric RRC filter")
    half = num_taps // 2
    t = np.arange(-half, half + 1, dtype=np.float64) / float(sps)
    h = np.zeros_like(t)
    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - beta + 4.0 * beta / np.pi
        elif beta > 0.0 and abs(abs(4.0 * beta * ti) - 1.0) < 1e-10:
            h[idx] = (beta / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(
                np.pi * ti * (1.0 + beta)
            )
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den
    h /= np.linalg.norm(h)
    return h


def official_rrc_modulate(
    symbols: np.ndarray,
    sps: int = 16,
    beta: float = 0.5,
    span_syms: int = 8,
    offset: int = 8,
) -> np.ndarray:
    """Official MIT RFChallenge QPSK_RRC transmitter (`rfcutils/qpsk_helper_fn.py` convention).

    Upsamples symbols by `sps` with half-symbol shift `offset = sps // 2`, applies `same`-padded
    unit-energy RRC convolution, and scales by sqrt(sps) to preserve average unit sample power.
    """
    syms = np.asarray(symbols, dtype=np.complex128)
    k_syms = syms.shape[-1]
    n_samples = k_syms * sps
    taps = rrc_impulse_response(span_syms * sps + 1, sps=sps, beta=beta)
    up = np.zeros((*syms.shape[:-1], n_samples), dtype=np.complex128)
    up[..., offset::sps] = syms * np.sqrt(float(sps))
    if up.ndim == 1:
        return np.convolve(up, taps, mode="same")
    return np.stack([np.convolve(row, taps, mode="same") for row in up], axis=0)


def official_rrc_demodulate(
    waveform: np.ndarray,
    sps: int = 16,
    beta: float = 0.5,
    span_syms: int = 8,
    offset: int = 8,
) -> np.ndarray:
    """Official MIT RFChallenge QPSK_RRC linear matched-filter receiver."""
    wave = np.asarray(waveform, dtype=np.complex128)
    taps = rrc_impulse_response(span_syms * sps + 1, sps=sps, beta=beta)
    if wave.ndim == 1:
        mf = np.convolve(wave, taps[::-1], mode="same")
    else:
        mf = np.stack([np.convolve(row, taps[::-1], mode="same") for row in wave], axis=0)
    return mf[..., offset::sps] / np.sqrt(float(sps))


class BaseSubspaceOperator(ABC):
    """Common matrix-free SOI subspace interface shared by Official RRC and Official OFDM."""

    n_samples: int
    n_symbols: int

    @abstractmethod
    def synthesize(self, symbols: np.ndarray) -> np.ndarray:
        """Synthesize baseband SOI waveform [..., N] from symbols [..., K]."""

    @abstractmethod
    def matched_sample(self, waveform: np.ndarray) -> np.ndarray:
        """Apply official receiver symbol extractor [..., N] -> [..., K]."""

    @abstractmethod
    def project_in_np(self, waveform: np.ndarray) -> np.ndarray:
        """Apply exact orthogonal SOI-subspace projector Pi y."""

    def project_null_np(self, waveform: np.ndarray) -> np.ndarray:
        """Apply exact SOI-null orthogonal witness projector Pi_perp y = (I - Pi) y."""
        return np.asarray(waveform, dtype=np.complex128) - self.project_in_np(waveform)

    @abstractmethod
    def decompose_torch(self, iq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiably decompose real-imag tensor [B, 2, N] into (Pi r, Pi_perp r)."""


class OfficialRRCSubspaceOperator(BaseSubspaceOperator):
    """Matrix-free O(N log N) exact RRC pulse-subspace operator (default official MIT RFChallenge).

    Uses exact polyphase FFT diagonalization of circular RRC synthesis `H` (`sps=16, beta=0.5,
    span_syms=8, offset=8`). Scales cleanly to `N = 40,960` (`K = 2,560`) in < 1 MB RAM while
    preserving exact `||M Pi - M|| < 1e-14` and `||(I - Pi) s|| / ||s|| < 1e-14`.
    """

    def __init__(
        self,
        n_symbols: int = 2560,
        sps: int = 16,
        beta: float = 0.5,
        span_syms: int = 8,
        offset: int | None = None,
    ) -> None:
        self.n_symbols = int(n_symbols)
        self.sps = int(sps)
        self.beta = float(beta)
        self.span_syms = int(span_syms)
        self.offset = self.sps // 2 if offset is None else int(offset)
        self.n_samples = self.n_symbols * self.sps

        taps = rrc_impulse_response(self.span_syms * self.sps + 1, sps=self.sps, beta=self.beta)
        half = len(taps) // 2
        if len(taps) > self.n_samples:
            raise ValueError(
                f"Filter length {len(taps)} exceeds frame length {self.n_samples}; increase n_symbols"
            )

        # Circular first column h_0 of synthesis matrix H (centered at `offset`, scaled by sqrt(sps))
        h0 = np.zeros(self.n_samples, dtype=np.float64)
        positions = (self.offset + np.arange(-half, half + 1)) % self.n_samples
        h0[positions] += taps * np.sqrt(float(self.sps))

        # Exact N-point DFT of h0 reshaped into [sps, n_symbols] polyphase alias bins
        h_fft = np.fft.fft(h0)  # [N]
        h_poly = h_fft.reshape(self.sps, self.n_symbols)  # [S, K]
        gram_eig = np.sum(np.abs(h_poly) ** 2, axis=0)  # [K], strictly positive (S * lambda_G)
        if float(np.min(gram_eig)) <= 1e-12:
            raise ValueError("Ill-conditioned RRC Gram spectrum")

        self._h0 = h0
        self._h_poly = h_poly  # [S, K] complex128
        self._m_poly = np.conj(h_poly) / gram_eig[None, :]  # [S, K] complex128
        # Compact float32 PyTorch frequency buffers (~640 KB at N=40,960 vs 25 GiB dense!)
        self._h_poly_t = torch.from_numpy(h_poly.astype(np.complex64))
        self._m_poly_t = torch.from_numpy(self._m_poly.astype(np.complex64))

    def synthesize(self, symbols: np.ndarray) -> np.ndarray:
        """Exact O(N log N) circular synthesis s = H a."""
        syms = np.asarray(symbols, dtype=np.complex128)
        a_fft = np.fft.fft(syms, axis=-1)  # [..., K]
        s_fft = (self._h_poly * a_fft[..., None, :]).reshape(*syms.shape[:-1], self.n_samples)
        return np.fft.ifft(s_fft, axis=-1)

    def matched_sample(self, waveform: np.ndarray) -> np.ndarray:
        """Exact O(N log N) zero-forcing matched-filter sampler z = M y = (H^H H)^{-1} H^H y."""
        wave = np.asarray(waveform, dtype=np.complex128)
        y_fft = np.fft.fft(wave, axis=-1).reshape(*wave.shape[:-1], self.sps, self.n_symbols)
        a_fft = np.sum(self._m_poly * y_fft, axis=-2)  # [..., K]
        return np.fft.ifft(a_fft, axis=-1)

    def project_in_np(self, waveform: np.ndarray) -> np.ndarray:
        """Exact O(N log N) orthogonal SOI-subspace projection Pi y = H M y."""
        wave = np.asarray(waveform, dtype=np.complex128)
        y_fft = np.fft.fft(wave, axis=-1).reshape(*wave.shape[:-1], self.sps, self.n_symbols)
        a_fft = np.sum(self._m_poly * y_fft, axis=-2)  # [..., K]
        proj_fft = (self._h_poly * a_fft[..., None, :]).reshape(*wave.shape[:-1], self.n_samples)
        return np.fft.ifft(proj_fft, axis=-1)

    def decompose_torch(self, iq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable O(N log N) decomposition of [B, 2, N] -> (Pi r, Pi_perp r)."""
        bsz, ch, n_samp = iq.shape
        if ch != 2 or n_samp != self.n_samples:
            raise ValueError(f"Expected [B, 2, {self.n_samples}], got {tuple(iq.shape)}")
        z = torch.complex(iq[:, 0, :], iq[:, 1, :])  # [B, N]
        z_fft = torch.fft.fft(z, dim=-1).reshape(bsz, self.sps, self.n_symbols)
        h_poly = self._h_poly_t.to(device=z.device, dtype=z_fft.dtype)
        m_poly = self._m_poly_t.to(device=z.device, dtype=z_fft.dtype)
        a_fft = torch.sum(m_poly.unsqueeze(0) * z_fft, dim=1)  # [B, K]
        proj_fft = (h_poly.unsqueeze(0) * a_fft.unsqueeze(1)).reshape(bsz, self.n_samples)
        proj = torch.fft.ifft(proj_fft, dim=-1)
        in_sub = torch.stack([proj.real, proj.imag], dim=1).to(dtype=iq.dtype)
        null_sub = iq - in_sub
        return in_sub, null_sub


class OfficialFiniteRRCSubspaceOperator(OfficialRRCSubspaceOperator):
    """Official MIT RFChallenge finite `same`-convolution QPSK_RRC TX/RX with FFT subspace projector.

    Matches `rfcutils/qpsk_helper_fn.py` bit-for-bit on TX (`official_rrc_modulate`) and RX
    (`official_rrc_demodulate` + `matched_sample_torch`), avoiding circular wrap-around bias on the
    official RRC receiver while retaining O(N log N) orthogonal projection `Pi` inside unfolding.
    """

    def __init__(
        self,
        n_symbols: int = 2560,
        sps: int = 16,
        beta: float = 0.5,
        span_syms: int = 8,
        offset: int | None = None,
    ) -> None:
        super().__init__(
            n_symbols=n_symbols,
            sps=sps,
            beta=beta,
            span_syms=span_syms,
            offset=offset,
        )
        taps = rrc_impulse_response(self.span_syms * self.sps + 1, sps=self.sps, beta=self.beta)
        self._rrc_taps_np = taps
        self._rrc_half = len(taps) // 2
        self._rrc_taps_t = torch.from_numpy(taps.astype(np.float32)).view(1, 1, -1)

    def synthesize(self, symbols: np.ndarray) -> np.ndarray:
        """Official finite `same`-convolution RRC transmit waveform."""
        return official_rrc_modulate(
            symbols,
            sps=self.sps,
            beta=self.beta,
            span_syms=self.span_syms,
            offset=self.offset,
        )

    def matched_sample(self, waveform: np.ndarray) -> np.ndarray:
        """Official finite `same`-convolution RRC matched-filter symbol sampler."""
        return official_rrc_demodulate(
            waveform,
            sps=self.sps,
            beta=self.beta,
            span_syms=self.span_syms,
            offset=self.offset,
        )

    def matched_sample_torch(self, iq: torch.Tensor) -> torch.Tensor:
        """Differentiable finite `same`-convolution matched filter `[B, 2, N] -> [B, K, 2]`."""
        bsz, ch, n_samp = iq.shape
        if ch != 2 or n_samp != self.n_samples:
            raise ValueError(f"Expected [B, 2, {self.n_samples}], got {tuple(iq.shape)}")
        w = self._rrc_taps_t.to(device=iq.device, dtype=iq.dtype)
        flat = iq.reshape(bsz * 2, 1, n_samp)
        mf = F.conv1d(flat, w, padding=self._rrc_half).reshape(bsz, 2, n_samp)
        syms_iq = mf[:, :, self.offset :: self.sps] / np.sqrt(float(self.sps))
        return syms_iq.permute(0, 2, 1).contiguous()


class OfficialOFDMSubspaceOperator(BaseSubspaceOperator):
    """Matrix-free O(N) blockwise CP-OFDM operator matching official MIT RFChallenge `ofdm_helper_fn`.

    Official parameters: `NFFT=64`, `CP_LEN=16` (`OFDM_LEN=80`), `guard_carriers=(4, 3)`,
    `dc_null=True` -> `56` active data subcarriers per OFDM symbol (`512` OFDM symbols =>
    `N = 40,960`, `K = 28,672` QPSK symbols, `57,344` bits, using < 150 KB RAM!).

    Exposes BOTH:
    - `matched_sample` (official CP-strip + unitary FFT `M_rx`, where `||M_rx Pi - M_rx||_2 = 1/sqrt(2)`),
    - `moore_penrose_sample` (CP-combining `M^+`, where `||M^+ Pi - M^+||_2 < 1e-15`).
    """

    def __init__(
        self,
        n_ofdm_syms: int = 512,
        nfft: int = 64,
        cp_len: int = 16,
        guard_lower: int = 4,
        guard_upper: int = 3,
        dc_null: bool = True,
    ) -> None:
        self.n_ofdm_syms = int(n_ofdm_syms)
        self.nfft = int(nfft)
        self.cp_len = int(cp_len)
        self.sym_len = self.nfft + self.cp_len  # 80
        self.n_samples = self.n_ofdm_syms * self.sym_len

        # Shifted carrier indices [-nfft/2 .. nfft/2 - 1]; exclude lower/upper guards and DC (0)
        shifted_bins = np.arange(-self.nfft // 2, self.nfft // 2)
        active_mask = np.ones(self.nfft, dtype=bool)
        active_mask[:guard_lower] = False
        if guard_upper > 0:
            active_mask[-guard_upper:] = False
        if dc_null:
            active_mask[shifted_bins == 0] = False
        # Convert FFT-shifted active positions into unshifted numpy.fft indices [0 .. nfft-1]
        self.active_bins = np.fft.ifftshift(np.arange(self.nfft))[active_mask]
        self.n_active = len(self.active_bins)  # 56 for official RFChallenge
        self.n_symbols = self.n_ofdm_syms * self.n_active

        # Unitary 64-pt DFT/IDFT basis matrices
        k_idx = np.arange(self.nfft, dtype=np.float64)[:, None]
        n_idx = np.arange(self.nfft, dtype=np.float64)[None, :]
        idft = np.exp(1j * 2.0 * np.pi * (k_idx @ n_idx) / self.nfft) / np.sqrt(float(self.nfft))
        dft = idft.conj().T

        # Per-block synthesis H_blk in C^{80 x 56}: prepend last `cp_len` samples of unitary IDFT
        h_core = idft[:, self.active_bins]  # [64, 56]
        self.H_blk = np.vstack([h_core[-self.cp_len :, :], h_core])  # [80, 56]

        # Official CP-strip + FFT demodulator M_rx in C^{56 x 80}
        m_rx = np.zeros((self.n_active, self.sym_len), dtype=np.complex128)
        m_rx[:, self.cp_len :] = dft[self.active_bins, :]
        self.M_rx_blk = m_rx  # [56, 80], exact left inverse M_rx_blk @ H_blk == I_56

        # Exact Moore-Penrose pseudoinverse M^+ and 80x80 orthogonal projector Pi_blk
        gram = self.H_blk.conj().T @ self.H_blk  # [56, 56]
        self.M_pinv_blk = np.linalg.solve(gram, self.H_blk.conj().T)  # [56, 80]
        self.Pi_blk = self.H_blk @ self.M_pinv_blk  # [80, 80]
        self.Pi_perp_blk = np.eye(self.sym_len, dtype=np.complex128) - self.Pi_blk

        # Compact float32 PyTorch complex block projector (80x80 = ~51 KB!)
        self._pi_blk_t = torch.from_numpy(self.Pi_blk.astype(np.complex64))

    def synthesize(self, symbols: np.ndarray) -> np.ndarray:
        syms = np.asarray(symbols, dtype=np.complex128)
        lead = syms.shape[:-1]
        blocks = syms.reshape(*lead, self.n_ofdm_syms, self.n_active)
        waves = blocks @ self.H_blk.T  # [..., n_ofdm_syms, 80]
        return waves.reshape(*lead, self.n_samples)

    def matched_sample(self, waveform: np.ndarray) -> np.ndarray:
        """Official RFChallenge CP-strip + unitary FFT symbol demodulator `M_rx`."""
        wave = np.asarray(waveform, dtype=np.complex128)
        lead = wave.shape[:-1]
        blocks = wave.reshape(*lead, self.n_ofdm_syms, self.sym_len)
        syms = blocks @ self.M_rx_blk.T
        return syms.reshape(*lead, self.n_symbols)

    def moore_penrose_sample(self, waveform: np.ndarray) -> np.ndarray:
        """CP-combining Moore-Penrose symbol extractor `M^+` (satisfies `M^+ Pi = M^+`)."""
        wave = np.asarray(waveform, dtype=np.complex128)
        lead = wave.shape[:-1]
        blocks = wave.reshape(*lead, self.n_ofdm_syms, self.sym_len)
        syms = blocks @ self.M_pinv_blk.T
        return syms.reshape(*lead, self.n_symbols)

    def project_in_np(self, waveform: np.ndarray) -> np.ndarray:
        wave = np.asarray(waveform, dtype=np.complex128)
        lead = wave.shape[:-1]
        blocks = wave.reshape(*lead, self.n_ofdm_syms, self.sym_len)
        proj = blocks @ self.Pi_blk.T
        return proj.reshape(*lead, self.n_samples)

    def decompose_torch(self, iq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable O(N) blockwise decomposition of [B, 2, N] -> (Pi r, Pi_perp r)."""
        bsz, ch, n_samp = iq.shape
        if ch != 2 or n_samp != self.n_samples:
            raise ValueError(f"Expected [B, 2, {self.n_samples}], got {tuple(iq.shape)}")
        z = torch.complex(iq[:, 0, :], iq[:, 1, :]).reshape(bsz, self.n_ofdm_syms, self.sym_len)
        pi_t = self._pi_blk_t.to(device=z.device, dtype=z.dtype)
        proj = torch.matmul(z, pi_t.T).reshape(bsz, self.n_samples)
        in_sub = torch.stack([proj.real, proj.imag], dim=1).to(dtype=iq.dtype)
        null_sub = iq - in_sub
        return in_sub, null_sub


# Backward-compatible alias pointing to the scalable official RRC operator
RRCSubspaceOperator = OfficialRRCSubspaceOperator


def measure_rrc_mismatch_leakage(
    op: OfficialRRCSubspaceOperator,
    symbols: np.ndarray,
    timing_offset_samples: int = 1,
    cfo_cycles_per_symbol: float = 0.10,
) -> dict[str, float]:
    """Audit SOI-null leakage boundary under exact alignment, timing shift, and uncompensated CFO."""
    s_aligned = op.synthesize(symbols)
    norm_s = float(np.linalg.norm(s_aligned))
    aligned_leak = float(np.linalg.norm(op.project_null_np(s_aligned)) / norm_s)

    s_timing = np.roll(s_aligned, timing_offset_samples)
    timing_leak = float(np.linalg.norm(op.project_null_np(s_timing)) / np.linalg.norm(s_timing))

    n_axis = np.arange(op.n_samples, dtype=np.float64)
    cfo_rot = np.exp(1j * 2.0 * np.pi * (cfo_cycles_per_symbol / op.sps) * n_axis)
    s_cfo = s_aligned * cfo_rot
    cfo_leak = float(np.linalg.norm(op.project_null_np(s_cfo)) / np.linalg.norm(s_cfo))
    return {
        "aligned_leakage": aligned_leak,
        "timing_plus_1_sample_leakage": timing_leak,
        "cfo_0p10_cyc_per_sym_leakage": cfo_leak,
    }


def mixture_consistent_split(
    y: torch.Tensor,
    s_tilde: torch.Tensor,
    i_tilde: torch.Tensor,
    alpha: float | torch.Tensor = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enforce exact additive conservation s_hat + i_hat == y."""
    residual = y - s_tilde - i_tilde
    s_hat = s_tilde + alpha * residual
    i_hat = i_tilde + (1.0 - alpha) * residual
    return s_hat, i_hat


def qpsk_bit1_logits(
    symbols: torch.Tensor,
    noise_var: float = 0.5,
    constellation_amp: float = 1.0 / np.sqrt(2.0),
) -> torch.Tensor:
    """Exact differentiable bit-1 log-odds `log P(b=1|z) / P(b=0|z)` for `BCEWithLogitsLoss`.

    Strictly aligned with `qpsk_symbols_to_bits`:
    - `bit0 = 1` iff `Re(z) < 0`  (`+amp -> bit 0`, `-amp -> bit 1`)
    - `bit1 = 1` iff `Im(z) < 0`  (`+amp -> bit 0`, `-amp -> bit 1`)

    For complex AWGN variance `N0 = noise_var` (per-real-dim variance `N0 / 2`):
    `logit(b=1 | z) = -(4 * amp / N0) * component`, so positive logit <=> `P(b=1) > 0.5`.
    Input `symbols` has shape `[..., 2]` storing `(Re, Im)`. Returns `[..., 2]` logits.
    """
    scale = (4.0 * constellation_amp) / max(noise_var, 1e-6)
    return -scale * symbols


# Alias preserving API compatibility while fixing the Gate 2 8/8 inverted-sign BCE bug
qpsk_soft_llr = qpsk_bit1_logits

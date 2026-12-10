"""Real MIT RFChallenge HDF5 loader & exact-SIR mixture synthesizer for Paper 6 (`v1.2`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import h5py  # type: ignore[import-not-found]
import numpy as np
import torch

from projsep_phy.shrinkage_gates import qpsk_bits_to_symbols
from projsep_phy.subspace_ops import BaseSubspaceOperator

FAMILIES = ("CommSignal2", "CommSignal3", "CommSignal5G1", "EMISignal1")


def sync_rfchallenge_gcs_to_local(data_root: Path, gcs_root: str | None) -> None:
    """Sync extracted MIT RFChallenge HDF5s & frozen split manifest from GCS if not cached."""
    if not gcs_root:
        return
    import gcsfs  # type: ignore[import-not-found]
    from google.oauth2.credentials import Credentials  # type: ignore[import-not-found]

    token_file = os.environ.get("PAPER_GCS_TOKEN_FILE", "").strip()
    kwargs: dict[str, object] = {"skip_instance_cache": True}
    if token_file and Path(token_file).is_file():
        tok = Path(token_file).read_text(encoding="utf-8").strip()
        if tok:
            kwargs["token"] = Credentials(token=tok)
    fs = gcsfs.GCSFileSystem(**kwargs)

    data_root.mkdir(parents=True, exist_ok=True)
    manifest_local = data_root / "rfchallenge_recording_split_manifest.json"
    manifest_remote = f"{gcs_root.rstrip('/')}/rfchallenge_recording_split_manifest.json"
    if not manifest_local.exists() and fs.exists(manifest_remote):
        fs.get(manifest_remote, str(manifest_local))

    manifest = json.loads(manifest_local.read_text(encoding="utf-8"))
    for fam_info in manifest["families"].values():
        for rel_key in ("trainval_h5_rel", "test_h5_rel"):
            rel_path = str(fam_info[rel_key])
            local_h5 = data_root / rel_path
            if not local_h5.exists():
                local_h5.parent.mkdir(parents=True, exist_ok=True)
                remote_h5 = f"{gcs_root.rstrip('/')}/extracted/{rel_path}"
                print(f"[GCS] Downloading {remote_h5} -> {local_h5}", flush=True)
                fs.get(remote_h5, str(local_h5))


class RFChallengeRecordingPool:
    """Thread/step-safe in-memory recording pool strictly honoring split isolation invariants."""

    def __init__(self, data_root: Path, manifest_path: Path) -> None:
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not self.manifest.get("zero_overlap_verified"):
            raise AssertionError("rfchallenge_recording_split_manifest.json failed zero_overlap check")
        self.data_root = data_root
        self.slice_len = int(self.manifest["slice_length_samples"])
        self.arrays: dict[tuple[str, str], np.ndarray] = {}

        for fam, info in self.manifest["families"].items():
            tv_p = data_root / str(info["trainval_h5_rel"])
            te_p = data_root / str(info["test_h5_rel"])
            if not tv_p.is_file() or not te_p.is_file():
                raise FileNotFoundError(f"Missing HDF5 for {fam}: {tv_p} / {te_p}")
            with h5py.File(tv_p, "r") as f_tv, h5py.File(te_p, "r") as f_te:
                ds_tv = np.asarray(f_tv["dataset"], dtype=np.complex64)
                ds_te = np.asarray(f_te["dataset"], dtype=np.complex64)
            tr_idx = [int(i) for i in info["train_indices"]]
            va_idx = [int(i) for i in info["val_indices"]]
            te_idx = [int(i) for i in info["test_indices"]]
            assert set(tr_idx).isdisjoint(set(va_idx)), f"Overlap in {fam} train/val!"
            self.arrays[(fam, "train")] = ds_tv[tr_idx]
            self.arrays[(fam, "val")] = ds_tv[va_idx]
            self.arrays[(fam, "test")] = ds_te[te_idx]

    def sample_clean_crops(
        self,
        families: list[str] | tuple[str, ...],
        split: str,
        batch_size: int,
        rng: np.random.Generator,
        *,
        return_meta: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[dict[str, object]]]:
        """Sample `batch_size` random slices of length `slice_len`, normalized to EXACT unit power."""
        crops = np.empty((batch_size, self.slice_len), dtype=np.complex128)
        metas: list[dict[str, object]] = []
        for b in range(batch_size):
            fam = str(families[int(rng.integers(0, len(families)))])
            pool = self.arrays[(fam, split)]
            r_idx = int(rng.integers(0, pool.shape[0]))
            rec_len = pool.shape[1]
            start = 0 if rec_len == self.slice_len else int(rng.integers(0, rec_len - self.slice_len + 1))
            seg = np.asarray(pool[r_idx, start : start + self.slice_len], dtype=np.complex128)
            pow_seg = float(np.mean(np.abs(seg) ** 2))
            crops[b] = seg / np.sqrt(max(pow_seg, 1e-12))
            metas.append({"family": fam, "recording_idx": r_idx, "crop_start": start})
        return (crops, metas) if return_meta else crops


def synthesize_exact_sir_batch(
    pool: RFChallengeRecordingPool,
    op: BaseSubspaceOperator,
    families: list[str] | tuple[str, ...],
    split: str,
    batch_size: int,
    sir_values: list[float | None] | float | None,
    snr_db: float,
    rng: np.random.Generator,
    *,
    return_meta: bool = False,
) -> tuple[object, ...]:
    """Generate `(y_t, s_t, syms_np, bits_np[, meta])` with exact unit-normalized crop SIR."""
    bits = rng.integers(0, 2, size=(batch_size, op.n_symbols * 2))
    syms = np.stack([qpsk_bits_to_symbols(b) for b in bits], axis=0)
    s_c = op.synthesize(syms)
    s_pow = np.mean(np.abs(s_c) ** 2, axis=-1, keepdims=True)
    sampled = pool.sample_clean_crops(families, split, batch_size, rng, return_meta=True)
    i_unit, crop_metas = sampled  # type: ignore[misc]

    y_c = s_c.copy()
    phases = np.exp(1j * 2.0 * np.pi * rng.uniform(0.0, 1.0, size=(batch_size, 1)))
    if not isinstance(sir_values, list):
        sir_list = [sir_values] * batch_size
    else:
        sir_list = [sir_values[int(rng.integers(0, len(sir_values)))] for _ in range(batch_size)]

    batch_meta: list[dict[str, object]] = []
    for b, sir_db in enumerate(sir_list):
        if sir_db is not None:
            gain = np.sqrt(float(s_pow[b, 0]) * (10.0 ** (-float(sir_db) / 10.0)))
            y_c[b] = y_c[b] + gain * phases[b, 0] * i_unit[b]
        batch_meta.append(
            {
                "frame_idx": b,
                **crop_metas[b],
                "sir_db": float(sir_db) if sir_db is not None else None,
            }
        )

    n_std = np.sqrt(s_pow * (10.0 ** (-snr_db / 10.0)))
    noise = (
        rng.standard_normal((batch_size, op.n_samples))
        + 1j * rng.standard_normal((batch_size, op.n_samples))
    ) * (n_std / np.sqrt(2.0))
    y_c = y_c + noise

    y_t = torch.from_numpy(np.stack([y_c.real, y_c.imag], axis=1).astype(np.float32))
    s_t = torch.from_numpy(np.stack([s_c.real, s_c.imag], axis=1).astype(np.float32))
    if return_meta:
        return y_t, s_t, syms, bits, batch_meta
    return y_t, s_t, syms, bits

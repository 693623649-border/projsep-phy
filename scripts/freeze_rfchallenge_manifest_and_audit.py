#!/usr/bin/env python3
"""Freeze real MIT RFChallenge recording-disjoint splits & run real 4-family N=40,960 physics audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import h5py  # type: ignore[import-not-found]
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projsep_phy.shrinkage_gates import qpsk_ber, qpsk_bits_to_symbols
from projsep_phy.subspace_ops import (
    OfficialOFDMSubspaceOperator,
    OfficialRRCSubspaceOperator,
)
from projsep_phy.unfolding_net import ProjSepUnfoldingNet

FAMILIES = ("CommSignal2", "CommSignal3", "CommSignal5G1", "EMISignal1")
SOI_SEEDS = {"train": 10001, "val": 20001, "test_id": 30001, "test_loio": 40001}
SIG_LEN = 40960


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _row_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze recording-disjoint RFChallenge manifest & audit real 4-family frames."
    )
    parser.add_argument("--extracted-root", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--out-audit", type=Path, required=True)
    parser.add_argument("--gcs-manifest-uri", default=None)
    parser.add_argument("--frames-per-family-audit", type=int, default=8)
    args = parser.parse_args()

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit.parent.mkdir(parents=True, exist_ok=True)

    dataset_root = args.extracted_root / "dataset"
    if not dataset_root.is_dir():
        dataset_root = args.extracted_root

    rng = np.random.default_rng(20261205)
    families_manifest: dict[str, object] = {}
    audit_families: dict[str, object] = {}

    rrc_op = OfficialRRCSubspaceOperator(n_symbols=2560, sps=16, beta=0.5, span_syms=8, offset=8)
    ofdm_op = OfficialOFDMSubspaceOperator(
        n_ofdm_syms=512, nfft=64, cp_len=16, guard_lower=4, guard_upper=3, dc_null=True
    )
    torch.manual_seed(42)
    unfold_rrc = ProjSepUnfoldingNet(rrc_op, n_stages=3, hidden_ch=16).eval()

    total_cross_split_dups = 0

    for fam in FAMILIES:
        trainval_rel = f"dataset/interferenceset_frame/{fam}_raw_data.h5"
        test_rel = f"dataset/testset1_frame/{fam}_test1_raw_data.h5"
        tv_path = args.extracted_root / trainval_rel
        te_path = args.extracted_root / test_rel
        assert tv_path.is_file() and te_path.is_file(), f"Missing HDF5 for {fam}"

        with h5py.File(tv_path, "r") as f_tv, h5py.File(te_path, "r") as f_te:
            ds_tv = f_tv["dataset"]
            ds_te = f_te["dataset"]
            n_tv, len_tv = int(ds_tv.shape[0]), int(ds_tv.shape[1])
            n_te, len_te = int(ds_te.shape[0]), int(ds_te.shape[1])
            assert len_tv >= SIG_LEN and len_te >= SIG_LEN

            perm = rng.permutation(n_tv).tolist()
            n_train = max(1, round(0.75 * n_tv))
            train_idx = sorted(perm[:n_train])
            val_idx = sorted(perm[n_train:])
            test_idx = list(range(n_te))
            assert set(train_idx).isdisjoint(set(val_idx))

            # Hash every recording row across train, val, and held-out testset1_frame
            train_hashes = {_row_sha256(ds_tv[i]) for i in train_idx}
            val_hashes = {_row_sha256(ds_tv[i]) for i in val_idx}
            test_hashes = {_row_sha256(ds_te[i]) for i in test_idx}
            dup_tv = len(train_hashes & val_hashes)
            dup_tte = len(train_hashes & test_hashes)
            dup_vte = len(val_hashes & test_hashes)
            total_cross_split_dups += dup_tv + dup_tte + dup_vte
            assert dup_tv == 0 and dup_tte == 0 and dup_vte == 0, (
                f"Duplicate recordings across splits for {fam}: tv={dup_tv} tte={dup_tte} vte={dup_vte}"
            )

            families_manifest[fam] = {
                "trainval_h5_rel": trainval_rel,
                "trainval_h5_bytes": tv_path.stat().st_size,
                "trainval_h5_sha256": _sha256_file(tv_path),
                "trainval_shape": [n_tv, len_tv],
                "dtype": str(ds_tv.dtype),
                "train_indices": train_idx,
                "val_indices": val_idx,
                "test_h5_rel": test_rel,
                "test_h5_bytes": te_path.stat().st_size,
                "test_h5_sha256": _sha256_file(te_path),
                "test_shape": [n_te, len_te],
                "test_indices": test_idx,
                "cross_split_duplicate_recordings": 0,
            }

            # Real 4-family N=40,960 SOI-null energy & raw BER audit on held-out testset1 frames
            k_audit = min(args.frames_per_family_audit, n_te)
            rrc_null_norm_ratios: list[float] = []
            ofdm_null_norm_ratios: list[float] = []
            rrc_null_energy_fracs: list[float] = []
            ofdm_null_energy_fracs: list[float] = []
            raw_crop_powers: list[float] = []
            sir_raw_ber_rrc: dict[str, list[float]] = {k: [] for k in ("-6dB", "0dB", "+6dB", "+inf")}
            sir_raw_ber_ofdm: dict[str, list[float]] = {k: [] for k in ("-6dB", "0dB", "+6dB", "+inf")}
            cons_errs: list[float] = []

            for f_i in range(k_audit):
                row = np.asarray(ds_te[f_i], dtype=np.complex128)
                start = 0 if len(row) == SIG_LEN else int(rng.integers(0, len(row) - SIG_LEN + 1))
                i_raw = row[start : start + SIG_LEN]
                raw_pow = float(np.mean(np.abs(i_raw) ** 2))
                raw_crop_powers.append(raw_pow)
                i_unit = i_raw / np.sqrt(max(raw_pow, 1e-12))
                i_norm = float(np.linalg.norm(i_unit))

                rrc_nr = float(np.linalg.norm(rrc_op.project_null_np(i_unit)) / i_norm)
                ofdm_nr = float(np.linalg.norm(ofdm_op.project_null_np(i_unit)) / i_norm)
                rrc_null_norm_ratios.append(rrc_nr)
                ofdm_null_norm_ratios.append(ofdm_nr)
                rrc_null_energy_fracs.append(rrc_nr * rrc_nr)
                ofdm_null_energy_fracs.append(ofdm_nr * ofdm_nr)

                bits_rrc = rng.integers(0, 2, size=rrc_op.n_symbols * 2)
                syms_rrc = qpsk_bits_to_symbols(bits_rrc)
                s_rrc = rrc_op.synthesize(syms_rrc)
                s_pow_rrc = float(np.mean(np.abs(s_rrc) ** 2))

                bits_ofdm = rng.integers(0, 2, size=ofdm_op.n_symbols * 2)
                syms_ofdm = qpsk_bits_to_symbols(bits_ofdm)
                s_ofdm = ofdm_op.synthesize(syms_ofdm)
                s_pow_ofdm = float(np.mean(np.abs(s_ofdm) ** 2))

                # Mixture conservation verification on real RFChallenge interferer + SOI
                if f_i == 0:
                    y0 = s_rrc + i_unit
                    y0_t = torch.from_numpy(np.stack([y0.real, y0.imag], axis=0)[None].astype(np.float32))
                    with torch.no_grad():
                        sh, ih = unfold_rrc(y0_t)
                    cons_errs.append(float((sh + ih - y0_t).abs().max().item()))

                for label, sir_val in (("-6dB", -6.0), ("0dB", 0.0), ("+6dB", 6.0), ("+inf", None)):
                    if sir_val is None:
                        mix_rrc = s_rrc
                        mix_ofdm = s_ofdm
                    else:
                        gain_rrc = np.sqrt(s_pow_rrc * (10.0 ** (-sir_val / 10.0)))
                        gain_ofdm = np.sqrt(s_pow_ofdm * (10.0 ** (-sir_val / 10.0)))
                        mix_rrc = s_rrc + gain_rrc * i_unit
                        mix_ofdm = s_ofdm + gain_ofdm * i_unit
                    sir_raw_ber_rrc[label].append(qpsk_ber(rrc_op.matched_sample(mix_rrc), syms_rrc))
                    sir_raw_ber_ofdm[label].append(qpsk_ber(ofdm_op.matched_sample(mix_ofdm), syms_ofdm))

            audit_families[fam] = {
                "audited_test_frames": k_audit,
                "slice_len": SIG_LEN,
                "crop_mean_power_min_max": [
                    round(min(raw_crop_powers), 6),
                    round(max(raw_crop_powers), 6),
                ],
                "qpsk_rrc_null_norm_ratio_mean": round(float(np.mean(rrc_null_norm_ratios)), 4),
                "qpsk_rrc_null_energy_fraction_mean": round(float(np.mean(rrc_null_energy_fracs)), 4),
                "qpsk_rrc_null_norm_ratio_min_max": [
                    round(min(rrc_null_norm_ratios), 4),
                    round(max(rrc_null_norm_ratios), 4),
                ],
                "ofdm_qpsk_null_norm_ratio_mean": round(float(np.mean(ofdm_null_norm_ratios)), 4),
                "ofdm_qpsk_null_energy_fraction_mean": round(float(np.mean(ofdm_null_energy_fracs)), 4),
                "ofdm_qpsk_null_norm_ratio_min_max": [
                    round(min(ofdm_null_norm_ratios), 4),
                    round(max(ofdm_null_norm_ratios), 4),
                ],
                "unfolding_mixture_conservation_linf": max(cons_errs) if cons_errs else None,
                "raw_matched_filter_ber_qpsk_rrc": {
                    k: round(float(np.mean(v)), 5) for k, v in sir_raw_ber_rrc.items()
                },
                "raw_matched_filter_ber_ofdm_qpsk": {
                    k: round(float(np.mean(v)), 5) for k, v in sir_raw_ber_ofdm.items()
                },
            }

    manifest = {
        "manifest_version": "rfchallenge_recording_split_v1",
        "source_commit": "ab1d51b8846ea5e7969d466cd84d51136691a432",
        "dataset_zip_bytes": 1482153084,
        "dataset_zip_sha256": "5df297f57ef1eff2b5d76173932e8136087b43ab1875425c298b7975922e7ce3",
        "slice_length_samples": SIG_LEN,
        "split_policy": (
            "interferenceset_frame recordings are split 75% train / 25% val by strictly disjoint row index "
            "(permutation seed 20261205); competition testset1_frame (50 independent recordings per family) "
            "serves strictly as held-out ID test and per-family LOIO test. Zero row-level waveform overlap "
            "verified by exact SHA-256 across all splits."
        ),
        "zero_overlap_verified": True,
        "cross_split_duplicate_recordings_total": total_cross_split_dups,
        "soi_generator_seeds": SOI_SEEDS,
        "loio_folds": {
            f"loio_{fam}": {
                "heldout_test_family": fam,
                "train_val_families": [f for f in FAMILIES if f != fam],
            }
            for fam in FAMILIES
        },
        "families": families_manifest,
    }
    args.out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.gcs_manifest_uri:
        subprocess.run(
            ["gcloud", "storage", "cp", str(args.out_manifest), args.gcs_manifest_uri],
            check=True,
        )

    audit_report = {
        "audit_type": "REAL_MIT_RFCHALLENGE_ISOLATED_TESTFRAME_CPU_AUDIT_N40960",
        "manifest_zero_overlap_verified": True,
        "slice_length_samples": SIG_LEN,
        "frames_per_family": args.frames_per_family_audit,
        "families": audit_families,
    }
    args.out_audit.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit_report, indent=2))


if __name__ == "__main__":
    main()

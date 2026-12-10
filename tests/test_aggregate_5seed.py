"""Unit & contract tests for Paper 6 `aggregate_5seed_v14.py`."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path

import pytest

_AGG_PATH = Path(__file__).resolve().parent.parent / "scripts" / "aggregate_5seed_v14.py"
_SPEC = importlib.util.spec_from_file_location("aggregate_5seed_v14", _AGG_PATH)
assert _SPEC is not None and _SPEC.loader is not None
agg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(agg)

_REAL_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _make_synthetic_seed_payload(seed: int, offset: float = 0.0, *, inf_harm: float = 0.0, identical: bool = True) -> dict:
    splits_by_wf: dict[str, dict] = {}
    for wf in agg.WAVEFORMS:
        splits_by_wf[wf] = {}
        for fam in agg.HELDOUT_FAMILIES:
            archs = {}
            for ak_idx, ak in enumerate(agg.ARCH_KEYS):
                base_ber = 0.12 - 0.01 * ak_idx + offset
                overall = {}
                by_sir = {}
                for pk in agg.REPORT_POLICIES:
                    overall[pk] = {
                        "mean_payload_ber": round(base_ber, 6),
                        "mean_payload_harm_rate": round(0.05 + 0.01 * ak_idx + offset, 6),
                    }
                for sir_idx, sir in enumerate(agg.SIR_KEYS):
                    by_sir[sir] = {}
                    for pk in agg.REPORT_POLICIES:
                        is_clean = sir == "inf_clean"
                        by_sir[sir][pk] = {
                            "mean_payload_ber": 0.0 if is_clean else round(base_ber + 0.001 * sir_idx, 6),
                            "payload_harm_rate": inf_harm if is_clean else round(0.04 + offset, 6),
                            "payload_tie_rate": 1.0 if is_clean else 0.90,
                            "mean_gamma": 0.0 if is_clean else 0.75,
                            "spectral_efficiency_factor": 0.9375 if "pilot_" in pk else 1.0,
                        }
                archs[ak] = {
                    "param_count": 115728,
                    "eval": {
                        "mean_cuda_latency_ms_per_frame": 1.1 + offset,
                        "mean_si_sdr_db_finite_sir": 1.5 + offset,
                        "overall_mean_across_sir": overall,
                        "by_sir": by_sir,
                    },
                }
            paired = {}
            for dk in agg.PAIRED_DELTA_KEYS:
                d_val = -0.008 + offset
                paired[dk] = {
                    "ber_delta_mean": d_val,
                    "ber_delta_rec_cluster_ci95": [d_val - 0.001, d_val + 0.001],
                    "harm_rate_delta_mean": -0.10 + offset,
                    "harm_rate_delta_rec_cluster_ci95": [-0.15 + offset, -0.05 + offset],
                }
            splits_by_wf[wf][fam] = {
                "paired_training_batches_identical": identical,
                "archs": archs,
                "paired_comparisons": paired,
            }
    return {
        "runner_version": "v1.4",
        "seed": seed,
        "n_stages": 8,
        "hidden_ch": 64,
        "results": splits_by_wf,
    }


def test_synthetic_2seed_aggregation_and_outputs(tmp_path: Path) -> None:
    p42 = tmp_path / "v14_colab_pilot_both_all_pilot_splits_seed42.json"
    p43 = tmp_path / "v14_colab_pilot_both_all_pilot_splits_seed43.json"
    p42.write_text(json.dumps(_make_synthetic_seed_payload(42, offset=0.0)), encoding="utf-8")
    p43.write_text(json.dumps(_make_synthetic_seed_payload(43, offset=0.004)), encoding="utf-8")

    out_json = tmp_path / "agg.json"
    out_csv = tmp_path / "agg.csv"
    out_tex = tmp_path / "agg.tex"
    rc = agg.main(
        [
            "--results-dir",
            str(tmp_path),
            "--seeds",
            "42,43",
            "--out-json",
            str(out_json),
            "--out-csv",
            str(out_csv),
            "--out-tex",
            str(out_tex),
        ]
    )
    assert rc == 0
    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["seeds"] == [42, 43]
    assert summary["n_seeds"] == 2
    assert len(summary["splits"]) == 10

    sp = summary["splits"]["OFDM_QPSK/none_id"]
    ac_pol = sp["archs"]["archC_projsep_unfolding"]["policies"]["blind_evm_efloor_val_locked"]
    # Arch-C has ak_idx=2 -> 0.100 and 0.104 -> mean 0.102, ddof=1 std = sqrt((( -0.002)^2 + (0.002)^2)/1) = 0.002*sqrt(2)
    assert math.isclose(ac_pol["mean_payload_ber"]["mean"], 0.102, abs_tol=1e-8)
    assert math.isclose(ac_pol["mean_payload_ber"]["std"], 0.002 * math.sqrt(2.0), abs_tol=1e-8)
    assert math.isclose(ac_pol["mean_payload_harm_rate"]["mean"], 0.072, abs_tol=1e-8)

    sir_0 = sp["archs"]["archC_projsep_unfolding"]["by_sir"]["blind_evm_efloor_val_locked"]["-30dB"]
    assert math.isclose(sir_0["mean_payload_ber"]["mean"], 0.102, abs_tol=1e-8)

    delta = sp["paired_deltas"]["archC_minus_archA_blind_efloor_val"]
    assert delta["n_seeds_ci_neg"] == 2
    assert math.isclose(delta["ber_delta_mean"]["mean"], -0.006, abs_tol=1e-8)

    with out_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 10
    tex = out_tex.read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"OFDM\_QPSK" in tex


def test_contract_validation_failures(tmp_path: Path) -> None:
    bad_harm = _make_synthetic_seed_payload(42, inf_harm=0.01)
    p = tmp_path / "seed42.json"
    p.write_text(json.dumps(bad_harm), encoding="utf-8")
    with pytest.raises(ValueError, match="inf_clean"):
        agg.load_and_validate_seed_result(p, expected_seed=42)

    bad_params = _make_synthetic_seed_payload(42)
    bad_params["results"]["OFDM_QPSK"]["none_id"]["archs"]["archA_plain_matched6ch"]["param_count"] = 999
    p.write_text(json.dumps(bad_params), encoding="utf-8")
    with pytest.raises(ValueError, match="param_count=115728"):
        agg.load_and_validate_seed_result(p, expected_seed=42)

    bad_batch = _make_synthetic_seed_payload(42, identical=False)
    p.write_text(json.dumps(bad_batch), encoding="utf-8")
    with pytest.raises(ValueError, match="paired_training_batches_identical"):
        agg.load_and_validate_seed_result(p, expected_seed=42)


def test_real_seed42_seed43_exact_consistency(tmp_path: Path) -> None:
    p42 = _REAL_RESULTS_DIR / "v14_colab_pilot_both_all_pilot_splits_seed42.json"
    p43 = _REAL_RESULTS_DIR / "v14_colab_pilot_both_all_pilot_splits_seed43.json"
    if not (p42.is_file() and p43.is_file()):
        pytest.skip("Real seed42/seed43 files not present")

    d42 = agg.load_and_validate_seed_result(p42, expected_seed=42)
    d43 = agg.load_and_validate_seed_result(p43, expected_seed=43)
    summary = agg.aggregate_seed_results({42: d42, 43: d43})

    for wf in agg.WAVEFORMS:
        for fam in agg.HELDOUT_FAMILIES:
            sp_agg = summary["splits"][f"{wf}/{fam}"]
            raw42 = d42["results"][wf][fam]
            raw43 = d43["results"][wf][fam]
            for pk in agg.CO_PRIMARY_POLICIES:
                b42 = raw42["archs"]["archC_projsep_unfolding"]["eval"]["overall_mean_across_sir"][pk]["mean_payload_ber"]
                b43 = raw43["archs"]["archC_projsep_unfolding"]["eval"]["overall_mean_across_sir"][pk]["mean_payload_ber"]
                expected_mean = 0.5 * (b42 + b43)
                got_mean = sp_agg["archs"]["archC_projsep_unfolding"]["policies"][pk]["mean_payload_ber"]["mean"]
                assert abs(got_mean - expected_mean) <= 1e-8
            dkey = "archC_minus_archA_pilot_dual_val"
            ci_neg_expected = int(raw42["paired_comparisons"][dkey]["ber_delta_rec_cluster_ci95"][1] < 0.0) + int(
                raw43["paired_comparisons"][dkey]["ber_delta_rec_cluster_ci95"][1] < 0.0
            )
            assert sp_agg["paired_deltas"][dkey]["n_seeds_ci_neg"] == ci_neg_expected

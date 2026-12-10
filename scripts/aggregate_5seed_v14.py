#!/usr/bin/env python3
"""Read-only multi-seed aggregator for Paper 6 (ProjSep-PHY v1.4) PREREG validation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

WAVEFORMS: tuple[str, ...] = ("OFDM_QPSK", "QPSK_RRC")
HELDOUT_FAMILIES: tuple[str, ...] = (
    "none_id",
    "CommSignal2",
    "CommSignal3",
    "CommSignal5G1",
    "EMISignal1",
)
ARCH_KEYS: tuple[str, ...] = (
    "archA_plain_matched6ch",
    "archB_plain_terminal_proj_tied",
    "archC_projsep_unfolding",
)
REPORT_POLICIES: tuple[str, ...] = (
    "raw_bypass",
    "full_cancel",
    "blind_evm_hard_switch",
    "blind_evm_efloor_m0.15_r0.85",
    "blind_evm_efloor_val_locked",
    "pilot_dual_val_locked",
)
CO_PRIMARY_POLICIES: tuple[str, ...] = (
    "blind_evm_efloor_val_locked",
    "pilot_dual_val_locked",
)
PAIRED_DELTA_KEYS: tuple[str, ...] = (
    "archC_minus_archA_blind_efloor_val",
    "archC_minus_archA_pilot_dual_val",
    "archC_blind_efloor_val_minus_raw",
    "archC_pilot_dual_val_minus_raw",
    "archC_blind_efloor_val_minus_full_cancel",
    "archC_blind_efloor_val_minus_hard_switch",
)
SIR_KEYS: tuple[str, ...] = (
    "-30dB",
    "-24dB",
    "-18dB",
    "-12dB",
    "-6dB",
    "+0dB",
    "+3dB",
    "+6dB",
    "+9dB",
    "+12dB",
    "+15dB",
    "inf_clean",
)
EXPECTED_PARAM_COUNT = 115728


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("Cannot compute summary statistics over an empty list.")
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(mean, 8),
        "std": round(math.sqrt(var), 8),
        "min": round(min(values), 8),
        "max": round(max(values), 8),
        "values": [round(x, 8) for x in values],
    }


def load_and_validate_seed_result(path: Path, expected_seed: int | None = None) -> dict[str, Any]:
    """Load one v1.4 per-seed JSON summary and enforce all PREREG contracts."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing seed result file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("runner_version") != "v1.4":
        raise ValueError(f"{path}: expected runner_version='v1.4', got {data.get('runner_version')!r}")
    if expected_seed is not None and int(data.get("seed", -1)) != expected_seed:
        raise ValueError(f"{path}: expected seed={expected_seed}, got {data.get('seed')!r}")
    if int(data.get("n_stages", 0)) != 8 or int(data.get("hidden_ch", 0)) != 64:
        raise ValueError(
            f"{path}: expected 8 stages / 64 hidden_ch, got {data.get('n_stages')}/{data.get('hidden_ch')}"
        )

    results = data.get("results")
    if not isinstance(results, dict):
        raise TypeError(f"{path}: 'results' must be a mapping")

    for wf in WAVEFORMS:
        wf_map = results.get(wf)
        if not isinstance(wf_map, dict):
            raise TypeError(f"{path}: waveform {wf!r} must be a mapping")
        for fam in HELDOUT_FAMILIES:
            sp = wf_map.get(fam)
            if not isinstance(sp, dict):
                raise TypeError(f"{path}: split ({wf}, {fam}) must be a mapping")
            if sp.get("paired_training_batches_identical") is not True:
                raise ValueError(f"{path} ({wf}/{fam}): paired_training_batches_identical must be True")
            archs = sp.get("archs", {})
            for ak in ("archA_plain_matched6ch", "archC_projsep_unfolding"):
                if ak not in archs:
                    raise ValueError(f"{path} ({wf}/{fam}): missing architecture {ak}")
                p_cnt = int(archs[ak].get("param_count", -1))
                if p_cnt != EXPECTED_PARAM_COUNT:
                    raise ValueError(
                        f"{path} ({wf}/{fam}/{ak}): expected param_count={EXPECTED_PARAM_COUNT}, got {p_cnt}"
                    )
                inf_clean = archs[ak]["eval"]["by_sir"].get("inf_clean", {})
                for pkey in CO_PRIMARY_POLICIES:
                    harm = float(inf_clean[pkey]["payload_harm_rate"])
                    if harm != 0.0:
                        raise ValueError(
                            f"{path} ({wf}/{fam}/{ak}/{pkey}): inf_clean payload_harm_rate={harm} != 0.0"
                        )
    return data


def aggregate_seed_results(seed_payloads: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate validated v1.4 seed payloads across all 10 splits, policies, paired deltas, and SIRs."""
    if not seed_payloads:
        raise ValueError("seed_payloads must not be empty")
    seeds = sorted(seed_payloads.keys())
    splits_out: dict[str, dict[str, Any]] = {}

    for wf in WAVEFORMS:
        for fam in HELDOUT_FAMILIES:
            split_id = f"{wf}/{fam}"
            arch_stats: dict[str, Any] = {}
            for ak in ARCH_KEYS:
                lat_vals: list[float] = []
                sisdr_vals: list[float] = []
                pol_out: dict[str, Any] = {}
                sir_out: dict[str, dict[str, Any]] = {}
                param_cnt = int(
                    seed_payloads[seeds[0]]["results"][wf][fam]["archs"][ak]["param_count"]
                )

                for pk in REPORT_POLICIES:
                    bers: list[float] = []
                    harms: list[float] = []
                    clean_harms: list[float] = []
                    for s in seeds:
                        ev = seed_payloads[s]["results"][wf][fam]["archs"][ak]["eval"]
                        bers.append(float(ev["overall_mean_across_sir"][pk]["mean_payload_ber"]))
                        harms.append(float(ev["overall_mean_across_sir"][pk]["mean_payload_harm_rate"]))
                        clean_harms.append(float(ev["by_sir"]["inf_clean"][pk]["payload_harm_rate"]))
                    pol_out[pk] = {
                        "mean_payload_ber": _stats(bers),
                        "mean_payload_harm_rate": _stats(harms),
                        "inf_clean_harm_rate": _stats(clean_harms),
                    }

                    sir_out[pk] = {}
                    for sir in SIR_KEYS:
                        s_bers: list[float] = []
                        s_harms: list[float] = []
                        s_gammas: list[float] = []
                        for s in seeds:
                            cell = seed_payloads[s]["results"][wf][fam]["archs"][ak]["eval"]["by_sir"][sir][pk]
                            s_bers.append(float(cell["mean_payload_ber"]))
                            s_harms.append(float(cell["payload_harm_rate"]))
                            s_gammas.append(float(cell["mean_gamma"]))
                        sir_out[pk][sir] = {
                            "mean_payload_ber": _stats(s_bers),
                            "payload_harm_rate": _stats(s_harms),
                            "mean_gamma": round(sum(s_gammas) / len(s_gammas), 4),
                        }

                for s in seeds:
                    ev = seed_payloads[s]["results"][wf][fam]["archs"][ak]["eval"]
                    lat_vals.append(float(ev["mean_cuda_latency_ms_per_frame"]))
                    if ev.get("mean_si_sdr_db_finite_sir") is not None:
                        sisdr_vals.append(float(ev["mean_si_sdr_db_finite_sir"]))

                arch_stats[ak] = {
                    "param_count": param_cnt,
                    "mean_cuda_latency_ms_per_frame": _stats(lat_vals),
                    "mean_si_sdr_db_finite_sir": _stats(sisdr_vals) if sisdr_vals else None,
                    "policies": pol_out,
                    "by_sir": sir_out,
                }

            deltas_out: dict[str, Any] = {}
            for dk in PAIRED_DELTA_KEYS:
                ber_deltas: list[float] = []
                harm_deltas: list[float] = []
                ci_neg = 0
                ci_pos = 0
                harm_ci_neg = 0
                per_seed: list[dict[str, Any]] = []
                for s in seeds:
                    pc = seed_payloads[s]["results"][wf][fam]["paired_comparisons"][dk]
                    bd = float(pc["ber_delta_mean"])
                    hd = float(pc["harm_rate_delta_mean"])
                    bci = [float(pc["ber_delta_rec_cluster_ci95"][0]), float(pc["ber_delta_rec_cluster_ci95"][1])]
                    hci = [float(pc["harm_rate_delta_rec_cluster_ci95"][0]), float(pc["harm_rate_delta_rec_cluster_ci95"][1])]
                    ber_deltas.append(bd)
                    harm_deltas.append(hd)
                    if bci[1] < 0.0:
                        ci_neg += 1
                    if bci[0] > 0.0:
                        ci_pos += 1
                    if hci[1] < 0.0:
                        harm_ci_neg += 1
                    per_seed.append(
                        {
                            "seed": s,
                            "ber_delta_mean": bd,
                            "ber_delta_rec_cluster_ci95": bci,
                            "harm_rate_delta_mean": hd,
                            "harm_rate_delta_rec_cluster_ci95": hci,
                        }
                    )
                deltas_out[dk] = {
                    "n_seeds": len(seeds),
                    "n_seeds_point_neg": sum(1 for x in ber_deltas if x < 0.0),
                    "n_seeds_ci_neg": ci_neg,
                    "n_seeds_ci_pos": ci_pos,
                    "n_seeds_harm_ci_neg": harm_ci_neg,
                    "ber_delta_mean": _stats(ber_deltas),
                    "harm_rate_delta_mean": _stats(harm_deltas),
                    "per_seed": per_seed,
                }

            splits_out[split_id] = {
                "waveform": wf,
                "heldout_family": fam,
                "archs": arch_stats,
                "paired_deltas": deltas_out,
            }

    return {
        "paper": "ProjSep-PHY v1.4",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "std_ddof": 1,
        "splits": splits_out,
    }


def _fmt_ms(block: dict[str, Any], digits: int = 5) -> str:
    return f"{block['mean']:.{digits}f} ({block['std']:.{digits}f})"


def write_outputs(summary: dict[str, Any], out_json: Path, out_csv: Path | None, out_tex: Path | None) -> None:
    """Persist aggregated JSON, CSV, and LaTeX summary outputs."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "split",
            "waveform",
            "heldout_family",
            "n_seeds",
            "raw_ber_mean",
            "raw_ber_std",
            "full_cancel_ber_mean",
            "hard_switch_ber_mean",
            "archA_efloor_ber_mean",
            "archA_efloor_ber_std",
            "archB_efloor_ber_mean",
            "archC_efloor_ber_mean",
            "archC_efloor_ber_std",
            "archC_efloor_harm_mean",
            "archA_pilotD_ber_mean",
            "archC_pilotD_ber_mean",
            "archC_pilotD_ber_std",
            "archC_pilotD_harm_mean",
            "delta_CA_efloor_mean",
            "delta_CA_efloor_std",
            "delta_CA_efloor_ci_neg",
            "delta_CA_pilotD_mean",
            "delta_CA_pilotD_std",
            "delta_CA_pilotD_ci_neg",
            "delta_C_efloor_raw_mean",
            "delta_C_efloor_raw_ci_neg",
            "delta_C_pilotD_raw_mean",
            "delta_C_pilotD_raw_ci_neg",
            "archC_sisdr_db_mean",
            "archC_latency_ms_mean",
        ]
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for wf in WAVEFORMS:
                for fam in HELDOUT_FAMILIES:
                    sp = summary["splits"][f"{wf}/{fam}"]
                    aa = sp["archs"]["archA_plain_matched6ch"]["policies"]
                    ab = sp["archs"]["archB_plain_terminal_proj_tied"]["policies"]
                    ac = sp["archs"]["archC_projsep_unfolding"]["policies"]
                    pd = sp["paired_deltas"]
                    writer.writerow(
                        {
                            "split": f"{wf}/{fam}",
                            "waveform": wf,
                            "heldout_family": fam,
                            "n_seeds": summary["n_seeds"],
                            "raw_ber_mean": ac["raw_bypass"]["mean_payload_ber"]["mean"],
                            "raw_ber_std": ac["raw_bypass"]["mean_payload_ber"]["std"],
                            "full_cancel_ber_mean": ac["full_cancel"]["mean_payload_ber"]["mean"],
                            "hard_switch_ber_mean": ac["blind_evm_hard_switch"]["mean_payload_ber"]["mean"],
                            "archA_efloor_ber_mean": aa["blind_evm_efloor_val_locked"]["mean_payload_ber"]["mean"],
                            "archA_efloor_ber_std": aa["blind_evm_efloor_val_locked"]["mean_payload_ber"]["std"],
                            "archB_efloor_ber_mean": ab["blind_evm_efloor_val_locked"]["mean_payload_ber"]["mean"],
                            "archC_efloor_ber_mean": ac["blind_evm_efloor_val_locked"]["mean_payload_ber"]["mean"],
                            "archC_efloor_ber_std": ac["blind_evm_efloor_val_locked"]["mean_payload_ber"]["std"],
                            "archC_efloor_harm_mean": ac["blind_evm_efloor_val_locked"]["mean_payload_harm_rate"]["mean"],
                            "archA_pilotD_ber_mean": aa["pilot_dual_val_locked"]["mean_payload_ber"]["mean"],
                            "archC_pilotD_ber_mean": ac["pilot_dual_val_locked"]["mean_payload_ber"]["mean"],
                            "archC_pilotD_ber_std": ac["pilot_dual_val_locked"]["mean_payload_ber"]["std"],
                            "archC_pilotD_harm_mean": ac["pilot_dual_val_locked"]["mean_payload_harm_rate"]["mean"],
                            "delta_CA_efloor_mean": pd["archC_minus_archA_blind_efloor_val"]["ber_delta_mean"]["mean"],
                            "delta_CA_efloor_std": pd["archC_minus_archA_blind_efloor_val"]["ber_delta_mean"]["std"],
                            "delta_CA_efloor_ci_neg": pd["archC_minus_archA_blind_efloor_val"]["n_seeds_ci_neg"],
                            "delta_CA_pilotD_mean": pd["archC_minus_archA_pilot_dual_val"]["ber_delta_mean"]["mean"],
                            "delta_CA_pilotD_std": pd["archC_minus_archA_pilot_dual_val"]["ber_delta_mean"]["std"],
                            "delta_CA_pilotD_ci_neg": pd["archC_minus_archA_pilot_dual_val"]["n_seeds_ci_neg"],
                            "delta_C_efloor_raw_mean": pd["archC_blind_efloor_val_minus_raw"]["ber_delta_mean"]["mean"],
                            "delta_C_efloor_raw_ci_neg": pd["archC_blind_efloor_val_minus_raw"]["n_seeds_ci_neg"],
                            "delta_C_pilotD_raw_mean": pd["archC_pilot_dual_val_minus_raw"]["ber_delta_mean"]["mean"],
                            "delta_C_pilotD_raw_ci_neg": pd["archC_pilot_dual_val_minus_raw"]["n_seeds_ci_neg"],
                            "archC_sisdr_db_mean": sp["archs"]["archC_projsep_unfolding"]["mean_si_sdr_db_finite_sir"]["mean"],
                            "archC_latency_ms_mean": sp["archs"]["archC_projsep_unfolding"]["mean_cuda_latency_ms_per_frame"]["mean"],
                        }
                    )

    if out_tex is not None:
        out_tex.parent.mkdir(parents=True, exist_ok=True)
        n_s = summary["n_seeds"]
        lines = [
            rf"% Auto-generated by aggregate_5seed_v14.py (seeds={summary['seeds']})",
            r"\begin{table*}[t]",
            r"\centering",
            rf"\caption{{ProjSep-PHY v1.4 Co-Primary Evaluation Across {n_s} Seeds (mean $\pm$ sd across seeds; $\mathrm{{CI}}_{{95}}<0$ seed counts).}}",
            r"\begin{tabular}{llccccccc}",
            r"\toprule",
            r"Waveform & Held-out & Raw BER & Full Cancel & Arch-A (e-floor) & Arch-C (e-floor) & $\Delta_{C-A}$ (e-floor) & Arch-C (pilot-D) & $\Delta_{C-A}$ (pilot-D) \\",
            r"\midrule",
        ]
        for wf in WAVEFORMS:
            wf_tex = wf.replace("_", r"\_")
            for fam in HELDOUT_FAMILIES:
                fam_tex = fam.replace("_", r"\_")
                sp = summary["splits"][f"{wf}/{fam}"]
                aa = sp["archs"]["archA_plain_matched6ch"]["policies"]
                ac = sp["archs"]["archC_projsep_unfolding"]["policies"]
                pd = sp["paired_deltas"]
                de = pd["archC_minus_archA_blind_efloor_val"]
                dp = pd["archC_minus_archA_pilot_dual_val"]
                lines.append(
                    f"{wf_tex} & {fam_tex} & "
                    f"{ac['raw_bypass']['mean_payload_ber']['mean']:.5f} & "
                    f"{ac['full_cancel']['mean_payload_ber']['mean']:.5f} & "
                    f"{_fmt_ms(aa['blind_evm_efloor_val_locked']['mean_payload_ber'])} & "
                    f"{_fmt_ms(ac['blind_evm_efloor_val_locked']['mean_payload_ber'])} & "
                    f"{de['ber_delta_mean']['mean']:+.5f} ({de['n_seeds_ci_neg']}/{n_s}) & "
                    f"{_fmt_ms(ac['pilot_dual_val_locked']['mean_payload_ber'])} & "
                    f"{dp['ber_delta_mean']['mean']:+.5f} ({dp['n_seeds_ci_neg']}/{n_s}) \\\\"
                )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate Paper 6 ProjSep-PHY v1.4 per-seed JSON summaries.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
        help="Directory holding v14_colab_pilot_both_all_pilot_splits_seed*.json",
    )
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46", help="Comma-separated seed integers.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output aggregated JSON path.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional flat CSV summary path.")
    parser.add_argument("--out-tex", type=Path, default=None, help="Optional LaTeX booktabs table snippet path.")
    args = parser.parse_args(argv)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not seeds:
        raise ValueError("--seeds must include at least one integer")
    payloads: dict[int, dict[str, Any]] = {}
    for s in seeds:
        p = args.results_dir / f"v14_colab_pilot_both_all_pilot_splits_seed{s}.json"
        payloads[s] = load_and_validate_seed_result(p, expected_seed=s)
    summary = aggregate_seed_results(payloads)
    write_outputs(summary, args.out_json, args.out_csv, args.out_tex)
    print(f"AGGREGATE_OK seeds={seeds} splits={len(summary['splits'])} out={args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

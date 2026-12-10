# ProjSep-PHY (`v1.4`): In-Layer Pulse-Subspace Orthogonal Unfolding & Energy-Floor Safety Shrinkage

Official code, pre-registered split contracts, unit tests, figure scripts, and 5-seed evaluation summaries for:

> **In-Layer Pulse-Subspace Orthogonal Unfolding and Energy-Floor Safety Shrinkage for Single-Channel RF Interference Separation**
> Xingqi Wang (ORCID: [0009-0009-6620-4333](https://orcid.org/0009-0009-6620-4333))
> Key Laboratory of Mathematics and Information Networks (Beijing University of Posts and Telecommunications), Ministry of Education, China

## Data Notice

Raw recorded MIT RFChallenge waveforms are not redistributed in this repository. Please obtain the official public MIT RFChallenge dataset (`Lancho et al., 2024`) and follow `configs/PREREG.json` and `configs/rfchallenge_recording_split_manifest.json` to reproduce all 10 recording-disjoint splits across 5 seeds (`42..46`).

## Repository Layout

- `src/projsep_phy/` — Matrix-free $O(N\log N)$ RRC polyphase DFT and $O(N)$ CP-OFDM block projectors (`subspace_ops.py`), exact parameter-matched unfolding networks (`unfolding_net.py`, 115,728 params), validation-locked `e-floor` / `pilot-D` shrinkage gates (`shrinkage_gates.py`), and MIT RFChallenge data loader (`rfchallenge_io.py`).
- `configs/` — Pre-registration contract (`PREREG.json`), split lock (`pilot_split_lock.json`), and recording-disjoint split manifest (`rfchallenge_recording_split_manifest.json`).
- `scripts/` — Physical-operator mechanism audit (`run_phy_mechanism_audit.py`), 5-seed training/evaluation runner (`colab_pilot_runner.py`), post-MF symbol evaluation (`eval_post_mf_symbol_metrics.py`), 5-seed aggregator (`aggregate_5seed_v14.py`), and publication figures (`plot_paper6_figures.py`).
- `tests/` — Deterministic operator, counterexample, shrinkage, and aggregation unit tests (`pytest`).
- `results/` — Frozen 5-seed evaluation summaries (`v14_5seed_summary.json`, `.csv`, `.tex`), mechanism audit receipts, and per-seed evaluation JSONs (`Seeds 42..46`).
- `figures/final/` — Publication-ready figures (PDF & 300-DPI PNG).

## Quick Verification

```bash
uv sync
pytest -q tests
```

## License

MIT License (see `LICENSE`).

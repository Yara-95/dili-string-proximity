# DILI Prediction via STRING v12.0 Network Proximity

Reproducible computational workflow for predicting Drug-Induced Liver Injury (DILI) using human STRING v12.0 network proximity features alongside audited cohort and scaffold controls, prepared for *CBMC Bioinformatics (Predictive Toxicology Collection)* (subscription track, $0 APC).

## Cohort & Scaffold Audit
- Total audited compounds: 2,079 (1,336 FDA DILIrank v2.0; 743 non-overlapping DILIst external holdout candidates)
- Label disagreements logged: 25 exact-name disagreements (including 21 marked `Revised` in DILIrank v2.0), excluded from agreement claims
- Bemis-Murcko scaffolds (RDKit): 1,415 resolved scaffolds (851 unique; 189 overlapping scaffolds flagging 322 external rows; 421 non-overlapping external compounds)
- Interactome: Human STRING v12.0 (`9606`, primary threshold `combined_score >= 700`, 473,860 filtered edges in pack metadata; sensitivity cutoffs `[400, 900]`)

## Validation & Leakage Controls
- Cross-validation: 5-fold `StratifiedGroupKFold` grouped by `scaffold_group` (`SEED = 42`)
- Models benchmarked: `LogReg`, `HGB`, `XGB`, and `LGBM` (`Baseline` vs. `+STRING Net`)
- External evaluation: Single locked holdout run on `full_external` (n = 743) and `non_overlapping_scaffolds` (n = 421) with 95% bootstrap confidence intervals

## Repository Structure
- `README.md` — Project overview and reproducibility notes
- `LICENSE` — MIT License for the repository code
- `notebooks/dili_pipeline_consolidated.ipynb` — Consolidated Colab notebook (Phases 0–7)
- `src/dili_pipeline_consolidated.py` — Standalone Python script equivalent
- `outputs/` — `compounds_scaffold_audited.csv`, `cv_benchmark_scaffold.csv`, `osf_preregistration_pack.json`, `OSF_PREREGISTRATION.md`
- `outputs_figures/` — `fig1_cohort_scaffold_audit.png` through `fig5_holdout_predictions_dist.png` (PNG) and `figures_sha256_manifest.json`

## Integrity & Verification
- Canonical `fig4_network_delta_heatmap.png` SHA-256: `aeca6e5e7fc94f79214d953104f2a37d3d4b955b2bc741d20a4c239617ecfa1f`
- Full checksums are recorded in `outputs_figures/figures_sha256_manifest.json` (and `final_sha256_manifest.json` when Phase 7 is executed)

## License & Data Terms
- Code and scripts in this repository are licensed under the MIT License (`LICENSE`).
- Derived tables from FDA DILIrank / DILIst or STRING v12.0 remain subject to their respective upstream terms.

## Notes on Legacy Work
The earlier ChEMBL/FAERS/LiverTox pipeline is intentionally excluded from this repository to keep the frozen release unambiguous.

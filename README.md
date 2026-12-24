# DILI Prediction via STRING v12.0 Network Proximity

Reproducible computational workflow for predicting Drug-Induced Liver Injury (DILI) using human STRING v12.0 network proximity features alongside audited cohort and scaffold controls, prepared for *BMC Bioinformatics* (Predictive Toxicology Collection; subscription track, $0 APC).

## Cohort & Scaffold Audit
- **Total audited compounds:** 2,079 (1,336 FDA DILIrank v2.0; 743 DILIst external holdout candidates; 1,941 with SMILES)
- **Label disagreements logged:** 25 exact-name disagreements (including 21 marked Revised in DILIrank v2.0), excluded from agreement claims
- **Bemis-Murcko scaffolds (RDKit):** 1,820 resolved scaffolds (1,002 unique; 1,261 scaffold groups; 1,009 rows flagged for scaffold overlap overall, including 468 external rows; 275 non-overlapping external compounds)
- **Interactome:** Human STRING v12.0 (9606, primary threshold `combined_score >= 700`, 473,860 filtered edges in pack metadata; sensitivity cutoffs `[400, 900]`)

## Validation & Leakage Controls
- **Cross-validation:** 5-fold `StratifiedGroupKFold` grouped by `scaffold_group` (`SEED = 42`)
- **Models benchmarked:** `LogReg`, `HGB`, `XGB`, and `LGBM` across feature sets `A_baseline`, `B_STRING`, `C_chem`, and `D_chem_STRING`
- **External evaluation:** Single locked holdout run (`HOLDOUT_LOCK.json`, locked `2026-12-24T07:16:53.873822+00:00`, `n_boot = 2000`) on `full_external` (`n = 743`) and `non_overlapping_scaffolds` (`n = 275`) with 95% bootstrap confidence intervals

## Repository Structure
- `README.md` — Project overview and reproducibility notes
- `LICENSE` — MIT License for the repository code
- `dili_pipeline_consolidated.ipynb` — Consolidated Colab notebook (Phases 0–7) *(or `notebooks/dili_pipeline_consolidated.ipynb` if organized in subdirectories)*
- `outputs_phase4/` — `compounds_scaffold_audited.csv`, `cv_benchmark_scaffold.csv`, `osf_preregistration_pack.json`, `OSF_PREREGISTRATION.md`
- `outputs_phase5_locked/` — `HOLDOUT_LOCK.json`, `external_holdout_metrics.csv`, `external_holdout_predictions.csv`, and `phase6_revision/` (`cv_delta_summary.csv`, `cv_four_featuresets.csv`, `degree_correlation_spearman.csv`, `holdout_paired_deltas.csv`, `holdout_predictions_phase6.csv`, `holdout_results.csv`, `reproduction_check_vs_phase4.csv`, `sensitivity_delta_summary.csv`, `sensitivity_missing_data.csv`)
- `outputs_figures/` — `fig1_cohort_scaffold_audit.png` through `fig5_holdout_predictions_dist.png`, `fig4_net_gain_values.csv`, and checksum manifests

## Integrity & Verification
- **Canonical `outputs_figures/fig4_net_gain_heatmap.png` SHA-256:** `c0a9fbc1aef422ea54ded576d6ee533ae8ca98118b18f867871cf1574d07165a`
- **Verified manifests:** `phase4_sha256_manifest.json`, `HOLDOUT_LOCK.json`, and `final_sha256_manifest.json` (all CSV/JSON/MD entries verified with zero mismatches; Zenodo DOI: `10.5281/zenodo.25590057`)

## License & Data Terms
- Code and scripts in this repository are licensed under the MIT License (`LICENSE`).
- Derived tables from FDA DILIrank v2.0, DILIst, or human STRING v12.0 remain subject to their respective upstream terms and access conditions.

## Notes on Legacy Work
The earlier ChEMBL/FAERS/LiverTox pipeline is intentionally excluded from this repository to keep the frozen release unambiguous.

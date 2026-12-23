# OSF Pre-Registration Pack: STRING Network Proximity vs. Baseline Models for DILI Prediction

- **Target Venue:** Computational Toxicology (Subscription track, $0 APC)
- **Primary Training Cohort:** FDA DILIrank 2.0 (n = 1336; 982 binary rows used in CV; Most/Less = 1, No = 0, Ambiguous excluded)
- **External Holdout Cohort:** Non-overlapping DILIst candidates (n = 743; total audited cohort = 2079)
- **Label Discrepancy Policy:** 25 exact-name disagreements (including 21 marked `Revised` in DILIrank 2.0) are logged and excluded from agreement claims.
- **Interactome:** Human STRING v12.0 (`9606`, `combined_score >= 700`, 473,860 edges in pack metadata; proximity computed for 1577/2079 compounds); sensitivity cutoffs: [400, 900].
- **Active Features:** Baseline = `['n_targets', 'has_targets']`; Network = `['n_targets', 'has_targets', 'net_dc', 'net_z', 'n_targets_in_string']`; Missing/excluded = `['daily_dose_mg', 'logP', 'rule_of_two']`.
- **Scaffold Audit (Post-RDKit):** SMILES resolved for 1508/2079 compounds; Bemis-Murcko scaffolds extracted for 1415 compounds (851 unique; 661 in `dilirank_v2`, 379 in `dilist_external`, 189 overlapping scaffolds flagging 322/2079 rows; 1515 `scaffold_group` clusters).
- **Data Leakage Controls & Reporting:** 5-fold `StratifiedGroupKFold` on `scaffold_group`; single locked one-shot holdout evaluation after freezing CV. External holdout results will be reported both on full `dilist_external` (reference) and on the non-overlapping subset (`scaffold_leakage_flag == False`).

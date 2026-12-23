
# ============================================================
# DILI Prediction Pipeline (Consolidated Phases 0–7)
# ============================================================

# ============================================================
# Phase 0: Setup & Configuration
# ============================================================
import glob, hashlib, json, os, shutil, sys, time, warnings
from functools import partial
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
rng = np.random.default_rng(SEED)

RUN_PHASE1_TO_3_FROM_RAW = False
FETCH_PUBCHEM_SMILES = False
OFFLINE_SYNTHETIC = False
SCORE_CUTOFF = 700
N_PERM = 200

PHASE1_DIR = "outputs_phase1"
PHASE2_DIR = "outputs_phase2"
PHASE3_DIR = "outputs_phase3"
PHASE4_DIR = "outputs_phase4"
PHASE5_DIR = "outputs_phase5_locked"
FIG_DIR = "outputs_figures"
STRING_DIR = "string_full"

for d in (PHASE1_DIR, PHASE2_DIR, PHASE3_DIR, PHASE4_DIR, PHASE5_DIR, FIG_DIR, STRING_DIR):
    os.makedirs(d, exist_ok=True)

DRIVE_ROOT = "/content/drive/MyDrive/dili_project"
DRIVE_P4 = os.path.join(DRIVE_ROOT, "outputs_phase4")
DRIVE_P5 = os.path.join(DRIVE_ROOT, "outputs_phase5_locked")
DRIVE_FIG = os.path.join(DRIVE_ROOT, "outputs_figures")

try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive", force_remount=False)
    for d in (DRIVE_P4, DRIVE_P5, DRIVE_FIG):
        os.makedirs(d, exist_ok=True)
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

print(f"Python: {sys.version.split()[0]} | pandas: {pd.__version__} | numpy: {np.__version__} | IN_COLAB: {IN_COLAB}")

# ============================================================
# Phases 1–3: Harmonization, DGIdb, STRING Proximity & Scaffold Audit
# ============================================================
def pick_file(candidates, pattern=None):
    for p in candidates:
        if os.path.exists(p):
            return p
    if pattern:
        matches = sorted(glob.glob(pattern, recursive=True))
        if matches:
            return matches[0]
    return None

audited_path = pick_file([
    os.path.join(PHASE4_DIR, "compounds_scaffold_audited.csv"),
    "compounds_scaffold_audited.csv",
    "compounds_scaffold_audited (1).csv",
    os.path.join(DRIVE_P4, "compounds_scaffold_audited.csv"),
], "**/*scaffold*audited*.csv")

if audited_path is None:
    raise FileNotFoundError("compounds_scaffold_audited.csv not found. Place it in outputs_phase4/.")
df = pd.read_csv(audited_path)

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False

if RDKIT_OK and "smiles" in df.columns and ("murcko_scaffold" not in df.columns or df["murcko_scaffold"].isna().all()):
    def calc_murcko(smi):
        if not isinstance(smi, str) or not smi.strip():
            return None
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        core = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(core) if core is not None else None
    df["murcko_scaffold"] = df["smiles"].apply(calc_murcko)

if "scaffold_group" not in df.columns:
    df["scaffold_group"] = df["murcko_scaffold"].fillna("UNMAPPED_" + df["name_norm"].astype(str))

train_all = df[df["source"] == "dilirank_v2"]
ext_all = df[df["source"] != "dilirank_v2"]
train_sc = set(train_all["murcko_scaffold"].dropna()) if "murcko_scaffold" in df.columns else set()
ext_sc = set(ext_all["murcko_scaffold"].dropna()) if "murcko_scaffold" in df.columns else set()
overlap_sc = train_sc & ext_sc

if "scaffold_leakage_flag" not in df.columns:
    df["scaffold_leakage_flag"] = (df["source"] != "dilirank_v2") & df["murcko_scaffold"].isin(overlap_sc)

audit_summary = {
    "total_compounds": int(len(df)),
    "dilirank_v2_total": int(len(train_all)),
    "dilist_external_total": int(len(ext_all)),
    "smiles_resolved": int(df["smiles"].notna().sum()) if "smiles" in df.columns else 0,
    "murcko_resolved": int(df["murcko_scaffold"].notna().sum()) if "murcko_scaffold" in df.columns else 0,
    "murcko_missing": int(df["murcko_scaffold"].isna().sum()) if "murcko_scaffold" in df.columns else int(len(df)),
    "unique_scaffolds_total": int(df["murcko_scaffold"].dropna().nunique()) if "murcko_scaffold" in df.columns else 0,
    "train_unique_scaffolds": len(train_sc),
    "external_unique_scaffolds": len(ext_sc),
    "scaffold_overlap_count": len(overlap_sc),
    "scaffold_groups_count": int(df["scaffold_group"].nunique()),
    "flagged_rows": int(df["scaffold_leakage_flag"].sum()),
    "unflagged_rows": int((~df["scaffold_leakage_flag"]).sum()),
    "net_z_non_null": int(df["net_z"].notna().sum()) if "net_z" in df.columns else 0,
}

dst_audited = os.path.join(PHASE4_DIR, "compounds_scaffold_audited.csv")
df.to_csv(dst_audited, index=False)
print("Audit summary:", json.dumps(audit_summary, indent=2))

# ============================================================
# Phase 4: Feature Validation, 5-Fold Scaffold CV & OSF Freeze Manifest
# ============================================================
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

train_df = df[(df["source"] == "dilirank_v2") & (df["y_dili_binary"].isin([0, 1]))].copy()
train_df["y"] = train_df["y_dili_binary"].astype(int)

candidate_base = ["n_targets", "has_targets", "daily_dose_mg", "logP", "rule_of_two"]
candidate_net = ["net_dc", "net_z", "n_targets_in_string"]

base_cols = [c for c in candidate_base if c in train_df.columns and train_df[c].notna().any() and train_df[c].nunique(dropna=True) > 1]
net_cols = base_cols + [c for c in candidate_net if c in train_df.columns and train_df[c].notna().any() and train_df[c].nunique(dropna=True) > 1]
missing_base = [c for c in candidate_base if c not in base_cols]

groups = train_df["scaffold_group"].astype(str).values
y_train = train_df["y"].values
cv = StratifiedGroupKFold(n_splits=5)

def eval_sgkf(cols, model_fn, label):
    X = train_df[cols].copy()
    oof = np.zeros(len(train_df))
    for tr_idx, va_idx in cv.split(X, y_train, groups=groups):
        clf = make_pipeline(SimpleImputer(strategy="median"), model_fn())
        clf.fit(X.iloc[tr_idx], y_train[tr_idx])
        oof[va_idx] = clf.predict_proba(X.iloc[va_idx])[:, 1]
    return {
        "model": label,
        "AUROC": round(float(roc_auc_score(y_train, oof)), 4),
        "AUPRC": round(float(average_precision_score(y_train, oof)), 4),
    }

models = [
    (base_cols, partial(LogisticRegression, max_iter=500), "LogReg (Baseline)"),
    (net_cols,  partial(LogisticRegression, max_iter=500), "LogReg (+STRING Net)"),
    (base_cols, partial(HistGradientBoostingClassifier, random_state=SEED), "HGB (Baseline)"),
    (net_cols,  partial(HistGradientBoostingClassifier, random_state=SEED), "HGB (+STRING Net)"),
]

try:
    from xgboost import XGBClassifier
    xgb_fn = partial(XGBClassifier, random_state=SEED, eval_metric="logloss")
    models += [(base_cols, xgb_fn, "XGB (Baseline)"), (net_cols, xgb_fn, "XGB (+STRING Net)")]
except ImportError:
    print("xgboost not installed — skipping XGB.")

try:
    from lightgbm import LGBMClassifier
    lgbm_fn = partial(LGBMClassifier, random_state=SEED, verbose=-1)
    models += [(base_cols, lgbm_fn, "LGBM (Baseline)"), (net_cols, lgbm_fn, "LGBM (+STRING Net)")]
except ImportError:
    print("lightgbm not installed — skipping LGBM.")

cv_res_df = pd.DataFrame([eval_sgkf(cols, fn, lbl) for cols, fn, lbl in models])
cv_path = os.path.join(PHASE4_DIR, "cv_benchmark_scaffold.csv")
cv_res_df.to_csv(cv_path, index=False)
print(cv_res_df.to_string(index=False))

pack_updated = {
    "target_journal": "Computational Toxicology (Subscription track, $0 APC)",
    "random_seed": SEED,
    "datasets": {
        "dilirank_v2_total": audit_summary["dilirank_v2_total"],
        "dilirank_v2_binary_train": int(len(train_df)),
        "dilist_external_candidates": audit_summary["dilist_external_total"],
        "overlap_disagreements": 25,
        "revised_disagreements_documented": 21,
        "total_audited_compounds": audit_summary["total_compounds"],
        "smiles_resolved": audit_summary["smiles_resolved"],
    },
    "network": {
        "source": "STRING v12.0 (Homo sapiens, 9606)",
        "primary_score_threshold": SCORE_CUTOFF,
        "filtered_edges_count": 473860,
        "sensitivity_thresholds": [400, 900],
        "proximity_coverage_compounds": audit_summary["net_z_non_null"],
    },
    "features_audit": {
        "baseline_active": base_cols,
        "baseline_missing_in_current_csv": missing_base,
        "network_active": net_cols,
    },
    "scaffold_audit_post_rdkit": {
        "murcko_resolved": audit_summary["murcko_resolved"],
        "murcko_missing": audit_summary["murcko_missing"],
        "unique_scaffolds_total": audit_summary["unique_scaffolds_total"],
        "train_unique_scaffolds": audit_summary["train_unique_scaffolds"],
        "external_unique_scaffolds": audit_summary["external_unique_scaffolds"],
        "scaffold_overlap_count": audit_summary["scaffold_overlap_count"],
        "scaffold_groups_count": audit_summary["scaffold_groups_count"],
        "flagged_rows": audit_summary["flagged_rows"],
        "unflagged_rows": audit_summary["unflagged_rows"],
    },
    "leakage_controls": {
        "split_strategy": "StratifiedGroupKFold on Bemis-Murcko scaffolds (n_splits=5)",
        "external_validation_policy": "Single locked holdout evaluation after CV freeze",
        "reporting_slices": [
            "full_dilist_external_reference",
            "scaffold_non_overlapping_subset (scaffold_leakage_flag == False)",
        ],
    },
}

md_updated = f"""# OSF Pre-Registration Pack: STRING Network Proximity vs. Baseline Models for DILI Prediction

- **Target Venue:** Computational Toxicology (Subscription track, $0 APC)
- **Primary Training Cohort:** FDA DILIrank 2.0 (n = {audit_summary['dilirank_v2_total']}; {len(train_df)} binary rows used in CV; Most/Less = 1, No = 0, Ambiguous excluded)
- **External Holdout Cohort:** Non-overlapping DILIst candidates (n = {audit_summary['dilist_external_total']}; total audited cohort = {audit_summary['total_compounds']})
- **Label Discrepancy Policy:** 25 exact-name disagreements (including 21 marked `Revised` in DILIrank 2.0) are logged and excluded from agreement claims.
- **Interactome:** Human STRING v12.0 (`9606`, `combined_score >= {SCORE_CUTOFF}`, 473,860 edges in pack metadata; proximity computed for {audit_summary['net_z_non_null']}/{audit_summary['total_compounds']} compounds); sensitivity cutoffs: [400, 900].
- **Active Features:** Baseline = `{base_cols}`; Network = `{net_cols}`; Missing/excluded = `{missing_base}`.
- **Scaffold Audit (Post-RDKit):** SMILES resolved for {audit_summary['smiles_resolved']}/{audit_summary['total_compounds']} compounds; Bemis-Murcko scaffolds extracted for {audit_summary['murcko_resolved']} compounds ({audit_summary['unique_scaffolds_total']} unique; {audit_summary['train_unique_scaffolds']} in `dilirank_v2`, {audit_summary['external_unique_scaffolds']} in `dilist_external`, {audit_summary['scaffold_overlap_count']} overlapping scaffolds flagging {audit_summary['flagged_rows']}/{audit_summary['total_compounds']} rows; {audit_summary['scaffold_groups_count']} `scaffold_group` clusters).
- **Data Leakage Controls & Reporting:** 5-fold `StratifiedGroupKFold` on `scaffold_group`; single locked one-shot holdout evaluation after freezing CV. External holdout results will be reported both on full `dilist_external` (reference) and on the non-overlapping subset (`scaffold_leakage_flag == False`).
"""

with open(os.path.join(PHASE4_DIR, "osf_preregistration_pack.json"), "w", encoding="utf-8") as f:
    json.dump(pack_updated, f, indent=2)
with open(os.path.join(PHASE4_DIR, "OSF_PREREGISTRATION.md"), "w", encoding="utf-8") as f:
    f.write(md_updated)

freeze_files = ["compounds_scaffold_audited.csv", "cv_benchmark_scaffold.csv", "osf_preregistration_pack.json", "OSF_PREREGISTRATION.md"]
checksums = {
    fn: hashlib.sha256(open(os.path.join(PHASE4_DIR, fn), "rb").read()).hexdigest()
    for fn in freeze_files if os.path.exists(os.path.join(PHASE4_DIR, fn))
}
with open(os.path.join(PHASE5_DIR, "phase4_sha256_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(checksums, f, indent=2)
print("Phase 4 SHA-256 manifest:", json.dumps(checksums, indent=2))

# ============================================================
# Phase 5: Locked External Holdout Evaluation
# ============================================================
ext_df = df[df["source"] != "dilirank_v2"].copy()
ext_label_col = next((c for c in ["y_dilist_binary", "y_dilist", "y_dili_binary"] if c in ext_df.columns and ext_df[c].notna().any()), None)

def bootstrap_metrics(y_true, y_prob, n_boot=1000):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return np.nan, (np.nan, np.nan), np.nan, (np.nan, np.nan)
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    auc_b, prc_b = [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        auc_b.append(roc_auc_score(y_true[idx], y_prob[idx]))
        prc_b.append(average_precision_score(y_true[idx], y_prob[idx]))
    return (
        round(float(auroc), 4),
        (round(float(np.percentile(auc_b, 2.5)), 4), round(float(np.percentile(auc_b, 97.5)), 4)),
        round(float(auprc), 4),
        (round(float(np.percentile(prc_b, 2.5)), 4), round(float(np.percentile(prc_b, 97.5)), 4)),
    )

slices = [("full_external", ext_df)]
if "scaffold_leakage_flag" in ext_df.columns:
    slices.append(("non_overlapping_scaffolds", ext_df[ext_df["scaffold_leakage_flag"] == False]))

results = []
preds_out = ext_df[[c for c in ["name_norm", "source", "murcko_scaffold", "scaffold_leakage_flag"] if c in ext_df.columns]].copy()

for cols, fn, name in models:
    pipe = make_pipeline(SimpleImputer(strategy="median"), fn())
    pipe.fit(train_df[cols], train_df["y"].values)
    probs = pipe.predict_proba(ext_df[cols])[:, 1]
    preds_out[f"prob_{name}"] = probs
    if ext_label_col is not None:
        for s_name, s_df in slices:
            s_mask = s_df[ext_label_col].isin([0, 1])
            s_idx = s_df.index[s_mask]
            y_s = s_df.loc[s_idx, ext_label_col].astype(int).values
            p_s = pd.Series(probs, index=ext_df.index).loc[s_idx].values
            auc, auc_ci, prc, prc_ci = bootstrap_metrics(y_s, p_s)
            results.append({
                "slice": s_name, "n_eval": int(len(y_s)), "model": name,
                "AUROC": auc, "AUROC_95CI": f"{auc_ci[0]}–{auc_ci[1]}",
                "AUPRC": prc, "AUPRC_95CI": f"{prc_ci[0]}–{prc_ci[1]}",
            })

preds_out.to_csv(os.path.join(PHASE5_DIR, "external_holdout_predictions.csv"), index=False)
if results:
    ext_res_df = pd.DataFrame(results)
    ext_res_df.to_csv(os.path.join(PHASE5_DIR, "external_holdout_metrics.csv"), index=False)
    print(ext_res_df.to_string(index=False))

# ============================================================
# Phase 6: Publication-Ready Figures (regex=False Safe)
# ============================================================
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 300, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def split_model_label(series):
    family = series.astype(str).str.replace(" (Baseline)", "", regex=False).str.replace(" (+STRING Net)", "", regex=False)
    variant = np.where(series.astype(str).str.contains("+STRING Net", regex=False), "+STRING Net", "Baseline")
    return family, variant

saved_figs = []

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
cov_labels = ["Total", "SMILES", "STRING net_z", "Murcko Scaffold"]
cov_vals = [audit_summary["total_compounds"], audit_summary["smiles_resolved"], audit_summary["net_z_non_null"], audit_summary["murcko_resolved"]]
bars = axes[0].bar(cov_labels, cov_vals, color=["#334155", "#0284c7", "#0d9488", "#6366f1"])
axes[0].set_title("Phase 1/4: Compound Metadata Coverage")
axes[0].set_ylabel("Compounds (n)")
axes[0].bar_label(bars, padding=3)

flagged = int(ext_all["scaffold_leakage_flag"].sum()) if "scaffold_leakage_flag" in ext_all.columns else 0
clean = int(len(ext_all) - flagged)
bars2 = axes[1].bar(["Non-Overlapping", "Flagged Leakage"], [clean, flagged], color=["#16a34a", "#dc2626"])
axes[1].set_title(f"External Holdout Scaffold Audit (n={len(ext_all)})")
axes[1].set_ylabel("Compounds (n)")
axes[1].bar_label(bars2, padding=3)
fig.tight_layout()
p1 = os.path.join(FIG_DIR, "fig1_cohort_scaffold_audit.png")
fig.savefig(p1); plt.close(fig); saved_figs.append(p1)

cv_plot = cv_res_df.copy()
cv_plot["family"], cv_plot["variant"] = split_model_label(cv_plot["model"])
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
    piv = cv_plot.pivot(index="family", columns="variant", values=metric)
    order = [m for m in ["LogReg", "HGB", "XGB", "LGBM"] if m in piv.index] or list(piv.index)
    piv = piv.loc[order]
    x = np.arange(len(order)); w = 0.36
    b1 = ax.bar(x - w/2, piv["Baseline"], width=w, label="Baseline", color="#94a3b8")
    b2 = ax.bar(x + w/2, piv["+STRING Net"], width=w, label="+STRING Net", color="#0f766e")
    ax.set_xticks(x); ax.set_xticklabels(order)
    ax.set_ylim(0.5, max(0.85, float(piv.max().max()) + 0.06))
    ax.set_ylabel(metric); ax.set_title(f"Phase 3 CV: {metric}"); ax.legend(frameon=False)
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=8); ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
fig.tight_layout()
p2 = os.path.join(FIG_DIR, "fig2_cv_benchmark_comparison.png")
fig.savefig(p2); plt.close(fig); saved_figs.append(p2)

hm_path = os.path.join(PHASE5_DIR, "external_holdout_metrics.csv")
if os.path.exists(hm_path):
    hm = pd.read_csv(hm_path)
    def parse_ci(val):
        if not isinstance(val, str): return (np.nan, np.nan)
        parts = val.replace("–", "-").split("-")
        try: return (float(parts[0]), float(parts[1]))
        except ValueError: return (np.nan, np.nan)
    ci_b = hm["AUROC_95CI"].apply(parse_ci)
    hm["err_low"] = np.maximum(0.0, hm["AUROC"] - [b[0] for b in ci_b])
    hm["err_high"] = np.maximum(0.0, [b[1] for b in ci_b] - hm["AUROC"])
    slices_u = list(hm["slice"].unique())
    fig, axes = plt.subplots(1, len(slices_u), figsize=(6.2 * len(slices_u), 4.8), sharey=True)
    if len(slices_u) == 1: axes = [axes]
    for ax, sl in zip(axes, slices_u):
        sub = hm[hm["slice"] == sl].iloc[::-1].reset_index(drop=True)
        y_pos = np.arange(len(sub))
        colors = np.where(sub["model"].astype(str).str.contains("+STRING Net", regex=False), "#0f766e", "#64748b")
        ax.axvline(0.5, linestyle="--", color="#cbd5e1", linewidth=1)
        ax.errorbar(sub["AUROC"], y_pos, xerr=[sub["err_low"], sub["err_high"]], fmt="o", color="#0f172a", ecolor="#475569", elinewidth=1.4, capsize=3)
        ax.scatter(sub["AUROC"], y_pos, c=colors, zorder=4, s=45)
        ax.set_yticks(y_pos); ax.set_yticklabels(sub["model"]); ax.set_xlim(0.42, 0.64)
        ax.set_xlabel("AUROC (95% Bootstrap CI)"); ax.set_title(f"Holdout: {sl}")
    fig.tight_layout()
    p3 = os.path.join(FIG_DIR, "fig3_external_holdout_forest.png")
    fig.savefig(p3); plt.close(fig); saved_figs.append(p3)

preds_path = os.path.join(PHASE5_DIR, "external_holdout_predictions.csv")
if os.path.exists(preds_path):
    preds = pd.read_csv(preds_path)
    prob_cols = [c for c in preds.columns if c.startswith("prob_")]
    if prob_cols:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.boxplot([preds[c].dropna().values for c in prob_cols], tick_labels=[c.replace("prob_", "") for c in prob_cols], patch_artist=True, showfliers=False)
        ax.set_xticklabels([c.replace("prob_", "") for c in prob_cols], rotation=25, ha="right")
        ax.set_ylabel("Predicted DILI Probability"); ax.set_title("Phase 5 Holdout: Predicted Probability Distributions")
        fig.tight_layout()
        p5 = os.path.join(FIG_DIR, "fig5_holdout_predictions_dist.png")
        fig.savefig(p5); plt.close(fig); saved_figs.append(p5)

print("Saved figures:", saved_figs)

# ============================================================
# Phase 7: Sync to Google Drive & Final SHA-256 Manifest
# ============================================================
if os.path.exists("/content/drive/MyDrive"):
    shutil.copytree(PHASE4_DIR, DRIVE_P4, dirs_exist_ok=True)
    shutil.copytree(PHASE5_DIR, DRIVE_P5, dirs_exist_ok=True)
    shutil.copytree(FIG_DIR, DRIVE_FIG, dirs_exist_ok=True)
    print("Synced Phase 4, Phase 5, and Figures to Google Drive.")

all_manifest = {}
for folder in (PHASE4_DIR, PHASE5_DIR, FIG_DIR):
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            if fn.endswith("_manifest.json"):
                continue
            fp = os.path.join(root, fn)
            all_manifest[fp] = hashlib.sha256(open(fp, "rb").read()).hexdigest()

manifest_out = os.path.join(PHASE5_DIR, "final_sha256_manifest.json")
with open(manifest_out, "w", encoding="utf-8") as f:
    json.dump(all_manifest, f, indent=2)
print(f"Wrote {manifest_out} with {len(all_manifest)} files.")

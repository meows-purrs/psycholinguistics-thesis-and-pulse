#!/usr/bin/env python3
"""
Computational Psycholinguistics Analysis Pipeline for Dreaddit
==============================================================
Re-centers the M.Sc. Psychology thesis empirical narrative around first-person
singular pronoun usage (`lex_liwc_i`, LIWC "I") as the primary linguistic
marker of psychological stress, with:

  1. Input integrity audit & SHA-256 manifest (`outputs/manifest.json`)
  2. Primary cohort comparison (`Normal_Control` vs. `Stress`) with Welch's t,
     Hedges' g / Cohen's d (bootstrap 95% CIs), Mann-Whitney U, rank-biserial r,
     and Cliff's delta
  3. Subreddit & conceptual-domain analysis (Kruskal-Wallis H, epsilon-squared,
     Holm-adjusted pairwise Mann-Whitney U, plus within-subreddit Stress vs.
     Control contrasts focusing on `anxiety` and `ptsd`)
  4. Incremental & confounding checks (OLS with HC3 robust SEs, VIFs,
     subreddit fixed-effects sensitivity, and nested logistic regressions
     comparing McFadden pseudo-R^2, in-sample & 5-fold stratified CV AUC, LRTs)
  5. External depression & anxiety benchmark scaffold (strictly separated from
     empirical Dreaddit N = 2,838 findings)
  6. Publication-grade figures (300 DPI), tidy master summary CSV, individual
     tables, and a populated Jamovi verification checklist

Usage:
    /usr/bin/python3 dreaddit_liwc_i_analysis.py
    /usr/bin/python3 dreaddit_liwc_i_analysis.py --input path/to/dreaddit_jamovi_streamlined_ready.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure matplotlib uses a writable cache directory in sandboxed/restricted setups
if "MPLCONFIGDIR" not in os.environ:
    mpl_cache = Path("/tmp/matplotlib_cache_dreaddit")
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_cache)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import seaborn as sns
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS = [
    "post_id",
    "subreddit",
    "cohort_group",
    "label",
    "word_count",
    "absolutist_word_count",
    "absolutist_density",
    "lex_liwc_i",
    "sentiment",
    "social_karma",
    "social_num_comments",
]

PRIMARY_MARKERS = [
    "lex_liwc_i",
    "absolutist_density",
    "absolutist_word_count",
    "sentiment",
    "word_count",
]

SUBREDDIT_MARKERS = [
    "lex_liwc_i",
    "absolutist_density",
    "sentiment",
]

MARKER_LABELS = {
    "lex_liwc_i": 'LIWC "I" (1st-person singular)',
    "absolutist_density": "Absolutist word density",
    "absolutist_word_count": "Absolutist word count",
    "sentiment": "Sentiment score",
    "word_count": "Post word count",
}

# Conceptual domain mapping for standard Dreaddit subreddits
SUBREDDIT_DOMAIN_MAP = {
    "anxiety": "Anxiety / Trauma",
    "ptsd": "Anxiety / Trauma",
    "relationships": "Interpersonal",
    "domesticviolence": "Abuse / Violence",
    "survivorsofabuse": "Abuse / Violence",
    "assistance": "Financial / Material",
    "almosthomeless": "Financial / Material",
    "homeless": "Financial / Material",
    "food_pantry": "Financial / Material",
    "stress": "General Stress",
}

# Colorblind-safe Okabe-Ito inspired academic palette
PALETTE_COHORT = {
    "Normal_Control": "#2B6CB0",  # muted academic blue
    "Stress": "#C53030",          # muted academic crimson
}

PALETTE_DOMAIN = {
    "Anxiety / Trauma": "#C53030",
    "Interpersonal": "#805AD5",
    "Abuse / Violence": "#B7791F",
    "Financial / Material": "#2F855A",
    "General Stress": "#2B6CB0",
    "Other": "#4A5568",
}

DEFAULT_SEED = 20261225
DEFAULT_BOOTSTRAP_N = 5000
EXPECTED_N = 2838


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def map_domain(subreddit: str) -> str:
    """Map subreddit string to conceptual Dreaddit domain."""
    return SUBREDDIT_DOMAIN_MAP.get(str(subreddit).strip().lower(), "Other")


def configure_plot_style() -> None:
    """Set clean APA/journal-ready matplotlib styling."""
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def welch_ttest_full(x_stress: np.ndarray, x_control: np.ndarray) -> Dict[str, float]:
    """Compute Welch's independent-samples t-test with exact Welch-Satterthwaite df."""
    x1 = np.asarray(x_stress, dtype=float)
    x0 = np.asarray(x_control, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]

    n1, n0 = len(x1), len(x0)
    m1, m0 = float(np.mean(x1)), float(np.mean(x0))
    v1, v0 = float(np.var(x1, ddof=1)), float(np.var(x0, ddof=1))

    se_sq = (v1 / n1) + (v0 / n0)
    se = math.sqrt(se_sq)
    mean_diff = m1 - m0
    t_stat = mean_diff / se if se > 0 else np.nan

    denom = ((v1 / n1) ** 2) / (n1 - 1) + ((v0 / n0) ** 2) / (n0 - 1)
    df_welch = (se_sq ** 2) / denom if denom > 0 else np.nan
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df_welch)) if np.isfinite(t_stat) and np.isfinite(df_welch) else np.nan

    t_crit = float(stats.t.ppf(0.975, df_welch)) if np.isfinite(df_welch) else np.nan
    ci_low = mean_diff - t_crit * se if np.isfinite(t_crit) else np.nan
    ci_high = mean_diff + t_crit * se if np.isfinite(t_crit) else np.nan

    return {
        "mean_diff": mean_diff,
        "se_diff": se,
        "ci_diff_low": ci_low,
        "ci_diff_high": ci_high,
        "welch_t": float(t_stat),
        "welch_df": float(df_welch),
        "welch_p": p_val,
    }


def effect_sizes_point(x_stress: np.ndarray, x_control: np.ndarray) -> Dict[str, float]:
    """Compute Cohen's d (pooled SD), Hedges' g, and Glass's delta (Control SD)."""
    n1, n0 = len(x_stress), len(x_control)
    m1, m0 = np.mean(x_stress), np.mean(x_control)
    v1, v0 = np.var(x_stress, ddof=1), np.var(x_control, ddof=1)
    df_pooled = n1 + n0 - 2
    s_pooled = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df_pooled)
    cohens_d = (m1 - m0) / s_pooled if s_pooled > 0 else np.nan
    # Hedges (1981) small-sample bias correction J
    j_corr = 1.0 - (3.0 / (4.0 * df_pooled - 1.0)) if df_pooled > 1 else 1.0
    hedges_g = cohens_d * j_corr if np.isfinite(cohens_d) else np.nan
    glass_delta = (m1 - m0) / math.sqrt(v0) if v0 > 0 else np.nan
    return {
        "cohens_d": float(cohens_d),
        "hedges_g": float(hedges_g),
        "glass_delta": float(glass_delta),
    }


def mann_whitney_with_effects(x_stress: np.ndarray, x_control: np.ndarray) -> Dict[str, float]:
    """
    Compute Mann-Whitney U (Stress vs. Control), rank-biserial r, and Cliff's delta.
    Positive values indicate Stress > Control.
    """
    x1 = np.asarray(x_stress, dtype=float)
    x0 = np.asarray(x_control, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)

    res = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    u_stat = float(res.statistic)
    p_val = float(res.pvalue)

    # Rank-biserial r = 2U/(n1*n0) - 1 (equals Cliff's delta P(x1>x0) - P(x1<x0))
    rank_biserial_r = (2.0 * u_stat) / (n1 * n0) - 1.0

    # Exact verification of Cliff's delta via sorted binary search O((n1+n0) log n0)
    x0_sorted = np.sort(x0)
    n_greater = np.sum(np.searchsorted(x0_sorted, x1, side="left"))
    n_less = np.sum(n0 - np.searchsorted(x0_sorted, x1, side="right"))
    cliffs_delta = float((n_greater - n_less) / (n1 * n0))

    return {
        "mwu_u": u_stat,
        "mwu_p": p_val,
        "rank_biserial_r": float(rank_biserial_r),
        "cliffs_delta": cliffs_delta,
    }


def bootstrap_effect_cis(
    x_stress: np.ndarray,
    x_control: np.ndarray,
    n_boot: int = DEFAULT_BOOTSTRAP_N,
    seed: int = DEFAULT_SEED,
    batch_size: int = 500,
) -> Dict[str, float]:
    """
    Stratified percentile bootstrap 95% CIs for Cohen's d, Hedges' g, and
    Cliff's delta / rank-biserial r (batched for low memory footprint).
    """
    x1 = np.asarray(x_stress, dtype=float)
    x0 = np.asarray(x_control, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)
    df_pooled = n1 + n0 - 2
    j_corr = 1.0 - (3.0 / (4.0 * df_pooled - 1.0)) if df_pooled > 1 else 1.0

    rng = np.random.default_rng(seed)
    boot_d = np.empty(n_boot, dtype=float)
    boot_g = np.empty(n_boot, dtype=float)

    # Batched parametric-free resampling for d and g
    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        b = end - start
        idx1 = rng.integers(0, n1, size=(b, n1))
        idx0 = rng.integers(0, n0, size=(b, n0))
        s1 = x1[idx1]
        s0 = x0[idx0]
        m1 = s1.mean(axis=1)
        m0 = s0.mean(axis=1)
        v1 = s1.var(axis=1, ddof=1)
        v0 = s0.var(axis=1, ddof=1)
        sp = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df_pooled)
        d = np.where(sp > 0, (m1 - m0) / sp, np.nan)
        boot_d[start:end] = d
        boot_g[start:end] = d * j_corr

    # Fast bootstrap for Cliff's delta (using sorted arrays, capped if huge)
    n_boot_cliff = min(n_boot, 2000)
    boot_cliff = np.empty(n_boot_cliff, dtype=float)
    for i in range(n_boot_cliff):
        s1 = x1[rng.integers(0, n1, size=n1)]
        s0_sorted = np.sort(x0[rng.integers(0, n0, size=n0)])
        n_gt = np.sum(np.searchsorted(s0_sorted, s1, side="left"))
        n_lt = np.sum(n0 - np.searchsorted(s0_sorted, s1, side="right"))
        boot_cliff[i] = (n_gt - n_lt) / (n1 * n0)

    d_low, d_high = np.nanpercentile(boot_d, [2.5, 97.5])
    g_low, g_high = np.nanpercentile(boot_g, [2.5, 97.5])
    c_low, c_high = np.nanpercentile(boot_cliff, [2.5, 97.5])

    return {
        "cohens_d_ci_low": float(d_low),
        "cohens_d_ci_high": float(d_high),
        "hedges_g_ci_low": float(g_low),
        "hedges_g_ci_high": float(g_high),
        "cliffs_delta_ci_low": float(c_low),
        "cliffs_delta_ci_high": float(c_high),
        "n_boot_d_g": int(n_boot),
        "n_boot_cliff": int(n_boot_cliff),
    }


def summarize_series(s: pd.Series) -> Dict[str, float]:
    """Compute N, Mean, SD, Median, Q1, Q3, IQR."""
    vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return {
            "n": 0, "mean": np.nan, "sd": np.nan,
            "median": np.nan, "q1": np.nan, "q3": np.nan, "iqr": np.nan,
        }
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    return {
        "n": int(len(vals)),
        "mean": float(np.mean(vals)),
        "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
    }


def format_p(p: float) -> str:
    """Format p-value in APA style without leading operator '='."""
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "< .001"
    return f"{p:.3f}"


def format_p_eq(p: float) -> str:
    """Format p-value with leading '=' when >= .001 (e.g., 'p < .001', 'p = .006')."""
    if not np.isfinite(p):
        return "p = NA"
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}"


# ---------------------------------------------------------------------------
# Step 1: Audit & Freeze Input Integrity
# ---------------------------------------------------------------------------

def audit_and_freeze_input(input_path: Path, output_dir: Path, seed: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load CSV read-only, verify integrity, and write initial manifest.json."""
    print("\n" + "=" * 78)
    print("STEP 1: INPUT INTEGRITY AUDIT & MANIFEST FREEZE")
    print("=" * 78)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}\n"
            f"Place 'dreaddit_jamovi_streamlined_ready.csv' in the workspace or pass --input <path>."
        )

    file_size = input_path.stat().st_size
    checksum = sha256_file(input_path)
    df = pd.read_csv(input_path)

    # Check required columns
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        raise ValueError(f"Missing required columns in CSV: {missing_cols}")

    # Missingness and duplicates
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct_by_col = {col: round(100.0 * df[col].isna().mean(), 4) for col in df.columns}
    dup_post_ids = int(df.duplicated(subset=["post_id"], keep=False).sum())
    dup_post_id_extra_rows = int(df.duplicated(subset=["post_id"], keep="first").sum())
    dup_full_rows = int(df.duplicated(keep="first").sum())

    # Range / domain sanity checks
    numeric_checks = {
        "word_count_le_0": int((pd.to_numeric(df["word_count"], errors="coerce") <= 0).sum()),
        "absolutist_word_count_lt_0": int((pd.to_numeric(df["absolutist_word_count"], errors="coerce") < 0).sum()),
        "absolutist_density_lt_0": int((pd.to_numeric(df["absolutist_density"], errors="coerce") < 0).sum()),
        "lex_liwc_i_lt_0": int((pd.to_numeric(df["lex_liwc_i"], errors="coerce") < 0).sum()),
        "lex_liwc_i_gt_100": int((pd.to_numeric(df["lex_liwc_i"], errors="coerce") > 100).sum()),
        "social_karma_lt_0": int((pd.to_numeric(df["social_karma"], errors="coerce") < 0).sum()),
        "social_num_comments_lt_0": int((pd.to_numeric(df["social_num_comments"], errors="coerce") < 0).sum()),
    }

    # Unit inference check (percentage 0-100 vs. proportion 0-1) using non-zero rows
    liwc_max = float(df["lex_liwc_i"].max())
    abs_dens_max = float(df["absolutist_density"].max())
    nz_mask = (df["absolutist_word_count"] > 0) & (df["word_count"] > 0)
    raw_ratio_nz = df.loc[nz_mask, "absolutist_word_count"] / df.loc[nz_mask, "word_count"]
    ratio_diff_prop = float(np.nanmedian(np.abs(df.loc[nz_mask, "absolutist_density"] - raw_ratio_nz)))
    ratio_diff_pct = float(np.nanmedian(np.abs(df.loc[nz_mask, "absolutist_density"] - 100.0 * raw_ratio_nz)))
    abs_density_unit = (
        "percentage (0-100)" if ratio_diff_pct < ratio_diff_prop else "proportion (0-1)"
    )
    liwc_unit = "percentage (0-100)" if liwc_max > 1.0 else "proportion (0-1) [verify!]"

    # Zero-inflation diagnostic
    zero_pct_liwc = round(100.0 * (pd.to_numeric(df["lex_liwc_i"], errors="coerce") == 0).mean(), 2)
    zero_cnt_liwc = int((pd.to_numeric(df["lex_liwc_i"], errors="coerce") == 0).sum())
    zero_pct_abs = round(100.0 * (pd.to_numeric(df["absolutist_word_count"], errors="coerce") == 0).mean(), 2)
    zero_cnt_abs = int((pd.to_numeric(df["absolutist_word_count"], errors="coerce") == 0).sum())
    unique_post_ids = int(df["post_id"].nunique())

    # Label vs. cohort_group alignment
    crosstab = pd.crosstab(df["label"].astype(str), df["cohort_group"].astype(str), dropna=False)
    unique_labels = sorted(df["label"].dropna().unique().tolist())
    unique_cohorts = sorted(df["cohort_group"].dropna().unique().tolist())
    label_cohort_pairs = (
        df[["label", "cohort_group"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["label", "cohort_group"])
        .to_dict(orient="records")
    )
    is_bijection = (
        len(label_cohort_pairs) == len(unique_labels) == len(unique_cohorts)
    )

    # Check if expected cohort labels exist
    expected_cohorts = {"Normal_Control", "Stress"}
    missing_cohorts = sorted(list(expected_cohorts - set(map(str, unique_cohorts))))
    if missing_cohorts:
        raise ValueError(
            f"Expected cohort_group values {sorted(expected_cohorts)}, found {unique_cohorts}. "
            f"Missing: {missing_cohorts}"
        )

    # Subreddit distribution
    sub_counts = (
        df.groupby("subreddit", dropna=False)
        .agg(
            n=("post_id", "count"),
            n_stress=("label", lambda s: int((pd.to_numeric(s, errors="coerce") == 1).sum())),
            n_control=("label", lambda s: int((pd.to_numeric(s, errors="coerce") == 0).sum())),
            pct_stress=("label", lambda s: round(100.0 * (pd.to_numeric(s, errors="coerce") == 1).mean(), 2)),
        )
        .sort_values("n", ascending=False)
        .reset_index()
    )

    # Explicit integrity warnings
    audit_warnings: List[str] = []
    if len(df) != EXPECTED_N:
        audit_warnings.append(f"Row count is {len(df)}, expected {EXPECTED_N}.")
    if sum(missing_by_col.values()) > 0:
        audit_warnings.append(f"Missing values detected: {sum(missing_by_col.values())} total cells.")
    if dup_post_id_extra_rows > 0:
        audit_warnings.append(f"Duplicate post_id rows detected: {dup_post_id_extra_rows} extra rows ({dup_post_ids} rows involved).")
    if not is_bijection:
        audit_warnings.append("label and cohort_group are NOT a strict 1-to-1 bijection!")
    if numeric_checks["word_count_le_0"] > 0:
        audit_warnings.append(f"{numeric_checks['word_count_le_0']} rows have word_count <= 0.")

    # Print audit summary
    print(f"Input file           : {input_path.resolve()}")
    print(f"File size (bytes)    : {file_size:,}")
    print(f"SHA-256 checksum     : {checksum}")
    print(f"Rows x Columns       : {len(df):,} x {df.shape[1]} (expected N={EXPECTED_N:,})")
    print(f"Missing cells total  : {sum(missing_by_col.values())}")
    print(f"Unique post_id       : {unique_post_ids:,} unique posts across {len(df):,} segments")
    print(f"Duplicate post_id    : {dup_post_id_extra_rows} extra rows ({dup_post_ids} rows sharing an ID)")
    print(f"Duplicate full rows  : {dup_full_rows}")
    print(f"label x cohort align : {'PERFECT 1:1 BIJECTION' if is_bijection else 'MISALIGNED!'}")
    print(f"lex_liwc_i scale     : {liwc_unit} (min={df['lex_liwc_i'].min():.4f}, max={liwc_max:.4f}; zeros={zero_cnt_liwc}, {zero_pct_liwc:.1f}%)")
    print(f"absolutist_dens scale: {abs_density_unit} (min={df['absolutist_density'].min():.4f}, max={abs_dens_max:.4f}; zeros={zero_cnt_abs}, {zero_pct_abs:.1f}%)")
    if extra_cols:
        print(f"Extra columns        : {extra_cols}")
    if audit_warnings:
        print("WARNINGS:")
        for w in audit_warnings:
            print(f"  [!] {w}")
    else:
        print("Audit status         : PASS (no anomalies detected)")

    print("\nlabel x cohort_group crosstab:")
    print(crosstab.to_string())
    print("\nSubreddit breakdown:")
    print(sub_counts.to_string(index=False))

    # Build manifest dictionary
    manifest: Dict[str, Any] = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script_path": str(Path(__file__).resolve()),
        "input_file": {
            "path": str(input_path.resolve()),
            "size_bytes": file_size,
            "sha256": checksum,
            "modified_by_script": False,
        },
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
            "random_seed": seed,
            "bootstrap_iterations": DEFAULT_BOOTSTRAP_N,
        },
        "integrity_audit": {
            "row_count": int(len(df)),
            "expected_row_count": EXPECTED_N,
            "row_count_matches_expected": bool(len(df) == EXPECTED_N),
            "column_count": int(df.shape[1]),
            "columns": list(df.columns),
            "extra_columns": extra_cols,
            "missing_counts_by_column": missing_by_col,
            "missing_pct_by_column": missing_pct_by_col,
            "total_missing_cells": int(sum(missing_by_col.values())),
            "unique_post_ids": unique_post_ids,
            "duplicate_post_id_extra_rows": dup_post_id_extra_rows,
            "duplicate_post_id_rows_involved": dup_post_ids,
            "duplicate_full_rows": dup_full_rows,
            "zero_inflation": {
                "lex_liwc_i_zero_count": zero_cnt_liwc,
                "lex_liwc_i_zero_pct": zero_pct_liwc,
                "absolutist_zero_count": zero_cnt_abs,
                "absolutist_zero_pct": zero_pct_abs,
            },
            "label_cohort_bijection": bool(is_bijection),
            "label_cohort_pairs": label_cohort_pairs,
            "label_cohort_crosstab": crosstab.to_dict(),
            "numeric_sanity_checks": numeric_checks,
            "inferred_units": {
                "lex_liwc_i": liwc_unit,
                "absolutist_density": abs_density_unit,
                "abs_density_median_abs_diff_vs_proportion": ratio_diff_prop,
                "abs_density_median_abs_diff_vs_pct": ratio_diff_pct,
            },
            "subreddit_counts": sub_counts.to_dict(orient="records"),
            "warnings": audit_warnings,
        },
        "outputs": {},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nSaved manifest -> {manifest_path}")

    # Return an in-memory working copy with conceptual domain added (input CSV untouched)
    df_work = df.copy()
    df_work["label"] = pd.to_numeric(df_work["label"], errors="coerce")
    df_work["cohort_group"] = df_work["cohort_group"].astype(str).str.strip()
    df_work["subreddit"] = df_work["subreddit"].astype(str).str.strip()
    df_work["domain"] = df_work["subreddit"].map(map_domain)

    return df_work, manifest


# ---------------------------------------------------------------------------
# Step 2: Primary Cohort Analysis (Normal_Control vs. Stress)
# ---------------------------------------------------------------------------

def run_primary_cohort_analysis(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Compare Normal_Control vs. Stress across the 5 core linguistic/text markers."""
    print("\n" + "=" * 78)
    print("STEP 2: PRIMARY COHORT ANALYSIS (Normal_Control vs. Stress)")
    print("=" * 78)

    df_ctrl = df[df["cohort_group"] == "Normal_Control"]
    df_str = df[df["cohort_group"] == "Stress"]

    rows: List[Dict[str, Any]] = []
    for idx, var in enumerate(PRIMARY_MARKERS):
        s_ctrl = pd.to_numeric(df_ctrl[var], errors="coerce").dropna()
        s_str = pd.to_numeric(df_str[var], errors="coerce").dropna()

        desc_ctrl = summarize_series(s_ctrl)
        desc_str = summarize_series(s_str)
        welch = welch_ttest_full(s_str.to_numpy(), s_ctrl.to_numpy())
        eff = effect_sizes_point(s_str.to_numpy(), s_ctrl.to_numpy())
        mwu = mann_whitney_with_effects(s_str.to_numpy(), s_ctrl.to_numpy())
        cis = bootstrap_effect_cis(
            s_str.to_numpy(),
            s_ctrl.to_numpy(),
            n_boot=DEFAULT_BOOTSTRAP_N,
            seed=seed + idx * 101,
        )

        rows.append({
            "variable": var,
            "label": MARKER_LABELS.get(var, var),
            "n_control": desc_ctrl["n"],
            "mean_control": desc_ctrl["mean"],
            "sd_control": desc_ctrl["sd"],
            "median_control": desc_ctrl["median"],
            "q1_control": desc_ctrl["q1"],
            "q3_control": desc_ctrl["q3"],
            "iqr_control": desc_ctrl["iqr"],
            "n_stress": desc_str["n"],
            "mean_stress": desc_str["mean"],
            "sd_stress": desc_str["sd"],
            "median_stress": desc_str["median"],
            "q1_stress": desc_str["q1"],
            "q3_stress": desc_str["q3"],
            "iqr_stress": desc_str["iqr"],
            "mean_diff_stress_minus_control": welch["mean_diff"],
            "ci_diff_low": welch["ci_diff_low"],
            "ci_diff_high": welch["ci_diff_high"],
            "welch_t": welch["welch_t"],
            "welch_df": welch["welch_df"],
            "welch_p": welch["welch_p"],
            "cohens_d": eff["cohens_d"],
            "cohens_d_ci_low": cis["cohens_d_ci_low"],
            "cohens_d_ci_high": cis["cohens_d_ci_high"],
            "hedges_g": eff["hedges_g"],
            "hedges_g_ci_low": cis["hedges_g_ci_low"],
            "hedges_g_ci_high": cis["hedges_g_ci_high"],
            "glass_delta": eff["glass_delta"],
            "mwu_u": mwu["mwu_u"],
            "mwu_p": mwu["mwu_p"],
            "rank_biserial_r": mwu["rank_biserial_r"],
            "cliffs_delta": mwu["cliffs_delta"],
            "cliffs_delta_ci_low": cis["cliffs_delta_ci_low"],
            "cliffs_delta_ci_high": cis["cliffs_delta_ci_high"],
        })

    res_df = pd.DataFrame(rows)
    res_df["welch_p_holm"] = multipletests(res_df["welch_p"], method="holm")[1]
    res_df["mwu_p_holm"] = multipletests(res_df["mwu_p"], method="holm")[1]
    res_df["abs_hedges_g"] = res_df["hedges_g"].abs()
    res_df["effect_rank_g"] = res_df["abs_hedges_g"].rank(ascending=False, method="min").astype(int)
    res_df["abs_cliffs_delta"] = res_df["cliffs_delta"].abs()
    res_df["effect_rank_delta"] = res_df["abs_cliffs_delta"].rank(ascending=False, method="min").astype(int)

    # Report concisely
    display_cols = [
        "variable", "mean_control", "sd_control", "mean_stress", "sd_stress",
        "welch_t", "welch_df", "welch_p", "hedges_g", "hedges_g_ci_low",
        "hedges_g_ci_high", "cliffs_delta", "effect_rank_g",
    ]
    print(res_df[display_cols].sort_values("effect_rank_g").to_string(index=False))

    lead_g = res_df.sort_values("abs_hedges_g", ascending=False).iloc[0]
    lead_d = res_df.sort_values("abs_cliffs_delta", ascending=False).iloc[0]
    print(
        f"\nLargest parametric effect size (|Hedges' g|) : {lead_g['variable']} "
        f"(g = {lead_g['hedges_g']:.3f}, 95% CI [{lead_g['hedges_g_ci_low']:.3f}, {lead_g['hedges_g_ci_high']:.3f}])"
    )
    print(
        f"Largest nonparametric effect size (|Cliff's d|): {lead_d['variable']} "
        f"(delta = {lead_d['cliffs_delta']:.3f}, 95% CI [{lead_d['cliffs_delta_ci_low']:.3f}, {lead_d['cliffs_delta_ci_high']:.3f}])"
    )
    if lead_g["variable"] == "lex_liwc_i" and lead_d["variable"] == "lex_liwc_i":
        print("CONFIRMED: lex_liwc_i leads on BOTH parametric (Hedges' g) and nonparametric (Cliff's delta) effect sizes.")
    else:
        print(
            f"NOTE: Verify ranking — |g| leader is '{lead_g['variable']}', "
            f"|Cliff's delta| leader is '{lead_d['variable']}'."
        )

    return res_df


# ---------------------------------------------------------------------------
# Step 3: Subreddit & Domain-Level Comparison
# ---------------------------------------------------------------------------

def run_subreddit_analysis(df: pd.DataFrame, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compare lex_liwc_i, absolutist_density, and sentiment across subreddits:
      - Subreddit descriptives
      - Kruskal-Wallis H + epsilon-squared
      - Holm-adjusted pairwise Mann-Whitney U tests
      - Within-subreddit Stress vs. Control contrasts (highlighting anxiety & ptsd)
    """
    print("\n" + "=" * 78)
    print("STEP 3: SUBREDDIT & DOMAIN-LEVEL COMPARISON")
    print("=" * 78)

    subreddits = sorted(df["subreddit"].unique().tolist())

    # 3a. Descriptives per subreddit
    desc_rows: List[Dict[str, Any]] = []
    for sub in subreddits:
        sub_df = df[df["subreddit"] == sub]
        row: Dict[str, Any] = {
            "subreddit": sub,
            "domain": map_domain(sub),
            "n_total": int(len(sub_df)),
            "n_control": int((sub_df["cohort_group"] == "Normal_Control").sum()),
            "n_stress": int((sub_df["cohort_group"] == "Stress").sum()),
            "pct_stress": float(100.0 * (sub_df["cohort_group"] == "Stress").mean()),
        }
        for var in SUBREDDIT_MARKERS:
            st = summarize_series(sub_df[var])
            for k, v in st.items():
                row[f"{var}_{k}"] = v
        desc_rows.append(row)
    desc_df = pd.DataFrame(desc_rows).sort_values("lex_liwc_i_mean", ascending=False).reset_index(drop=True)

    # 3b. Kruskal-Wallis H and epsilon-squared
    kw_rows: List[Dict[str, Any]] = []
    pairwise_rows: List[Dict[str, Any]] = []

    for var in SUBREDDIT_MARKERS:
        groups = []
        valid_subs = []
        for sub in subreddits:
            vals = pd.to_numeric(df.loc[df["subreddit"] == sub, var], errors="coerce").dropna().to_numpy()
            if len(vals) > 0:
                groups.append(vals)
                valid_subs.append(sub)

        h_stat, p_val = stats.kruskal(*groups)
        k = len(groups)
        n_tot = sum(len(g) for g in groups)
        # Epsilon-squared (Tomczak & Tomczak, 2014): (H - k + 1) / (N - k)
        eps_sq_raw = (h_stat - k + 1) / (n_tot - k)
        eps_sq = max(0.0, float(eps_sq_raw))

        kw_rows.append({
            "variable": var,
            "label": MARKER_LABELS.get(var, var),
            "k_groups": int(k),
            "n_total": int(n_tot),
            "kruskal_h": float(h_stat),
            "df": int(k - 1),
            "p_value": float(p_val),
            "epsilon_squared_raw": float(eps_sq_raw),
            "epsilon_squared": eps_sq,
        })

        # All pairwise Mann-Whitney U tests with Holm adjustment within each variable
        pair_buf: List[Dict[str, Any]] = []
        for i in range(len(valid_subs)):
            for j in range(i + 1, len(valid_subs)):
                s1, s2 = valid_subs[i], valid_subs[j]
                g1, g2 = groups[i], groups[j]
                mwu = mann_whitney_with_effects(g1, g2)
                pair_buf.append({
                    "variable": var,
                    "group_1": s1,
                    "group_2": s2,
                    "domain_1": map_domain(s1),
                    "domain_2": map_domain(s2),
                    "n_1": int(len(g1)),
                    "n_2": int(len(g2)),
                    "mean_1": float(np.mean(g1)),
                    "mean_2": float(np.mean(g2)),
                    "median_1": float(np.median(g1)),
                    "median_2": float(np.median(g2)),
                    "mean_diff_1_minus_2": float(np.mean(g1) - np.mean(g2)),
                    "mwu_u": mwu["mwu_u"],
                    "p_raw": mwu["mwu_p"],
                    "rank_biserial_r": mwu["rank_biserial_r"],
                    "cliffs_delta": mwu["cliffs_delta"],
                })
        pair_df_var = pd.DataFrame(pair_buf)
        pair_df_var["p_holm"] = multipletests(pair_df_var["p_raw"], method="holm")[1]
        pair_df_var["sig_holm_05"] = pair_df_var["p_holm"] < 0.05
        pairwise_rows.extend(pair_df_var.to_dict(orient="records"))

    kw_df = pd.DataFrame(kw_rows)
    pairwise_df = pd.DataFrame(pairwise_rows)

    print("Kruskal-Wallis omnibus tests across subreddits:")
    print(kw_df[["variable", "k_groups", "kruskal_h", "df", "p_value", "epsilon_squared"]].to_string(index=False))

    print("\nSubreddit descriptives (sorted by mean lex_liwc_i):")
    show_desc = [
        "subreddit", "domain", "n_total", "pct_stress",
        "lex_liwc_i_mean", "lex_liwc_i_sd",
        "absolutist_density_mean", "absolutist_density_sd",
        "sentiment_mean",
    ]
    print(desc_df[show_desc].to_string(index=False))

    # Highlight anxiety & ptsd pairwise contrasts on lex_liwc_i
    anx_ptsd_pairs = pairwise_df[
        (pairwise_df["variable"] == "lex_liwc_i")
        & (
            pairwise_df["group_1"].str.lower().isin(["anxiety", "ptsd"])
            | pairwise_df["group_2"].str.lower().isin(["anxiety", "ptsd"])
        )
    ].sort_values("p_holm")
    print("\nKey Holm-adjusted pairwise contrasts involving anxiety / ptsd (lex_liwc_i):")
    print(
        anx_ptsd_pairs[
            ["group_1", "group_2", "mean_diff_1_minus_2", "cliffs_delta", "p_raw", "p_holm", "sig_holm_05"]
        ].head(12).to_string(index=False)
    )

    # 3c. Within-subreddit Stress vs. Control contrasts
    within_rows: List[Dict[str, Any]] = []
    for idx_s, sub in enumerate(subreddits):
        sub_df = df[df["subreddit"] == sub]
        s_str = sub_df[sub_df["cohort_group"] == "Stress"]
        s_ctrl = sub_df[sub_df["cohort_group"] == "Normal_Control"]
        if len(s_str) < 5 or len(s_ctrl) < 5:
            continue
        for idx_v, var in enumerate(SUBREDDIT_MARKERS):
            x1 = pd.to_numeric(s_str[var], errors="coerce").dropna().to_numpy()
            x0 = pd.to_numeric(s_ctrl[var], errors="coerce").dropna().to_numpy()
            if len(x1) < 5 or len(x0) < 5:
                continue
            welch = welch_ttest_full(x1, x0)
            eff = effect_sizes_point(x1, x0)
            mwu = mann_whitney_with_effects(x1, x0)
            cis = bootstrap_effect_cis(
                x1, x0, n_boot=3000, seed=seed + 10000 + idx_s * 31 + idx_v * 7
            )
            within_rows.append({
                "subreddit": sub,
                "domain": map_domain(sub),
                "is_clinical_proxy": sub.lower() in {"anxiety", "ptsd"},
                "variable": var,
                "n_control": int(len(x0)),
                "n_stress": int(len(x1)),
                "mean_control": float(np.mean(x0)),
                "sd_control": float(np.std(x0, ddof=1)),
                "mean_stress": float(np.mean(x1)),
                "sd_stress": float(np.std(x1, ddof=1)),
                "median_control": float(np.median(x0)),
                "median_stress": float(np.median(x1)),
                "mean_diff": welch["mean_diff"],
                "welch_t": welch["welch_t"],
                "welch_df": welch["welch_df"],
                "welch_p": welch["welch_p"],
                "hedges_g": eff["hedges_g"],
                "hedges_g_ci_low": cis["hedges_g_ci_low"],
                "hedges_g_ci_high": cis["hedges_g_ci_high"],
                "mwu_u": mwu["mwu_u"],
                "mwu_p": mwu["mwu_p"],
                "cliffs_delta": mwu["cliffs_delta"],
                "cliffs_delta_ci_low": cis["cliffs_delta_ci_low"],
                "cliffs_delta_ci_high": cis["cliffs_delta_ci_high"],
            })

    within_df = pd.DataFrame(within_rows)
    if not within_df.empty:
        # Holm adjustment separately within each variable across subreddits
        within_df["welch_p_holm"] = np.nan
        within_df["mwu_p_holm"] = np.nan
        for var in SUBREDDIT_MARKERS:
            mask = within_df["variable"] == var
            if mask.any():
                within_df.loc[mask, "welch_p_holm"] = multipletests(
                    within_df.loc[mask, "welch_p"], method="holm"
                )[1]
                within_df.loc[mask, "mwu_p_holm"] = multipletests(
                    within_df.loc[mask, "mwu_p"], method="holm"
                )[1]

        print("\nWithin-subreddit Stress vs. Control contrasts (lex_liwc_i):")
        w_i = within_df[within_df["variable"] == "lex_liwc_i"].sort_values("hedges_g", ascending=False)
        print(
            w_i[[
                "subreddit", "is_clinical_proxy", "n_control", "n_stress",
                "mean_control", "mean_stress", "welch_t", "welch_p_holm",
                "hedges_g", "hedges_g_ci_low", "hedges_g_ci_high", "cliffs_delta",
            ]].to_string(index=False)
        )

    return desc_df, kw_df, pairwise_df, within_df


# ---------------------------------------------------------------------------
# Step 4: Incremental & Confounding Checks (OLS HC3 + Logistic Regression)
# ---------------------------------------------------------------------------

def _tidy_ols_result(model: Any, model_name: str) -> pd.DataFrame:
    """Extract tidy table from a statsmodels OLS regression fit (with HC3 SEs)."""
    ci = model.conf_int()
    rows = []
    for term in model.params.index:
        rows.append({
            "model": model_name,
            "term": term,
            "coef": float(model.params[term]),
            "se_hc3": float(model.bse[term]),
            "t_or_z": float(model.tvalues[term]),
            "p_value": float(model.pvalues[term]),
            "ci_low": float(ci.loc[term, 0]),
            "ci_high": float(ci.loc[term, 1]),
            "n_obs": int(model.nobs),
            "r_squared": float(model.rsquared),
            "adj_r_squared": float(model.rsquared_adj),
        })
    return pd.DataFrame(rows)


def run_regression_and_logistic_checks(
    df: pd.DataFrame, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Fit:
      - OLS predicting lex_liwc_i with HC3 robust SEs (4 models + VIFs)
      - Nested logistic regressions predicting label (M1–M5), with McFadden
        pseudo-R^2, in-sample AUC, 5-fold stratified CV AUC, ORs, and LRTs.
    """
    print("\n" + "=" * 78)
    print("STEP 4: INCREMENTAL & CONFOUNDING CHECKS (OLS HC3 + LOGISTIC)")
    print("=" * 78)

    model_cols = [
        "post_id", "label", "lex_liwc_i", "absolutist_density",
        "sentiment", "word_count", "social_karma", "social_num_comments", "subreddit",
    ]
    dm = df[model_cols].copy()
    for c in model_cols[1:-1]:
        dm[c] = pd.to_numeric(dm[c], errors="coerce")
    dm = dm.dropna().reset_index(drop=True)
    dm["label"] = dm["label"].astype(int)

    # Log-transformed skewed covariates for sensitivity check
    dm["log1p_word_count"] = np.log1p(np.clip(dm["word_count"], 0, None))
    dm["log1p_karma_clipped"] = np.log1p(np.clip(dm["social_karma"], 0, None))
    dm["log1p_comments"] = np.log1p(np.clip(dm["social_num_comments"], 0, None))

    # Standardized columns for comparable betas / ORs per 1 SD
    std_cols = ["lex_liwc_i", "absolutist_density", "sentiment", "word_count", "social_karma", "social_num_comments"]
    for c in std_cols:
        sd = dm[c].std(ddof=1)
        dm[f"z_{c}"] = (dm[c] - dm[c].mean()) / sd if sd > 0 else 0.0

    # --- 4a. OLS predicting lex_liwc_i (HC3 robust SEs) ---
    m_ols1 = smf.ols("lex_liwc_i ~ label", data=dm).fit(cov_type="HC3")
    m_ols2 = smf.ols(
        "lex_liwc_i ~ label + word_count + absolutist_density + sentiment + social_karma + social_num_comments",
        data=dm,
    ).fit(cov_type="HC3")
    m_ols3_std = smf.ols(
        "z_lex_liwc_i ~ label + z_word_count + z_absolutist_density + z_sentiment + z_social_karma + z_social_num_comments",
        data=dm,
    ).fit(cov_type="HC3")
    m_ols4_fe = smf.ols(
        "lex_liwc_i ~ label + word_count + absolutist_density + sentiment + social_karma + social_num_comments + C(subreddit)",
        data=dm,
    ).fit(cov_type="HC3")
    m_ols5_log = smf.ols(
        "lex_liwc_i ~ label + log1p_word_count + absolutist_density + sentiment + log1p_karma_clipped + log1p_comments",
        data=dm,
    ).fit(cov_type="HC3")
    m_ols6_cluster = smf.ols(
        "lex_liwc_i ~ label + word_count + absolutist_density + sentiment + social_karma + social_num_comments",
        data=dm,
    ).fit(cov_type="cluster", cov_kwds={"groups": dm["post_id"]})

    ols_df = pd.concat([
        _tidy_ols_result(m_ols1, "OLS_1_Unadjusted"),
        _tidy_ols_result(m_ols2, "OLS_2_Covariates_Raw"),
        _tidy_ols_result(m_ols3_std, "OLS_3_Covariates_Standardized"),
        _tidy_ols_result(m_ols4_fe, "OLS_4_Covariates_Plus_SubredditFE"),
        _tidy_ols_result(m_ols5_log, "OLS_5_Covariates_LogTransformed"),
        _tidy_ols_result(m_ols6_cluster, "OLS_6_Covariates_ClusteredByPostID"),
    ], ignore_index=True)

    # VIF diagnostics for OLS_2 predictors
    vif_vars = ["label", "word_count", "absolutist_density", "sentiment", "social_karma", "social_num_comments"]
    X_vif = sm.add_constant(dm[vif_vars])
    vif_rows = []
    for i, col in enumerate(X_vif.columns):
        if col == "const":
            continue
        vif_rows.append({
            "predictor": col,
            "vif": float(variance_inflation_factor(X_vif.to_numpy(dtype=float), i)),
        })
    vif_df = pd.DataFrame(vif_rows)

    print(f"Complete-case regression N = {len(dm):,} (dropped {len(df) - len(dm)} rows with missing covariates)")
    print("\nOLS HC3 summary — `label` coefficient across specifications:")
    label_rows = ols_df[ols_df["term"] == "label"][
        ["model", "coef", "se_hc3", "t_or_z", "p_value", "ci_low", "ci_high", "r_squared", "adj_r_squared"]
    ]
    print(label_rows.to_string(index=False))

    print("\nOLS_2 full coefficients (HC3 robust SEs):")
    print(
        ols_df[ols_df["model"] == "OLS_2_Covariates_Raw"][
            ["term", "coef", "se_hc3", "t_or_z", "p_value", "ci_low", "ci_high"]
        ].to_string(index=False)
    )
    print("\nMulticollinearity VIFs (OLS_2):")
    print(vif_df.to_string(index=False))

    # --- 4b. Spearman correlation matrix ---
    corr_vars = ["label", "lex_liwc_i", "absolutist_density", "sentiment", "word_count", "social_karma", "social_num_comments"]
    corr_df = dm[corr_vars].corr(method="spearman").reset_index().rename(columns={"index": "variable"})

    # --- 4c. Logistic Regression predicting label ---
    specs = [
        ("Logit_M1_LIWC_I_Only", ["lex_liwc_i"]),
        ("Logit_M2_Absolutist_Only", ["absolutist_density"]),
        ("Logit_M3_LIWC_I_Plus_Absolutist", ["lex_liwc_i", "absolutist_density"]),
        (
            "Logit_M4_Full_With_LIWC_I",
            ["lex_liwc_i", "absolutist_density", "sentiment", "word_count", "social_karma", "social_num_comments"],
        ),
        (
            "Logit_M5_Full_Without_LIWC_I",
            ["absolutist_density", "sentiment", "word_count", "social_karma", "social_num_comments"],
        ),
    ]

    y = dm["label"].to_numpy(dtype=int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    logit_models: Dict[str, Any] = {}
    cv_probs: Dict[str, np.ndarray] = {}
    logit_summary_rows: List[Dict[str, Any]] = []
    logit_coef_rows: List[Dict[str, Any]] = []

    for name, cols in specs:
        X_raw = sm.add_constant(dm[cols])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_raw = sm.Logit(y, X_raw).fit(disp=False, maxiter=200)
        logit_models[name] = fit_raw

        # Standardized logit for OR per 1 SD
        z_cols = [f"z_{c}" for c in cols]
        X_z = sm.add_constant(dm[z_cols])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_z = sm.Logit(y, X_z).fit(disp=False, maxiter=200)

        p_in = fit_raw.predict(X_raw).to_numpy()
        auc_in = float(roc_auc_score(y, p_in))

        # 5-fold stratified CV out-of-fold probabilities & AUC
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(penalty=None, max_iter=1000, solver="lbfgs")),
        ])
        oof_p = cross_val_predict(pipe, dm[cols].to_numpy(dtype=float), y, cv=skf, method="predict_proba")[:, 1]
        cv_probs[name] = oof_p
        auc_cv_oof = float(roc_auc_score(y, oof_p))

        # Fold-level AUC mean & SD
        fold_aucs = []
        for tr_idx, va_idx in skf.split(dm[cols], y):
            pipe.fit(dm[cols].iloc[tr_idx].to_numpy(dtype=float), y[tr_idx])
            va_p = pipe.predict_proba(dm[cols].iloc[va_idx].to_numpy(dtype=float))[:, 1]
            fold_aucs.append(float(roc_auc_score(y[va_idx], va_p)))

        mcfadden_r2 = float(1.0 - (fit_raw.llf / fit_raw.llnull))
        logit_summary_rows.append({
            "model": name,
            "predictors": ", ".join(cols),
            "n_obs": int(fit_raw.nobs),
            "k_predictors": int(len(cols)),
            "llf": float(fit_raw.llf),
            "llnull": float(fit_raw.llnull),
            "mcfadden_r2": mcfadden_r2,
            "aic": float(fit_raw.aic),
            "bic": float(fit_raw.bic),
            "auc_in_sample": auc_in,
            "auc_cv5_oof": auc_cv_oof,
            "auc_cv5_mean": float(np.mean(fold_aucs)),
            "auc_cv5_sd": float(np.std(fold_aucs, ddof=1)),
        })

        ci_raw = fit_raw.conf_int()
        ci_z = fit_z.conf_int()
        for term in fit_raw.params.index:
            z_term = "const" if term == "const" else f"z_{term}"
            logit_coef_rows.append({
                "model": name,
                "term": term,
                "coef_raw": float(fit_raw.params[term]),
                "se_raw": float(fit_raw.bse[term]),
                "z_stat": float(fit_raw.tvalues[term]),
                "p_value": float(fit_raw.pvalues[term]),
                "or_raw": float(np.exp(fit_raw.params[term])),
                "or_raw_ci_low": float(np.exp(ci_raw.loc[term, 0])),
                "or_raw_ci_high": float(np.exp(ci_raw.loc[term, 1])),
                "or_per_1sd": float(np.exp(fit_z.params[z_term])) if term != "const" else np.nan,
                "or_1sd_ci_low": float(np.exp(ci_z.loc[z_term, 0])) if term != "const" else np.nan,
                "or_1sd_ci_high": float(np.exp(ci_z.loc[z_term, 1])) if term != "const" else np.nan,
            })

    logit_summary_df = pd.DataFrame(logit_summary_rows)
    logit_coefs_df = pd.DataFrame(logit_coef_rows)

    # Likelihood ratio tests (nested comparisons)
    def lrt(full_name: str, reduced_name: str, interpretation: str) -> Dict[str, Any]:
        m_full = logit_models[full_name]
        m_red = logit_models[reduced_name]
        lr_stat = float(2.0 * (m_full.llf - m_red.llf))
        df_diff = int(m_full.df_model - m_red.df_model)
        p_val = float(stats.chi2.sf(lr_stat, df_diff))
        d_mcfadden = float((1.0 - m_full.llf / m_full.llnull) - (1.0 - m_red.llf / m_red.llnull))
        d_auc_cv = float(
            logit_summary_df.loc[logit_summary_df["model"] == full_name, "auc_cv5_oof"].iloc[0]
            - logit_summary_df.loc[logit_summary_df["model"] == reduced_name, "auc_cv5_oof"].iloc[0]
        )
        return {
            "full_model": full_name,
            "reduced_model": reduced_name,
            "lrt_chi2": lr_stat,
            "df_diff": df_diff,
            "p_value": p_val,
            "delta_mcfadden_r2": d_mcfadden,
            "delta_auc_cv5_oof": d_auc_cv,
            "interpretation": interpretation,
        }

    lrt_results = [
        lrt(
            "Logit_M3_LIWC_I_Plus_Absolutist",
            "Logit_M2_Absolutist_Only",
            "Incremental gain of adding lex_liwc_i over absolutist_density alone",
        ),
        lrt(
            "Logit_M3_LIWC_I_Plus_Absolutist",
            "Logit_M1_LIWC_I_Only",
            "Incremental gain of adding absolutist_density over lex_liwc_i alone",
        ),
        lrt(
            "Logit_M4_Full_With_LIWC_I",
            "Logit_M5_Full_Without_LIWC_I",
            "Incremental gain of adding lex_liwc_i over ALL covariates",
        ),
    ]

    # Paired bootstrap test for Delta AUC (CV out-of-fold): M1 vs M2
    rng = np.random.default_rng(seed + 555)
    p1 = cv_probs["Logit_M1_LIWC_I_Only"]
    p2 = cv_probs["Logit_M2_Absolutist_Only"]
    auc_diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), size=len(y))
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        auc_diffs.append(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p2[idx]))
    auc_diffs_arr = np.asarray(auc_diffs)
    m1_vs_m2_auc = {
        "delta_auc_oof_m1_minus_m2": float(roc_auc_score(y, p1) - roc_auc_score(y, p2)),
        "ci_low": float(np.percentile(auc_diffs_arr, 2.5)),
        "ci_high": float(np.percentile(auc_diffs_arr, 97.5)),
        "p_boot_two_sided": float(2.0 * min(np.mean(auc_diffs_arr <= 0), np.mean(auc_diffs_arr >= 0))),
    }

    print("\nLogistic regression model comparison (predicting label = Stress):")
    print(
        logit_summary_df[[
            "model", "mcfadden_r2", "aic", "bic", "auc_in_sample", "auc_cv5_oof", "auc_cv5_mean", "auc_cv5_sd"
        ]].to_string(index=False)
    )
    print("\nNested Likelihood Ratio Tests (LRT):")
    for r in lrt_results:
        print(
            f"  {r['full_model']} vs. {r['reduced_model']}: "
            f"chi2({r['df_diff']}) = {r['lrt_chi2']:.2f}, p {format_p(r['p_value'])}, "
            f"dR2_McFadden = {r['delta_mcfadden_r2']:+.4f}, dAUC_CV = {r['delta_auc_cv5_oof']:+.4f}"
        )
    print(
        f"\nPaired bootstrap Delta AUC (LIWC_I alone - Absolutist alone, 5-fold OOF): "
        f"{m1_vs_m2_auc['delta_auc_oof_m1_minus_m2']:+.4f}, "
        f"95% CI [{m1_vs_m2_auc['ci_low']:+.4f}, {m1_vs_m2_auc['ci_high']:+.4f}], "
        f"p = {format_p(m1_vs_m2_auc['p_boot_two_sided'])}"
    )

    extras = {
        "lrt_results": lrt_results,
        "m1_vs_m2_auc_bootstrap": m1_vs_m2_auc,
        "complete_case_n": int(len(dm)),
    }
    return ols_df, vif_df, corr_df, logit_summary_df, logit_coefs_df, extras


# ---------------------------------------------------------------------------
# Step 5: External Depression / Anxiety Benchmark Scaffold
# ---------------------------------------------------------------------------

def build_external_benchmark_scaffold(
    primary_df: pd.DataFrame,
    sub_desc_df: pd.DataFrame,
    within_df: pd.DataFrame,
    input_filename: str = "dreaddit_final_cleaned.csv",
) -> pd.DataFrame:
    """
    Create a strict two-tier comparison table separating:
      (A) Empirical Dreaddit findings (N = 2,838)
      (B) Published external depression / anxiety literature benchmarks
          (NEVER pooled with Dreaddit!)
    """
    print("\n" + "=" * 78)
    print("STEP 5: EXTERNAL DEPRESSION / ANXIETY BENCHMARK SCAFFOLD")
    print("=" * 78)

    rows: List[Dict[str, Any]] = []

    # Tier A: Empirical findings from this dataset
    p_i = primary_df[primary_df["variable"] == "lex_liwc_i"].iloc[0]
    p_a = primary_df[primary_df["variable"] == "absolutist_density"].iloc[0]

    rows.append({
        "data_source_tier": "Tier_A_Empirical_Dreaddit",
        "source_citation": f"This thesis ({input_filename})",
        "clinical_or_task_contrast": "All Stress vs. Normal_Control (binary Reddit label)",
        "marker": 'lex_liwc_i (LIWC "I")',
        "unit_of_analysis": "Individual post segment",
        "sample_size": f"N = {int(p_i['n_control'] + p_i['n_stress'])} (Ctrl={int(p_i['n_control'])}, Stress={int(p_i['n_stress'])})",
        "descriptive_metric": f"Ctrl M={p_i['mean_control']:.2f} (SD={p_i['sd_control']:.2f}); Stress M={p_i['mean_stress']:.2f} (SD={p_i['sd_stress']:.2f})",
        "effect_size_metric": f"Hedges' g = {p_i['hedges_g']:.3f} [{p_i['hedges_g_ci_low']:.3f}, {p_i['hedges_g_ci_high']:.3f}]; Cliff's d = {p_i['cliffs_delta']:.3f}",
        "comparability_note": "Primary empirical benchmark; directly testable in CSV.",
        "pooled_with_n2838": "YES (source dataset)",
    })
    rows.append({
        "data_source_tier": "Tier_A_Empirical_Dreaddit",
        "source_citation": f"This thesis ({input_filename})",
        "clinical_or_task_contrast": "All Stress vs. Normal_Control (binary Reddit label)",
        "marker": "absolutist_density",
        "unit_of_analysis": "Individual post segment",
        "sample_size": f"N = {int(p_a['n_control'] + p_a['n_stress'])} (Ctrl={int(p_a['n_control'])}, Stress={int(p_a['n_stress'])})",
        "descriptive_metric": f"Ctrl M={p_a['mean_control']:.3f} (SD={p_a['sd_control']:.3f}); Stress M={p_a['mean_stress']:.3f} (SD={p_a['sd_stress']:.3f})",
        "effect_size_metric": f"Hedges' g = {p_a['hedges_g']:.3f} [{p_a['hedges_g_ci_low']:.3f}, {p_a['hedges_g_ci_high']:.3f}]; Cliff's d = {p_a['cliffs_delta']:.3f}",
        "comparability_note": "Secondary marker; compare magnitude & skewness vs. lex_liwc_i.",
        "pooled_with_n2838": "YES (source dataset)",
    })

    for proxy in ["anxiety", "ptsd"]:
        s_match = sub_desc_df[sub_desc_df["subreddit"].str.lower() == proxy]
        if not s_match.empty:
            sr = s_match.iloc[0]
            rows.append({
                "data_source_tier": "Tier_A_Empirical_Dreaddit",
                "source_citation": "This thesis (Dreaddit internal subset)",
                "clinical_or_task_contrast": f"r/{sr['subreddit']} forum baseline (overall subset)",
                "marker": 'lex_liwc_i (LIWC "I") & absolutist_density',
                "unit_of_analysis": "Individual post segment",
                "sample_size": f"n = {int(sr['n_total'])} ({sr['pct_stress']:.1f}% labeled Stress)",
                "descriptive_metric": (
                    f"LIWC I M={sr['lex_liwc_i_mean']:.2f} (SD={sr['lex_liwc_i_sd']:.2f}); "
                    f"AbsDens M={sr['absolutist_density_mean']:.3f} (SD={sr['absolutist_density_sd']:.3f})"
                ),
                "effect_size_metric": "See Table 2b for Holm-adjusted pairwise contrasts vs. other subreddits",
                "comparability_note": "Direct anxiety/trauma-forum proxy inside Dreaddit (NOT clinically diagnosed).",
                "pooled_with_n2838": "YES (subset of N=2,838)",
            })
        if not within_df.empty:
            w_match = within_df[
                (within_df["subreddit"].str.lower() == proxy)
                & (within_df["variable"] == "lex_liwc_i")
            ]
            if not w_match.empty:
                wr = w_match.iloc[0]
                rows.append({
                    "data_source_tier": "Tier_A_Empirical_Dreaddit",
                    "source_citation": "This thesis (Dreaddit within-subreddit contrast)",
                    "clinical_or_task_contrast": f"Stress vs. Control WITHIN r/{wr['subreddit']}",
                    "marker": 'lex_liwc_i (LIWC "I")',
                    "unit_of_analysis": "Individual post segment",
                    "sample_size": f"n = {int(wr['n_control'] + wr['n_stress'])} (Ctrl={int(wr['n_control'])}, Stress={int(wr['n_stress'])})",
                    "descriptive_metric": f"Ctrl M={wr['mean_control']:.2f} (SD={wr['sd_control']:.2f}); Stress M={wr['mean_stress']:.2f} (SD={wr['sd_stress']:.2f})",
                    "effect_size_metric": f"Hedges' g = {wr['hedges_g']:.3f} [{wr['hedges_g_ci_low']:.3f}, {wr['hedges_g_ci_high']:.3f}]; Cliff's d = {wr['cliffs_delta']:.3f}",
                    "comparability_note": "Tests acute stress signal above anxiety/trauma-forum baseline.",
                    "pooled_with_n2838": "YES (subset of N=2,838)",
                })

    # Tier B: External peer-reviewed literature benchmarks (NEVER merged!)
    external_rows = [
        {
            "data_source_tier": "Tier_B_External_Literature",
            "source_citation": "Rude, Gortner, & Pennebaker (2004), Cognition & Emotion",
            "clinical_or_task_contrast": "Depression: Currently vs. Formerly vs. Never Depressed (student essays)",
            "marker": 'LIWC 1st-person singular ("I, me, my") & strict "I"',
            "unit_of_analysis": "Individual essay",
            "sample_size": "College students (external sample)",
            "descriptive_metric": '1st-pers: Dep=12.17% (SD=2.91), Former=10.76% (SD=3.10), Never=10.76% (SD=2.51); Strict "I": Dep=8.50% (2.22), Former=7.88% (2.15), Never=7.27% (2.02)',
            "effect_size_metric": "Elevated in currently depressed vs. never-depressed controls",
            "comparability_note": "Depression is an external benchmark only (no depression label in Dreaddit CSV). Essay task differs from Reddit posts.",
            "pooled_with_n2838": "NO (external literature only)",
        },
        {
            "data_source_tier": "Tier_B_External_Literature",
            "source_citation": "Edwards & Holtzman (2017), Journal of Research in Personality, 68, 63-68",
            "clinical_or_task_contrast": "Depression severity x 1st-person singular pronoun use (meta-analysis)",
            "marker": '1st-person singular pronouns ("I, me, my")',
            "unit_of_analysis": "Meta-analytic correlation across studies",
            "sample_size": "Meta-analysis (multiple independent studies)",
            "descriptive_metric": "Fixed-effects mean correlation",
            "effect_size_metric": "r = 0.13, 95% CI [0.10, 0.16], p < .001 (approx. d ~ 0.26)",
            "comparability_note": "Small-to-moderate reliable link; compare cautiously with binary Stress vs. Control g in Reddit.",
            "pooled_with_n2838": "NO (external literature only)",
        },
        {
            "data_source_tier": "Tier_B_External_Literature",
            "source_citation": "Tackman et al. (2019), JPSP, 116(5), 817-834",
            "clinical_or_task_contrast": "Depression, negative emotionality, & I-talk (multi-lab synthesis)",
            "marker": 'I-talk (1st-person singular pronouns)',
            "unit_of_analysis": "Multi-lab pooled individual-level data",
            "sample_size": "N = 4,754 (external pooled labs)",
            "descriptive_metric": "Correlation attenuated after controlling for general negative emotionality",
            "effect_size_metric": "r = 0.10, 95% CI [0.07, 0.13]",
            "comparability_note": "Key theoretical anchor: I-talk tracks transdiagnostic distress/negative emotionality, NOT depression uniquely.",
            "pooled_with_n2838": "NO (external literature only)",
        },
        {
            "data_source_tier": "Tier_B_External_Literature",
            "source_citation": "Brockmeyer et al. (2015), Frontiers in Psychology",
            "clinical_or_task_contrast": "Depression & anxiety symptoms x self-referent language (valenced recall)",
            "marker": "LIWC 1st-person singular pronouns (proxy for SFA)",
            "unit_of_analysis": "Individual autobiographical recall",
            "sample_size": "External sample",
            "descriptive_metric": "Significant only in negative (not positive) memory recall; tied to brooding",
            "effect_size_metric": "Context-dependent correlation across internalizing symptoms",
            "comparability_note": "Supports framing lex_liwc_i as self-focused attention (SFA) under negative/stressful framing.",
            "pooled_with_n2838": "NO (external literature only)",
        },
        {
            "data_source_tier": "Tier_B_External_Literature",
            "source_citation": "Zimmermann et al. (2017), Clinical Psychology & Psychotherapy",
            "clinical_or_task_contrast": "Longitudinal prediction of depressive symptoms (clinical inpatients)",
            "marker": "Spoken 1st-person singular pronouns (me/my vs. I)",
            "unit_of_analysis": "Individual clinical interview",
            "sample_size": "External inpatient sample",
            "descriptive_metric": "Predicts future depressive symptoms controlling for baseline severity",
            "effect_size_metric": "Prospective regression effect (especially objective/possessive pronouns)",
            "comparability_note": "Highlights value of distinguishing subjective 'I' (lex_liwc_i) from full 1st-person singular ('I, me, my').",
            "pooled_with_n2838": "NO (external literature only)",
        },
        {
            "data_source_tier": "Tier_B_External_Literature",
            "source_citation": "Al-Mosaiwi & Johnstone (2018), Clinical Psychological Science",
            "clinical_or_task_contrast": "Anxiety, depression, & suicidal ideation vs. control forums (63 forums)",
            "marker": "Absolutist words (% of words)",
            "unit_of_analysis": "Forum-level aggregate (~6,400 members)",
            "sample_size": "63 internet forums (~6,400 users)",
            "descriptive_metric": "Control M=0.97%; Anxiety & Depression M=1.45% (Depression SD=1.00); Suicidal ideation M=1.80% (SD=1.04)",
            "effect_size_metric": "Forum-level d > 3.14 (clinical vs. control); d > 1.71 (SI vs. anxiety/dep)",
            "comparability_note": "CRITICAL: Forum-level aggregation yields far larger d than post-level d; do NOT equate magnitudes directly.",
            "pooled_with_n2838": "NO (external literature only)",
        },
        {
            "data_source_tier": "Tier_C_Placeholder_Future_Dataset",
            "source_citation": "[Optional: attach separate depression dataset, e.g., r/depression / CLPsych]",
            "clinical_or_task_contrast": "Depression vs. Control (NOT YET LOADED)",
            "marker": 'lex_liwc_i & absolutist_density (harmonized dictionary)',
            "unit_of_analysis": "Individual post",
            "sample_size": "[Pending external CSV]",
            "descriptive_metric": "[To be computed separately]",
            "effect_size_metric": "[To be computed separately]",
            "comparability_note": "Do not claim direct depression findings from Dreaddit CSV unless a separate dataset is added.",
            "pooled_with_n2838": "NO (separate future dataset)",
        },
    ]

    rows.extend(external_rows)
    scaffold_df = pd.DataFrame(rows)
    print(f"Built benchmark scaffold: {len(scaffold_df)} rows (Tier A empirical={sum(scaffold_df['data_source_tier']=='Tier_A_Empirical_Dreaddit')}, Tier B literature={sum(scaffold_df['data_source_tier']=='Tier_B_External_Literature')}, Tier C placeholder={sum(scaffold_df['data_source_tier']=='Tier_C_Placeholder_Future_Dataset')})")
    return scaffold_df


# ---------------------------------------------------------------------------
# Step 6: Publication-Grade Figures
# ---------------------------------------------------------------------------

def generate_fig1_cohorts(
    df: pd.DataFrame, primary_df: pd.DataFrame, out_path: Path
) -> None:
    """
    Fig 1: Normal_Control vs. Stress distributions for lex_liwc_i (panel A)
    and absolutist_density (panel B), highlighting continuous shift vs. skew.
    """
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    order = ["Normal_Control", "Stress"]
    x_labels = ["Normal Control", "Stress"]

    panels = [
        ("lex_liwc_i", 'A. LIWC "I" Pronoun Usage (Primary Marker)', 'LIWC "I" (lex_liwc_i)'),
        ("absolutist_density", "B. Absolutist Word Density (Secondary Marker)", "Absolutist Density"),
    ]

    for ax, (var, title, ylabel) in zip(axes, panels):
        row = primary_df[primary_df["variable"] == var].iloc[0]
        ctrl_vals = pd.to_numeric(df.loc[df["cohort_group"] == "Normal_Control", var], errors="coerce").dropna()
        str_vals = pd.to_numeric(df.loc[df["cohort_group"] == "Stress", var], errors="coerce").dropna()

        # Violin plot (light alpha)
        parts = ax.violinplot(
            [ctrl_vals.to_numpy(), str_vals.to_numpy()],
            positions=[0, 1],
            widths=0.58,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body, grp in zip(parts["bodies"], order):
            body.set_facecolor(PALETTE_COHORT[grp])
            body.set_edgecolor(PALETTE_COHORT[grp])
            body.set_alpha(0.28)
            body.set_linewidth(1.0)

        # Compact boxplot overlay
        bp = ax.boxplot(
            [ctrl_vals.to_numpy(), str_vals.to_numpy()],
            positions=[0, 1],
            widths=0.18,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#1A202C", linewidth=1.8),
            whiskerprops=dict(color="#4A5568", linewidth=1.1),
            capprops=dict(color="#4A5568", linewidth=1.1),
            boxprops=dict(linewidth=1.1, edgecolor="#2D3748"),
        )
        for patch, grp in zip(bp["boxes"], order):
            patch.set_facecolor(PALETTE_COHORT[grp])
            patch.set_alpha(0.75)

        # Mean +/- 95% CI marker offset slightly to the right
        for pos, vals, grp in [(0, ctrl_vals, "Normal_Control"), (1, str_vals, "Stress")]:
            m = vals.mean()
            se = vals.std(ddof=1) / math.sqrt(len(vals))
            ci = 1.96 * se
            ax.errorbar(
                pos + 0.19, m, yerr=ci,
                fmt="D", color="white", markeredgecolor=PALETTE_COHORT[grp],
                markeredgewidth=1.6, ecolor=PALETTE_COHORT[grp], elinewidth=1.8,
                capsize=4, markersize=6, zorder=5,
                label="Mean ± 95% CI" if pos == 0 else None,
            )

        ax.set_xticks([0, 1])
        ax.set_xticklabels([
            f"{lbl}\n(n = {int(n):,})"
            for lbl, n in zip(x_labels, [row["n_control"], row["n_stress"]])
        ])
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        # Statistical annotation box
        stat_txt = (
            f"Welch's t({row['welch_df']:.1f}) = {row['welch_t']:.2f}, {format_p_eq(row['welch_p'])}\n"
            f"Hedges' g = {row['hedges_g']:.3f} [{row['hedges_g_ci_low']:.3f}, {row['hedges_g_ci_high']:.3f}]\n"
            f"Cliff's δ = {row['cliffs_delta']:.3f} [{row['cliffs_delta_ci_low']:.3f}, {row['cliffs_delta_ci_high']:.3f}]"
        )
        ax.text(
            0.03, 0.96, stat_txt,
            transform=ax.transAxes,
            va="top", ha="left", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#CBD5E0", alpha=0.92),
        )

    fig.suptitle(
        'Dreaddit Cohort Comparison (N = 2,838): First-Person Singular Pronouns vs. Absolutist Language',
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.text(
        0.5, -0.04,
        "Violin = kernel density; inner box = median & IQR (fliers hidden for clarity); diamond = mean ± 95% CI. "
        "Effect sizes computed as Stress − Normal Control with 5,000-iteration stratified bootstrap CIs.",
        ha="center", fontsize=8.3, color="#4A5568", style="italic",
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_fig2_subreddits(
    df: pd.DataFrame, sub_desc_df: pd.DataFrame, kw_df: pd.DataFrame, out_path: Path
) -> None:
    """
    Fig 2:
      A. Subreddit mean lex_liwc_i split by Normal_Control vs. Stress (95% CI)
      B. Subreddit mean lex_liwc_i vs. mean absolutist_density (bubble = N, color = domain)
    """
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Ranked subreddit means split by Stress vs. Control
    ax_a = axes[0]
    order_subs = sub_desc_df.sort_values("lex_liwc_i_mean", ascending=True)["subreddit"].tolist()
    y_pos = np.arange(len(order_subs))
    offset = 0.16

    for grp, dy, marker in [("Normal_Control", -offset, "o"), ("Stress", offset, "s")]:
        means, cis, ys = [], [], []
        for idx, sub in enumerate(order_subs):
            vals = pd.to_numeric(
                df.loc[(df["subreddit"] == sub) & (df["cohort_group"] == grp), "lex_liwc_i"],
                errors="coerce",
            ).dropna()
            if len(vals) < 2:
                continue
            m = vals.mean()
            se = vals.std(ddof=1) / math.sqrt(len(vals))
            means.append(m)
            cis.append(1.96 * se)
            ys.append(idx + dy)
        ax_a.errorbar(
            means, ys, xerr=cis,
            fmt=marker, color=PALETTE_COHORT[grp],
            ecolor=PALETTE_COHORT[grp], elinewidth=1.5, capsize=3, markersize=5.5,
            label=grp.replace("_", " "),
        )

    # Highlight anxiety and ptsd y-tick labels
    ylabels = []
    for sub in order_subs:
        n_s = int(sub_desc_df.loc[sub_desc_df["subreddit"] == sub, "n_total"].iloc[0])
        lbl = f"r/{sub} (n={n_s})"
        ylabels.append(lbl)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(ylabels)
    for tick_lbl, sub in zip(ax_a.get_yticklabels(), order_subs):
        if sub.lower() in {"anxiety", "ptsd"}:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#9B2C2C")

    kw_i = kw_df[kw_df["variable"] == "lex_liwc_i"].iloc[0]
    ax_a.set_xlabel('Mean LIWC "I" ± 95% CI (lex_liwc_i)')
    ax_a.set_title(
        f'A. LIWC "I" Across Subreddits by Stress Status\n'
        f'(Kruskal-Wallis H = {kw_i["kruskal_h"]:.1f}, df = {int(kw_i["df"])}, '
        f'{format_p_eq(kw_i["p_value"])}, ε² = {kw_i["epsilon_squared"]:.3f})',
        pad=10,
    )
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E0")
    ax_a.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Subreddit-level scatter lex_liwc_i vs. absolutist_density
    ax_b = axes[1]
    label_offsets = {
        "anxiety": (-4, 13),
        "ptsd": (8, -11),
        "domesticviolence": (9, 5),
        "survivorsofabuse": (8, 4),
        "relationships": (-6, -15),
        "almosthomeless": (-12, 10),
        "homeless": (9, -4),
        "food_pantry": (6, 8),
        "stress": (8, 5),
        "assistance": (-12, -16),
    }
    seen_domains = set()
    for _, r in sub_desc_df.iterrows():
        dom = r["domain"]
        color = PALETTE_DOMAIN.get(dom, "#4A5568")
        size = 55 + 0.85 * float(r["n_total"])
        se_x = r["lex_liwc_i_sd"] / math.sqrt(max(r["lex_liwc_i_n"], 1))
        se_y = r["absolutist_density_sd"] / math.sqrt(max(r["absolutist_density_n"], 1))

        ax_b.errorbar(
            r["lex_liwc_i_mean"], r["absolutist_density_mean"],
            xerr=se_x, yerr=se_y,
            fmt="none", ecolor=color, alpha=0.45, elinewidth=1.0, zorder=2,
        )
        ax_b.scatter(
            r["lex_liwc_i_mean"], r["absolutist_density_mean"],
            s=size, color=color, alpha=0.80, edgecolor="white", linewidth=1.2,
            zorder=3,
        )
        seen_domains.add(dom)
        dx, dy = label_offsets.get(str(r["subreddit"]).lower(), (6, 5))
        ax_b.annotate(
            f"r/{r['subreddit']}",
            (r["lex_liwc_i_mean"], r["absolutist_density_mean"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if str(r["subreddit"]).lower() in {"anxiety", "ptsd"} else "normal",
            color="#9B2C2C" if str(r["subreddit"]).lower() in {"anxiety", "ptsd"} else "#2D3748",
        )

    # Fixed-size legend handles so bubble scaling doesn't distort the legend
    from matplotlib.lines import Line2D
    dom_handles = [
        Line2D([0], [0], marker="o", color="w", label=dom,
               markerfacecolor=PALETTE_DOMAIN.get(dom, "#4A5568"), markersize=8.5)
        for dom in ["Anxiety / Trauma", "Abuse / Violence", "Interpersonal", "Financial / Material", "General Stress"]
        if dom in seen_domains
    ]
    kw_a = kw_df[kw_df["variable"] == "absolutist_density"].iloc[0]
    ax_b.set_xlim(6.35, 10.95)
    ax_b.set_ylim(0.38, 1.32)
    ax_b.set_xlabel('Subreddit Mean LIWC "I" (± SE)')
    ax_b.set_ylabel("Subreddit Mean Absolutist Density (± SE)")
    ax_b.set_title(
        f"B. Pronoun vs. Absolutist Profile by Subreddit\n"
        f"(Absolutist KW H = {kw_a['kruskal_h']:.1f}, ε² = {kw_a['epsilon_squared']:.3f}; bubble size = n)",
        pad=10,
    )
    ax_b.legend(handles=dom_handles, loc="upper right", title="Domain", title_fontsize=8.5, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E0")
    ax_b.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Subreddit & Domain-Level Psycholinguistic Contrasts (Highlighting Anxiety & PTSD)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_fig3_forest(
    primary_df: pd.DataFrame, within_df: pd.DataFrame, out_path: Path
) -> None:
    """
    Fig 3: Two-panel horizontal forest plot of Hedges' g with 95% bootstrap CIs.
      A. Overall Stress vs. Control across all 5 primary markers (ordered by |g|)
      B. lex_liwc_i Stress vs. Control within each subreddit (with overall dashed line)
    """
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.1]})

    # Panel A: Primary markers
    ax_a = axes[0]
    p_ord = primary_df.sort_values("abs_hedges_g", ascending=True).reset_index(drop=True)
    y_a = np.arange(len(p_ord))

    ax_a.axvline(0.0, color="#4A5568", linestyle="--", linewidth=1.0, zorder=1)
    for i, r in p_ord.iterrows():
        is_primary = r["variable"] == "lex_liwc_i"
        col = "#C53030" if is_primary else "#2B6CB0"
        lw = 2.6 if is_primary else 1.7
        ms = 8.0 if is_primary else 6.0
        ax_a.plot([r["hedges_g_ci_low"], r["hedges_g_ci_high"]], [i, i], color=col, linewidth=lw, zorder=2)
        ax_a.scatter([r["hedges_g"]], [i], color=col, s=ms**2, zorder=3, edgecolor="white", linewidth=0.8)
        x_txt = max(r["hedges_g_ci_high"], r["hedges_g"]) + 0.03
        ax_a.text(
            x_txt, i, f"g = {r['hedges_g']:.2f}",
            va="center", ha="left", fontsize=8.5,
            fontweight="bold" if is_primary else "normal",
            color=col,
        )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([r["label"] for _, r in p_ord.iterrows()])
    for tick_lbl, var in zip(ax_a.get_yticklabels(), p_ord["variable"]):
        if var == "lex_liwc_i":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#9B2C2C")

    x_min_a = min(p_ord["hedges_g_ci_low"].min(), -0.15) - 0.08
    x_max_a = max(p_ord["hedges_g_ci_high"].max(), 0.2) + 0.22
    ax_a.set_xlim(x_min_a, x_max_a)
    ax_a.set_xlabel("Hedges' g (95% Bootstrap CI)\n← Higher in Control   |   Higher in Stress →")
    ax_a.set_title("A. Overall Effect Sizes Across Primary Markers", pad=10)
    ax_a.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Within-subreddit Hedges' g for lex_liwc_i
    ax_b = axes[1]
    overall_g = float(primary_df.loc[primary_df["variable"] == "lex_liwc_i", "hedges_g"].iloc[0])
    if not within_df.empty:
        w_ord = within_df[within_df["variable"] == "lex_liwc_i"].sort_values("hedges_g", ascending=True).reset_index(drop=True)
        y_b = np.arange(len(w_ord))

        ax_b.axvline(0.0, color="#4A5568", linestyle="--", linewidth=1.0, zorder=1)
        ax_b.axvline(overall_g, color="#C53030", linestyle=":", linewidth=1.4, zorder=1, label=f"Overall g = {overall_g:.2f}")

        for i, r in w_ord.iterrows():
            is_clin = bool(r["is_clinical_proxy"])
            col = "#C53030" if is_clin else "#2B6CB0"
            lw = 2.4 if is_clin else 1.5
            ax_b.plot([r["hedges_g_ci_low"], r["hedges_g_ci_high"]], [i, i], color=col, linewidth=lw, zorder=2)
            ax_b.scatter([r["hedges_g"]], [i], color=col, s=55 if is_clin else 36, zorder=3, edgecolor="white", linewidth=0.8)
            x_txt = r["hedges_g_ci_high"] + 0.03
            ax_b.text(
                x_txt, i, f"{r['hedges_g']:.2f}",
                va="center", ha="left", fontsize=8.0,
                fontweight="bold" if is_clin else "normal",
                color=col,
            )

        ax_b.set_yticks(y_b)
        ax_b.set_yticklabels([
            f"r/{r['subreddit']} (n={int(r['n_control'] + r['n_stress'])})"
            for _, r in w_ord.iterrows()
        ])
        for tick_lbl, is_clin in zip(ax_b.get_yticklabels(), w_ord["is_clinical_proxy"]):
            if is_clin:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#9B2C2C")

        x_min_b = min(w_ord["hedges_g_ci_low"].min(), -0.15) - 0.1
        x_max_b = max(w_ord["hedges_g_ci_high"].max(), overall_g + 0.1) + 0.28
        ax_b.set_xlim(x_min_b, x_max_b)
        ax_b.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#CBD5E0")
    else:
        ax_b.text(0.5, 0.5, "Insufficient within-subreddit cells", ha="center", va="center", transform=ax_b.transAxes)

    ax_b.set_xlabel("Hedges' g (95% Bootstrap CI)\n← Higher in Control   |   Higher in Stress →")
    ax_b.set_title('B. Within-Subreddit Stress vs. Control (LIWC "I")', pad=10)
    ax_b.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        'Forest Plot of Effect Sizes: Re-Centering on First-Person Singular Pronouns (LIWC "I")',
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 6b: Consolidated Summary CSV & Jamovi Verification Checklist
# ---------------------------------------------------------------------------

def build_master_summary_csv(
    primary_df: pd.DataFrame,
    kw_df: pd.DataFrame,
    within_df: pd.DataFrame,
    ols_df: pd.DataFrame,
    logit_summary_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create a clean tidy summary CSV suitable for Excel, R, or Jamovi reference."""
    parts: List[pd.DataFrame] = []

    p_copy = primary_df.copy()
    p_copy.insert(0, "table_section", "Table1_Primary_Cohort_Stress_vs_Control")
    parts.append(p_copy)

    kw_copy = kw_df.copy()
    kw_copy.insert(0, "table_section", "Table2a_Subreddit_Kruskal_Wallis")
    parts.append(kw_copy)

    if not within_df.empty:
        w_copy = within_df.copy()
        w_copy.insert(0, "table_section", "Table2c_Within_Subreddit_Stress_vs_Control")
        parts.append(w_copy)

    ols_key = ols_df[ols_df["term"] == "label"].copy()
    ols_key.insert(0, "table_section", "Table3a_OLS_HC3_Label_Effect")
    parts.append(ols_key)

    lg_copy = logit_summary_df.copy()
    lg_copy.insert(0, "table_section", "Table3b_Logistic_Model_Comparison")
    parts.append(lg_copy)

    bm_copy = benchmark_df.copy()
    bm_copy.insert(0, "table_section", "Table4_External_Benchmark_Scaffold")
    parts.append(bm_copy)

    return pd.concat(parts, ignore_index=True, sort=False)


def write_jamovi_checklist(
    out_path: Path,
    manifest: Dict[str, Any],
    primary_df: pd.DataFrame,
    kw_df: pd.DataFrame,
    logit_summary_df: pd.DataFrame,
    extras: Dict[str, Any],
) -> None:
    """Generate a populated Jamovi step-by-step verification checklist."""
    p_i = primary_df[primary_df["variable"] == "lex_liwc_i"].iloc[0]
    p_a = primary_df[primary_df["variable"] == "absolutist_density"].iloc[0]
    kw_i = kw_df[kw_df["variable"] == "lex_liwc_i"].iloc[0]
    m1 = logit_summary_df[logit_summary_df["model"] == "Logit_M1_LIWC_I_Only"].iloc[0]
    m2 = logit_summary_df[logit_summary_df["model"] == "Logit_M2_Absolutist_Only"].iloc[0]
    m3 = logit_summary_df[logit_summary_df["model"] == "Logit_M3_LIWC_I_Plus_Absolutist"].iloc[0]

    content = f"""# Jamovi Verification Checklist

**Input file:** `{manifest['input_file']['path']}`
**SHA-256:** `{manifest['input_file']['sha256']}`
**Rows (N):** {manifest['integrity_audit']['row_count']:,} | **Missing cells:** {manifest['integrity_audit']['total_missing_cells']}

Use this checklist to confirm that your Jamovi `.omv` output matches the reproducible Python pipeline (`dreaddit_liwc_i_analysis.py`). Small differences in the 3rd decimal place can occur if Jamovi uses slightly different tie-correction or bootstrap defaults.

---

## 1. Data Setup & Measure Types
- [ ] Open `{Path(manifest['input_file']['path']).name}` in Jamovi (do **not** overwrite the raw CSV).
- [ ] Confirm `post_id` = ID, `subreddit` = Nominal, `cohort_group` = Nominal, `label` = Nominal (0 = Control, 1 = Stress).
- [ ] Confirm `word_count`, `absolutist_word_count`, `absolutist_density`, `lex_liwc_i`, `sentiment`, `social_karma`, `social_num_comments` = Continuous.
- [ ] Confirm total **N = {manifest['integrity_audit']['row_count']:,}** and `label` x `cohort_group` alignment is 1:1.

## 2. Primary Cohort Comparison (`Exploration` & `T-Tests → Independent Samples T-Test`)
- [ ] Dependent variables: `lex_liwc_i`, `absolutist_density`, `absolutist_word_count`, `sentiment`, `word_count`.
- [ ] Grouping variable: `cohort_group` (`Stress` minus `Normal_Control` — check sign convention!).
- [ ] Check **Welch's**, **Mann-Whitney U**, **Mean difference** (+ 95% CI), **Effect size (Cohen's d)**, and **Descriptives**.
- [ ] Cross-check key targets:
  - **`lex_liwc_i`**: Control M = `{p_i['mean_control']:.3f}` (SD = `{p_i['sd_control']:.3f}`), Stress M = `{p_i['mean_stress']:.3f}` (SD = `{p_i['sd_stress']:.3f}`), Welch's *t*({p_i['welch_df']:.1f}) = `{p_i['welch_t']:.3f}`, *{format_p_eq(p_i['welch_p'])}*, Cohen's *d* = `{p_i['cohens_d']:.3f}`, Hedges' *g* = `{p_i['hedges_g']:.3f}`, Mann-Whitney *U* = `{p_i['mwu_u']:.1f}`, rank-biserial *r* = `{p_i['rank_biserial_r']:.3f}`.
  - **`absolutist_density`**: Control M = `{p_a['mean_control']:.3f}` (SD = `{p_a['sd_control']:.3f}`), Stress M = `{p_a['mean_stress']:.3f}` (SD = `{p_a['sd_stress']:.3f}`), Welch's *t*({p_a['welch_df']:.1f}) = `{p_a['welch_t']:.3f}`, *{format_p_eq(p_a['welch_p'])}*, Cohen's *d* = `{p_a['cohens_d']:.3f}`, Hedges' *g* = `{p_a['hedges_g']:.3f}`, Mann-Whitney *U* = `{p_a['mwu_u']:.1f}`, rank-biserial *r* = `{p_a['rank_biserial_r']:.3f}`.

## 3. Subreddit Comparison (`ANOVA → Non-Parametric → One-Way ANOVA (Kruskal-Wallis)`)
- [ ] Dependent variables: `lex_liwc_i`, `absolutist_density`, `sentiment`.
- [ ] Grouping variable: `subreddit`.
- [ ] Check **ε²** (Effect size) and **DSCF pairwise comparisons** *(note: Python outputs Holm-adjusted pairwise Mann-Whitney U tests; DSCF is similarly conservative)*.
- [ ] Cross-check **`lex_liwc_i`**: Kruskal-Wallis χ²({int(kw_i['df'])}) = `{kw_i['kruskal_h']:.2f}`, *{format_p_eq(kw_i['p_value'])}*, ε² = `{kw_i['epsilon_squared']:.3f}`.
- [ ] Optional filter check: use Jamovi **Filters** (`subreddit == 'anxiety'` and then `subreddit == 'ptsd'`) and repeat Independent Samples T-Test on `lex_liwc_i` to verify within-subreddit Stress vs. Control contrasts against `outputs/table2c_within_subreddit_stress_vs_control.csv`.

## 4. Regression & Logistic Checks (`Regression → Linear Regression` & `Binomial Logistic Regression`)
- [ ] **Linear Regression** (DV = `lex_liwc_i`; Covariates = `label`, `word_count`, `absolutist_density`, `sentiment`, `social_karma`, `social_num_comments`): confirm point estimates match `OLS_2_Covariates_Raw` in `outputs/table3a_ols_hc3_models.csv`. *(Note: Jamovi's standard Linear Regression uses classical OLS SEs; Python additionally uses **HC3 heteroskedasticity-consistent SEs**, which are preferred for reporting in the thesis.)*
- [ ] **Binomial Logistic Regression** (DV = `label`, reference level = `0` / `Normal_Control`):
  - Model 1 (`lex_liwc_i` only): McFadden's *R*² = `{m1['mcfadden_r2']:.4f}`, AIC = `{m1['aic']:.1f}`, in-sample AUC = `{m1['auc_in_sample']:.4f}`.
  - Model 2 (`absolutist_density` only): McFadden's *R*² = `{m2['mcfadden_r2']:.4f}`, AIC = `{m2['aic']:.1f}`, in-sample AUC = `{m2['auc_in_sample']:.4f}`.
  - Model 3 (`lex_liwc_i` + `absolutist_density`): McFadden's *R*² = `{m3['mcfadden_r2']:.4f}`, AIC = `{m3['aic']:.1f}`, in-sample AUC = `{m3['auc_in_sample']:.4f}`.
  - Check **ROC curve / AUC** under *Prediction* in Jamovi; remember to also cite Python's **5-fold stratified CV AUC** (`outputs/table3b_logistic_comparison.csv`) to guard against optimism.

## 5. Scope & Thesis Reporting Check
- [ ] Verify that **depression** is explicitly scoped as an **external literature comparison** (`Tier_B_External_Literature` in `outputs/table4_external_benchmark_scaffold.csv`) — **never** claimed as a direct label inside Dreaddit (N = {manifest['integrity_audit']['row_count']:,}).
- [ ] Verify that **anxiety** (`r/anxiety`) and **PTSD** (`r/ptsd`) are described as Reddit community proxies rather than clinically diagnosed patient samples.
- [ ] Note complete-case N = `{extras['complete_case_n']:,}` for covariate regression models.
"""
    out_path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Pipeline Entrypoint
# ---------------------------------------------------------------------------

def write_benchmark_template_md(out_path: Path, benchmark_df: pd.DataFrame) -> None:
    """Export a clean Markdown benchmark template strictly separating empirical vs. literature findings."""
    tier_a = benchmark_df[benchmark_df["data_source_tier"] == "Tier_A_Empirical_Dreaddit"]
    tier_b = benchmark_df[benchmark_df["data_source_tier"] == "Tier_B_External_Literature"]
    tier_c = benchmark_df[benchmark_df["data_source_tier"] == "Tier_C_Placeholder_Future_Dataset"]

    def _rows_md(sub: pd.DataFrame) -> str:
        lines = [
            "| Source | Contrast | Marker | Unit | Sample Size | Descriptives | Effect Size | Comparability Note |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['source_citation']} | {r['clinical_or_task_contrast']} | {r['marker']} | "
                f"{r['unit_of_analysis']} | {r['sample_size']} | {r['descriptive_metric']} | "
                f"{r['effect_size_metric']} | {r['comparability_note']} |"
            )
        return "\n".join(lines)

    content = f"""# Depression & Anxiety Benchmark Template (Strictly Scoped)

> **Scope Guardrail:** `data/dreaddit_jamovi_streamlined_ready.csv` (`N = 2,838`) contains **NO clinical depression label**. Do **not** merge Tier B external literature rows into `N = 2,838`. First-person singular pronoun usage (`lex_liwc_i`) is framed as a **transdiagnostic self-focus / distress marker** (consistent with Tackman et al., 2019).

---

## Tier A — Empirical Findings from Dreaddit (`N = 2,838`)
{_rows_md(tier_a)}

---

## Tier B — Published External Literature Benchmarks (DO NOT POOL with `N = 2,838`)
{_rows_md(tier_b)}

---

## Tier C — Placeholder for Future Separate Depression Dataset
{_rows_md(tier_c)}

---

### Methodological Notes for Thesis Discussion
1. **Unit-of-analysis mismatch:** Forum-level Cohen's *d* (e.g., Al-Mosaiwi & Johnstone, 2018: *d* > 3.14) collapses thousands of words per forum, dramatically shrinking within-group variance relative to post-level Dreaddit contrasts (*g* = 0.875 for `lex_liwc_i`, *g* = 0.103 for `absolutist_density`). Never equate them directly.
2. **Clinical proxy nuance:** `r/anxiety` and `r/ptsd` inside Dreaddit are topic-defined community forums, not clinically diagnosed patient samples.
3. **Dictionary boundary:** `lex_liwc_i` in Dreaddit represents the LIWC `"I"` category (1st-person singular percentage); check exact dictionary overlap (strict `"I"` vs. `"I, me, my"`) when comparing across studies (e.g., Rude et al., 2004; Zimmermann et al., 2017).
"""
    out_path.write_text(content, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_input = script_dir.parent / "data" / "dreaddit_jamovi_streamlined_ready.csv"
    default_output = script_dir / "outputs"
    parser = argparse.ArgumentParser(
        description="Reproducible computational psycholinguistics pipeline for Dreaddit."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help=f"Path to frozen input CSV (default: {default_input})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"Directory for manifest, CSV tables, checklist, and figures (default: {default_output})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for bootstrap CIs and CV splits (default: {DEFAULT_SEED})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Audit & freeze input integrity
    df, manifest = audit_and_freeze_input(args.input, output_dir, args.seed)

    # Step 2: Primary cohort analysis
    primary_df = run_primary_cohort_analysis(df, args.seed)

    # Step 3: Subreddit & domain-level comparison
    sub_desc_df, kw_df, pairwise_df, within_df = run_subreddit_analysis(df, args.seed)

    # Step 4: Incremental & confounding checks
    ols_df, vif_df, corr_df, logit_summary_df, logit_coefs_df, extras = (
        run_regression_and_logistic_checks(df, args.seed)
    )

    # Step 5: External benchmark scaffold
    benchmark_df = build_external_benchmark_scaffold(
        primary_df, sub_desc_df, within_df, input_filename=args.input.name
    )

    # Step 6: Publication figures & exports
    print("\n" + "=" * 78)
    print("STEP 6: PUBLICATION FIGURES, SUMMARY CSV & JAMOVI CHECKLIST")
    print("=" * 78)

    fig1_path = output_dir / "fig1_liwc_i_cohorts.png"
    fig2_path = output_dir / "fig2_subreddit_pronouns_vs_absolutist.png"
    fig3_path = output_dir / "fig3_effect_sizes_forest.png"

    generate_fig1_cohorts(df, primary_df, fig1_path)
    generate_fig2_subreddits(df, sub_desc_df, kw_df, fig2_path)
    generate_fig3_forest(primary_df, within_df, fig3_path)

    # Individual tidy CSV tables
    outputs_map = {
        "table1_primary_cohort": output_dir / "table1_primary_cohort.csv",
        "table2_subreddit_descriptives": output_dir / "table2_subreddit_descriptives.csv",
        "table2a_subreddit_kruskal_wallis": output_dir / "table2a_subreddit_kruskal_wallis.csv",
        "table2b_subreddit_pairwise_holm": output_dir / "table2b_subreddit_pairwise_holm.csv",
        "table2c_within_subreddit_stress_vs_control": output_dir / "table2c_within_subreddit_stress_vs_control.csv",
        "table3a_ols_hc3_models": output_dir / "table3a_ols_hc3_models.csv",
        "table3a_ols_vifs": output_dir / "table3a_ols_vifs.csv",
        "table3a_spearman_correlations": output_dir / "table3a_spearman_correlations.csv",
        "table3b_logistic_comparison": output_dir / "table3b_logistic_comparison.csv",
        "table3b_logistic_coefficients": output_dir / "table3b_logistic_coefficients.csv",
        "table4_external_benchmark_scaffold": output_dir / "table4_external_benchmark_scaffold.csv",
        "depression_anxiety_benchmark_template": output_dir / "depression_anxiety_benchmark_template.md",
        "thesis_tables_summary": output_dir / "thesis_tables_summary.csv",
        "jamovi_verification_checklist": output_dir / "jamovi_verification_checklist.md",
        "fig1_liwc_i_cohorts": fig1_path,
        "fig2_subreddit_pronouns_vs_absolutist": fig2_path,
        "fig3_effect_sizes_forest": fig3_path,
    }

    primary_df.to_csv(outputs_map["table1_primary_cohort"], index=False)
    sub_desc_df.to_csv(outputs_map["table2_subreddit_descriptives"], index=False)
    kw_df.to_csv(outputs_map["table2a_subreddit_kruskal_wallis"], index=False)
    pairwise_df.to_csv(outputs_map["table2b_subreddit_pairwise_holm"], index=False)
    within_df.to_csv(outputs_map["table2c_within_subreddit_stress_vs_control"], index=False)
    ols_df.to_csv(outputs_map["table3a_ols_hc3_models"], index=False)
    vif_df.to_csv(outputs_map["table3a_ols_vifs"], index=False)
    corr_df.to_csv(outputs_map["table3a_spearman_correlations"], index=False)
    logit_summary_df.to_csv(outputs_map["table3b_logistic_comparison"], index=False)
    logit_coefs_df.to_csv(outputs_map["table3b_logistic_coefficients"], index=False)
    benchmark_df.to_csv(outputs_map["table4_external_benchmark_scaffold"], index=False)
    write_benchmark_template_md(outputs_map["depression_anxiety_benchmark_template"], benchmark_df)

    master_summary = build_master_summary_csv(
        primary_df, kw_df, within_df, ols_df, logit_summary_df, benchmark_df
    )
    master_summary.to_csv(outputs_map["thesis_tables_summary"], index=False)

    write_jamovi_checklist(
        outputs_map["jamovi_verification_checklist"],
        manifest, primary_df, kw_df, logit_summary_df, extras,
    )

    # Update manifest with statistical highlights & output checksums
    manifest["regression_diagnostics"] = extras
    manifest["outputs"] = {
        key: {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        for key, path in outputs_map.items()
        if path.exists()
    }
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("Generated outputs:")
    for key, path in outputs_map.items():
        print(f"  - {path}")
    print(f"  - {manifest_path}")
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()

# Jamovi Verification Checklist

**Input file:** `/Users/bishu/Documents/antigravity_re/psycholinguistics-thesis-and-pulse/data/dreaddit_jamovi_streamlined_ready.csv`
**SHA-256:** `1e681a046956f174f71980d60b7aba351cbc8042209aa02be9cb63d8c9d3f812`
**Rows (N):** 2,838 | **Missing cells:** 0

Use this checklist to confirm that your Jamovi `.omv` output matches the reproducible Python pipeline (`dreaddit_liwc_i_analysis.py`). Small differences in the 3rd decimal place can occur if Jamovi uses slightly different tie-correction or bootstrap defaults.

---

## 1. Data Setup & Measure Types
- [ ] Open `dreaddit_jamovi_streamlined_ready.csv` in Jamovi (do **not** overwrite the raw CSV).
- [ ] Confirm `post_id` = ID, `subreddit` = Nominal, `cohort_group` = Nominal, `label` = Nominal (0 = Control, 1 = Stress).
- [ ] Confirm `word_count`, `absolutist_word_count`, `absolutist_density`, `lex_liwc_i`, `sentiment`, `social_karma`, `social_num_comments` = Continuous.
- [ ] Confirm total **N = 2,838** and `label` x `cohort_group` alignment is 1:1.

## 2. Primary Cohort Comparison (`Exploration` & `T-Tests → Independent Samples T-Test`)
- [ ] Dependent variables: `lex_liwc_i`, `absolutist_density`, `absolutist_word_count`, `sentiment`, `word_count`.
- [ ] Grouping variable: `cohort_group` (`Stress` minus `Normal_Control` — check sign convention!).
- [ ] Check **Welch's**, **Mann-Whitney U**, **Mean difference** (+ 95% CI), **Effect size (Cohen's d)**, and **Descriptives**.
- [ ] Cross-check key targets:
  - **`lex_liwc_i`**: Control M = `7.110` (SD = `4.518`), Stress M = `10.841` (SD = `4.022`), Welch's *t*(2713.6) = `23.142`, *p < .001*, Cohen's *d* = `0.875`, Hedges' *g* = `0.875`, Mann-Whitney *U* = `1469462.0`, rank-biserial *r* = `0.463`.
  - **`absolutist_density`**: Control M = `0.770` (SD = `1.148`), Stress M = `0.891` (SD = `1.182`), Welch's *t*(2823.0) = `2.758`, *p = 0.006*, Cohen's *d* = `0.104`, Hedges' *g* = `0.103`, Mann-Whitney *U* = `1072668.0`, rank-biserial *r* = `0.068`.

## 3. Subreddit Comparison (`ANOVA → Non-Parametric → One-Way ANOVA (Kruskal-Wallis)`)
- [ ] Dependent variables: `lex_liwc_i`, `absolutist_density`, `sentiment`.
- [ ] Grouping variable: `subreddit`.
- [ ] Check **ε²** (Effect size) and **DSCF pairwise comparisons** *(note: Python outputs Holm-adjusted pairwise Mann-Whitney U tests; DSCF is similarly conservative)*.
- [ ] Cross-check **`lex_liwc_i`**: Kruskal-Wallis χ²(9) = `134.00`, *p < .001*, ε² = `0.044`.
- [ ] Optional filter check: use Jamovi **Filters** (`subreddit == 'anxiety'` and then `subreddit == 'ptsd'`) and repeat Independent Samples T-Test on `lex_liwc_i` to verify within-subreddit Stress vs. Control contrasts against `outputs/table2c_within_subreddit_stress_vs_control.csv`.

## 4. Regression & Logistic Checks (`Regression → Linear Regression` & `Binomial Logistic Regression`)
- [ ] **Linear Regression** (DV = `lex_liwc_i`; Covariates = `label`, `word_count`, `absolutist_density`, `sentiment`, `social_karma`, `social_num_comments`): confirm point estimates match `OLS_2_Covariates_Raw` in `outputs/table3a_ols_hc3_models.csv`. *(Note: Jamovi's standard Linear Regression uses classical OLS SEs; Python additionally uses **HC3 heteroskedasticity-consistent SEs**, which are preferred for reporting in the thesis.)*
- [ ] **Binomial Logistic Regression** (DV = `label`, reference level = `0` / `Normal_Control`):
  - Model 1 (`lex_liwc_i` only): McFadden's *R*² = `0.1256`, AIC = `3438.4`, in-sample AUC = `0.7315`.
  - Model 2 (`absolutist_density` only): McFadden's *R*² = `0.0019`, AIC = `3924.0`, in-sample AUC = `0.5340`.
  - Model 3 (`lex_liwc_i` + `absolutist_density`): McFadden's *R*² = `0.1265`, AIC = `3436.6`, in-sample AUC = `0.7319`.
  - Check **ROC curve / AUC** under *Prediction* in Jamovi; remember to also cite Python's **5-fold stratified CV AUC** (`outputs/table3b_logistic_comparison.csv`) to guard against optimism.

## 5. Scope & Thesis Reporting Check
- [ ] Verify that **depression** is explicitly scoped as an **external literature comparison** (`Tier_B_External_Literature` in `outputs/table4_external_benchmark_scaffold.csv`) — **never** claimed as a direct label inside Dreaddit (N = 2,838).
- [ ] Verify that **anxiety** (`r/anxiety`) and **PTSD** (`r/ptsd`) are described as Reddit community proxies rather than clinically diagnosed patient samples.
- [ ] Note complete-case N = `2,838` for covariate regression models.

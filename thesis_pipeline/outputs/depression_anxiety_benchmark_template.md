# Depression & Anxiety Benchmark Template (Strictly Scoped)

> **Scope Guardrail:** `data/dreaddit_jamovi_streamlined_ready.csv` (`N = 2,838`) contains **NO clinical depression label**. Do **not** merge Tier B external literature rows into `N = 2,838`. First-person singular pronoun usage (`lex_liwc_i`) is framed as a **transdiagnostic self-focus / distress marker** (consistent with Tackman et al., 2019).

---

## Tier A — Empirical Findings from Dreaddit (`N = 2,838`)
| Source | Contrast | Marker | Unit | Sample Size | Descriptives | Effect Size | Comparability Note |
|---|---|---|---|---|---|---|---|
| This thesis (dreaddit_jamovi_streamlined_ready.csv) | All Stress vs. Normal_Control (binary Reddit label) | lex_liwc_i (LIWC "I") | Individual post segment | N = 2838 (Ctrl=1350, Stress=1488) | Ctrl M=7.11 (SD=4.52); Stress M=10.84 (SD=4.02) | Hedges' g = 0.875 [0.797, 0.957]; Cliff's d = 0.463 | Primary empirical benchmark; directly testable in CSV. |
| This thesis (dreaddit_jamovi_streamlined_ready.csv) | All Stress vs. Normal_Control (binary Reddit label) | absolutist_density | Individual post segment | N = 2838 (Ctrl=1350, Stress=1488) | Ctrl M=0.770 (SD=1.148); Stress M=0.891 (SD=1.182) | Hedges' g = 0.103 [0.031, 0.178]; Cliff's d = 0.068 | Secondary marker; compare magnitude & skewness vs. lex_liwc_i. |
| This thesis (Dreaddit internal subset) | r/anxiety forum baseline (overall subset) | lex_liwc_i (LIWC "I") & absolutist_density | Individual post segment | n = 503 (65.8% labeled Stress) | LIWC I M=10.40 (SD=4.43); AbsDens M=1.006 (SD=1.317) | See Table 2b for Holm-adjusted pairwise contrasts vs. other subreddits | Direct anxiety/trauma-forum proxy inside Dreaddit (NOT clinically diagnosed). |
| This thesis (Dreaddit within-subreddit contrast) | Stress vs. Control WITHIN r/anxiety | lex_liwc_i (LIWC "I") | Individual post segment | n = 503 (Ctrl=172, Stress=331) | Ctrl M=7.93 (SD=4.25); Stress M=11.68 (SD=3.95) | Hedges' g = 0.924 [0.747, 1.119]; Cliff's d = 0.468 | Tests acute stress signal above anxiety/trauma-forum baseline. |
| This thesis (Dreaddit internal subset) | r/ptsd forum baseline (overall subset) | lex_liwc_i (LIWC "I") & absolutist_density | Individual post segment | n = 584 (56.8% labeled Stress) | LIWC I M=9.91 (SD=4.79); AbsDens M=0.867 (SD=1.162) | See Table 2b for Holm-adjusted pairwise contrasts vs. other subreddits | Direct anxiety/trauma-forum proxy inside Dreaddit (NOT clinically diagnosed). |
| This thesis (Dreaddit within-subreddit contrast) | Stress vs. Control WITHIN r/ptsd | lex_liwc_i (LIWC "I") | Individual post segment | n = 584 (Ctrl=252, Stress=332) | Ctrl M=7.54 (SD=4.82); Stress M=11.71 (SD=3.91) | Hedges' g = 0.963 [0.783, 1.149]; Cliff's d = 0.494 | Tests acute stress signal above anxiety/trauma-forum baseline. |

---

## Tier B — Published External Literature Benchmarks (DO NOT POOL with `N = 2,838`)
| Source | Contrast | Marker | Unit | Sample Size | Descriptives | Effect Size | Comparability Note |
|---|---|---|---|---|---|---|---|
| Rude, Gortner, & Pennebaker (2004), Cognition & Emotion | Depression: Currently vs. Formerly vs. Never Depressed (student essays) | LIWC 1st-person singular ("I, me, my") & strict "I" | Individual essay | College students (external sample) | 1st-pers: Dep=12.17% (SD=2.91), Former=10.76% (SD=3.10), Never=10.76% (SD=2.51); Strict "I": Dep=8.50% (2.22), Former=7.88% (2.15), Never=7.27% (2.02) | Elevated in currently depressed vs. never-depressed controls | Depression is an external benchmark only (no depression label in Dreaddit CSV). Essay task differs from Reddit posts. |
| Edwards & Holtzman (2017), Journal of Research in Personality, 68, 63-68 | Depression severity x 1st-person singular pronoun use (meta-analysis) | 1st-person singular pronouns ("I, me, my") | Meta-analytic correlation across studies | Meta-analysis (multiple independent studies) | Fixed-effects mean correlation | r = 0.13, 95% CI [0.10, 0.16], p < .001 (approx. d ~ 0.26) | Small-to-moderate reliable link; compare cautiously with binary Stress vs. Control g in Reddit. |
| Tackman et al. (2019), JPSP, 116(5), 817-834 | Depression, negative emotionality, & I-talk (multi-lab synthesis) | I-talk (1st-person singular pronouns) | Multi-lab pooled individual-level data | N = 4,754 (external pooled labs) | Correlation attenuated after controlling for general negative emotionality | r = 0.10, 95% CI [0.07, 0.13] | Key theoretical anchor: I-talk tracks transdiagnostic distress/negative emotionality, NOT depression uniquely. |
| Brockmeyer et al. (2015), Frontiers in Psychology | Depression & anxiety symptoms x self-referent language (valenced recall) | LIWC 1st-person singular pronouns (proxy for SFA) | Individual autobiographical recall | External sample | Significant only in negative (not positive) memory recall; tied to brooding | Context-dependent correlation across internalizing symptoms | Supports framing lex_liwc_i as self-focused attention (SFA) under negative/stressful framing. |
| Zimmermann et al. (2017), Clinical Psychology & Psychotherapy | Longitudinal prediction of depressive symptoms (clinical inpatients) | Spoken 1st-person singular pronouns (me/my vs. I) | Individual clinical interview | External inpatient sample | Predicts future depressive symptoms controlling for baseline severity | Prospective regression effect (especially objective/possessive pronouns) | Highlights value of distinguishing subjective 'I' (lex_liwc_i) from full 1st-person singular ('I, me, my'). |
| Al-Mosaiwi & Johnstone (2018), Clinical Psychological Science | Anxiety, depression, & suicidal ideation vs. control forums (63 forums) | Absolutist words (% of words) | Forum-level aggregate (~6,400 members) | 63 internet forums (~6,400 users) | Control M=0.97%; Anxiety & Depression M=1.45% (Depression SD=1.00); Suicidal ideation M=1.80% (SD=1.04) | Forum-level d > 3.14 (clinical vs. control); d > 1.71 (SI vs. anxiety/dep) | CRITICAL: Forum-level aggregation yields far larger d than post-level d; do NOT equate magnitudes directly. |

---

## Tier C — Placeholder for Future Separate Depression Dataset
| Source | Contrast | Marker | Unit | Sample Size | Descriptives | Effect Size | Comparability Note |
|---|---|---|---|---|---|---|---|
| [Optional: attach separate depression dataset, e.g., r/depression / CLPsych] | Depression vs. Control (NOT YET LOADED) | lex_liwc_i & absolutist_density (harmonized dictionary) | Individual post | [Pending external CSV] | [To be computed separately] | [To be computed separately] | Do not claim direct depression findings from Dreaddit CSV unless a separate dataset is added. |

---

### Methodological Notes for Thesis Discussion
1. **Unit-of-analysis mismatch:** Forum-level Cohen's *d* (e.g., Al-Mosaiwi & Johnstone, 2018: *d* > 3.14) collapses thousands of words per forum, dramatically shrinking within-group variance relative to post-level Dreaddit contrasts (*g* = 0.875 for `lex_liwc_i`, *g* = 0.103 for `absolutist_density`). Never equate them directly.
2. **Clinical proxy nuance:** `r/anxiety` and `r/ptsd` inside Dreaddit are topic-defined community forums, not clinically diagnosed patient samples.
3. **Dictionary boundary:** `lex_liwc_i` in Dreaddit represents the LIWC `"I"` category (1st-person singular percentage); check exact dictionary overlap (strict `"I"` vs. `"I, me, my"`) when comparing across studies (e.g., Rude et al., 2004; Zimmermann et al., 2017).

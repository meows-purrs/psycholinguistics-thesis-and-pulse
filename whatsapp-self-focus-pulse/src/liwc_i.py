"""
First-person singular ("I"-talk / lex_liwc_i), collective ("we"), and
other-focus ("you") pronoun scoring module.

Important framing:
- Transparent, open-source LIWC-inspired proxy for English pronouns — NOT
  proprietary LIWC-22 software.
- Hinglish / non-English code-switched pronouns (e.g., *main*, *mujhe*, *mera*,
  *meri*, *mere*, *hum*, *tum*) are NOT counted by the English `lex_liwc_i` lexicon.
  They ARE included in `combined_self_focus_pct` (English + Hinglish).
- Output bands are playful, NON-CLINICAL Self-Focus indicators anchored solely
  for context to empirical Dreaddit means (Normal_Control ≈ 7.11%, Stress ≈ 10.84%).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

# Empirical non-diagnostic reference anchors from Dreaddit (N = 2,838)
DREADDIT_CONTROL_MEAN = 7.11
DREADDIT_STRESS_MEAN = 10.84

# Core English first-person singular pronoun lexicon
CORE_I_TOKENS = frozenset({"i", "me", "my", "mine", "myself"})
CORE_I_CONTRACTIONS = frozenset({"i'm", "i've", "i'll", "i'd"})
INFORMAL_IM_TOKEN = "im"

# Collective ("we/us") & Other-focus ("you/your") English pronoun lexicons
WE_TOKENS = frozenset({"we", "us", "our", "ours", "ourselves", "we're", "we've", "we'll", "we'd", "let's"})
YOU_TOKENS = frozenset({"you", "your", "yours", "yourself", "yourselves", "you're", "you've", "you'll", "you'd"})

# Roman Hinglish pronouns. Counted ONLY in `combined_self_focus_pct` (and the
# matching combined we/you rates). They never enter `lex_liwc_i`.
HINGLISH_SELF_TOKENS = frozenset({
    "main", "mein", "mai", "mujhe", "mujhko", "mujhse", "mujh",
    "mera", "meri", "mere", "meraa", "apna", "apni", "apne", "khud", "khudko",
})
HINGLISH_WE_TOKENS = frozenset({
    "hum", "ham", "humne", "humein", "hume", "humko", "hamne", "hamko",
    "hamara", "hamari", "hamare", "humara", "humari", "humare",
})
HINGLISH_YOU_TOKENS = frozenset({
    "tum", "tu", "tera", "teri", "tere", "tujhe", "tujhko", "tumko",
    "tumhara", "tumhari", "tumhare", "aap", "aapka", "aapki", "aapke",
})

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc`]")


def tokenize_english_words(text: str) -> list[str]:
    """
    Tokenize cleaned English words while stripping URLs and normalizing
    curly apostrophes so contractions like "I'm" remain single tokens.
    """
    if not text:
        return []
    cleaned = _URL_RE.sub(" ", str(text))
    cleaned = _APOSTROPHE_RE.sub("'", cleaned)
    return [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]


def build_pronoun_lexicon(include_informal_im: bool = False) -> frozenset[str]:
    """Return active first-person singular pronoun token set."""
    lex = set(CORE_I_TOKENS | CORE_I_CONTRACTIONS)
    if include_informal_im:
        lex.add(INFORMAL_IM_TOKEN)
    return frozenset(lex)


def classify_self_focus_band(liwc_i_pct: float) -> Tuple[str, str]:
    """
    Map `lex_liwc_i` percentage to a playful, strictly non-clinical band.
    Returns (band_label, band_description).
    """
    if not np.isfinite(liwc_i_pct):
        return ("Insufficient Data", "Not enough English tokens to compute a reliable index.")
    if liwc_i_pct < DREADDIT_CONTROL_MEAN:
        return (
            "Low / Chatty",
            "Below the Dreaddit everyday-control average (~7.11%) — leaning outward, conversational, or action-focused.",
        )
    if liwc_i_pct <= DREADDIT_STRESS_MEAN:
        return (
            "Balanced",
            "Between the Dreaddit control (~7.11%) and stress (~10.84%) research averages — a lively mix of sharing and chatting.",
        )
    return (
        "Elevated Self-Focus",
        "Above the Dreaddit stress-cohort average (~10.84%) — lots of 'I/me/my' lately (common when venting, storytelling, or planning — not a diagnosis!).",
    )


def score_messages(df: pd.DataFrame, include_informal_im: bool = False) -> Dict[str, Any]:
    """
    Compute per-message counts, daily aggregates, 7d/30d word-weighted rolling
    trends, pronoun mix (`I` vs `We` vs `You` vs `Other`), token breakdown,
    per-sender summary, and overall KPIs.
    """
    lexicon_i = build_pronoun_lexicon(include_informal_im=include_informal_im)

    if df.empty:
        empty_daily = pd.DataFrame(
            columns=["date", "messages", "words", "i_count", "we_count", "you_count", "daily_liwc_i_pct", "rolling_7d_pct", "rolling_30d_pct"]
        )
        return {
            "summary": {
                "total_messages": 0,
                "total_words": 0,
                "i_pronoun_count": 0,
                "lex_liwc_i_pct": float("nan"),
                "we_count": 0,
                "we_pct": 0.0,
                "you_count": 0,
                "you_pct": 0.0,
                "other_word_pct": 0.0,
                "hinglish_self_count": 0,
                "hinglish_we_count": 0,
                "hinglish_you_count": 0,
                "combined_self_count": 0,
                "combined_we_count": 0,
                "combined_you_count": 0,
                "combined_self_focus_pct": 0.0,
                "combined_we_pct": 0.0,
                "combined_you_pct": 0.0,
                "band": "Insufficient Data",
                "band_description": "No scorable messages found.",
                "unique_active_days": 0,
                "mean_words_per_message": 0.0,
                "messages_per_active_day": 0.0,
                "rolling_7d_latest": float("nan"),
                "rolling_30d_latest": float("nan"),
                "delta_7d_vs_30d": float("nan"),
                "include_informal_im": bool(include_informal_im),
                "dreaddit_control_mean": DREADDIT_CONTROL_MEAN,
                "dreaddit_stress_mean": DREADDIT_STRESS_MEAN,
            },
            "daily": empty_daily,
            "token_counts": {},
            "by_sender": pd.DataFrame(
                columns=[
                    "sender", "messages", "words", "i_count", "we_count", "you_count",
                    "lex_liwc_i_pct", "we_pct", "you_pct", "other_pct", "avg_words_per_msg", "band",
                ]
            ),
        }

    word_counts = []
    i_counts = []
    we_counts = []
    you_counts = []
    hs_counts = []
    hw_counts = []
    hy_counts = []
    token_counts: Dict[str, int] = {}

    for text in df["text"].astype(str):
        toks = tokenize_english_words(text)
        w = len(toks)
        i_hits = [t for t in toks if t in lexicon_i]
        we_hits = [t for t in toks if t in WE_TOKENS]
        you_hits = [t for t in toks if t in YOU_TOKENS]
        hs_hits = [t for t in toks if t in HINGLISH_SELF_TOKENS]
        hw_hits = [t for t in toks if t in HINGLISH_WE_TOKENS]
        hy_hits = [t for t in toks if t in HINGLISH_YOU_TOKENS]

        word_counts.append(w)
        i_counts.append(len(i_hits))
        we_counts.append(len(we_hits))
        you_counts.append(len(you_hits))
        hs_counts.append(len(hs_hits))
        hw_counts.append(len(hw_hits))
        hy_counts.append(len(hy_hits))
        for h in i_hits:
            token_counts[h] = token_counts.get(h, 0) + 1

    work = df[["timestamp", "date", "sender"]].copy()
    work["words"] = np.asarray(word_counts, dtype=int)
    work["i_count"] = np.asarray(i_counts, dtype=int)
    work["we_count"] = np.asarray(we_counts, dtype=int)
    work["you_count"] = np.asarray(you_counts, dtype=int)
    work["hs_count"] = np.asarray(hs_counts, dtype=int)
    work["hw_count"] = np.asarray(hw_counts, dtype=int)
    work["hy_count"] = np.asarray(hy_counts, dtype=int)
    work = work[work["words"] > 0].copy()

    if work.empty:
        return score_messages(df.iloc[0:0], include_informal_im=include_informal_im)

    daily_raw = (
        work.groupby("date", as_index=False)
        .agg(
            messages=("words", "count"),
            words=("words", "sum"),
            i_count=("i_count", "sum"),
            we_count=("we_count", "sum"),
            you_count=("you_count", "sum"),
        )
        .sort_values("date")
    )
    full_range = pd.date_range(daily_raw["date"].min(), daily_raw["date"].max(), freq="D")
    daily = (
        daily_raw.set_index("date")
        .reindex(full_range, fill_value=0)
        .rename_axis("date")
        .reset_index()
    )
    daily["daily_liwc_i_pct"] = np.where(
        daily["words"] > 0, 100.0 * daily["i_count"] / daily["words"], np.nan
    )

    w7 = daily["words"].rolling(window=7, min_periods=1).sum()
    i7 = daily["i_count"].rolling(window=7, min_periods=1).sum()
    daily["rolling_7d_pct"] = np.where(w7 > 0, 100.0 * i7 / w7, np.nan)

    w30 = daily["words"].rolling(window=30, min_periods=1).sum()
    i30 = daily["i_count"].rolling(window=30, min_periods=1).sum()
    daily["rolling_30d_pct"] = np.where(w30 > 0, 100.0 * i30 / w30, np.nan)

    total_messages = int(len(work))
    total_words = int(work["words"].sum())
    total_i = int(work["i_count"].sum())
    total_we = int(work["we_count"].sum())
    total_you = int(work["you_count"].sum())
    total_hs = int(work["hs_count"].sum())
    total_hw = int(work["hw_count"].sum())
    total_hy = int(work["hy_count"].sum())
    combined_self = total_i + total_hs
    combined_we = total_we + total_hw
    combined_you = total_you + total_hy
    overall_pct = 100.0 * total_i / total_words if total_words > 0 else float("nan")
    we_pct = 100.0 * total_we / total_words if total_words > 0 else 0.0
    you_pct = 100.0 * total_you / total_words if total_words > 0 else 0.0
    other_pct = max(0.0, 100.0 - (overall_pct if np.isfinite(overall_pct) else 0.0) - we_pct - you_pct)
    combined_self_pct = 100.0 * combined_self / total_words if total_words > 0 else 0.0
    combined_we_pct = 100.0 * combined_we / total_words if total_words > 0 else 0.0
    combined_you_pct = 100.0 * combined_you / total_words if total_words > 0 else 0.0

    band, band_desc = classify_self_focus_band(overall_pct)
    unique_days = int((daily_raw["words"] > 0).sum())
    latest_7d = float(daily["rolling_7d_pct"].dropna().iloc[-1]) if daily["rolling_7d_pct"].notna().any() else float("nan")
    latest_30d = float(daily["rolling_30d_pct"].dropna().iloc[-1]) if daily["rolling_30d_pct"].notna().any() else float("nan")
    delta_7_30 = latest_7d - latest_30d if (np.isfinite(latest_7d) and np.isfinite(latest_30d)) else float("nan")

    by_sender = (
        work.groupby("sender", as_index=False)
        .agg(
            messages=("words", "count"),
            words=("words", "sum"),
            i_count=("i_count", "sum"),
            we_count=("we_count", "sum"),
            you_count=("you_count", "sum"),
            hinglish_self_count=("hs_count", "sum"),
            hinglish_we_count=("hw_count", "sum"),
            hinglish_you_count=("hy_count", "sum"),
        )
    )
    by_sender["combined_self_count"] = by_sender["i_count"] + by_sender["hinglish_self_count"]
    by_sender["combined_we_count"] = by_sender["we_count"] + by_sender["hinglish_we_count"]
    by_sender["combined_you_count"] = by_sender["you_count"] + by_sender["hinglish_you_count"]
    by_sender["lex_liwc_i_pct"] = np.where(by_sender["words"] > 0, 100.0 * by_sender["i_count"] / by_sender["words"], np.nan)
    by_sender["we_pct"] = np.where(by_sender["words"] > 0, 100.0 * by_sender["we_count"] / by_sender["words"], 0.0)
    by_sender["you_pct"] = np.where(by_sender["words"] > 0, 100.0 * by_sender["you_count"] / by_sender["words"], 0.0)
    by_sender["combined_self_focus_pct"] = np.where(
        by_sender["words"] > 0, 100.0 * by_sender["combined_self_count"] / by_sender["words"], np.nan
    )
    by_sender["combined_we_pct"] = np.where(
        by_sender["words"] > 0, 100.0 * by_sender["combined_we_count"] / by_sender["words"], 0.0
    )
    by_sender["combined_you_pct"] = np.where(
        by_sender["words"] > 0, 100.0 * by_sender["combined_you_count"] / by_sender["words"], 0.0
    )
    by_sender["other_pct"] = np.maximum(
        0.0, 100.0 - by_sender["lex_liwc_i_pct"].fillna(0.0) - by_sender["we_pct"] - by_sender["you_pct"]
    )
    by_sender["avg_words_per_msg"] = np.where(by_sender["messages"] > 0, by_sender["words"] / by_sender["messages"], 0.0)
    by_sender["band"] = by_sender["lex_liwc_i_pct"].map(lambda v: classify_self_focus_band(v)[0])
    by_sender = by_sender.sort_values("words", ascending=False).reset_index(drop=True)

    summary = {
        "total_messages": total_messages,
        "total_words": total_words,
        "i_pronoun_count": total_i,
        "lex_liwc_i_pct": round(float(overall_pct), 2),
        "we_count": total_we,
        "we_pct": round(float(we_pct), 2),
        "you_count": total_you,
        "you_pct": round(float(you_pct), 2),
        "other_word_pct": round(float(other_pct), 2),
        "hinglish_self_count": total_hs,
        "hinglish_we_count": total_hw,
        "hinglish_you_count": total_hy,
        "combined_self_count": int(combined_self),
        "combined_we_count": int(combined_we),
        "combined_you_count": int(combined_you),
        "combined_self_focus_pct": round(float(combined_self_pct), 2),
        "combined_we_pct": round(float(combined_we_pct), 2),
        "combined_you_pct": round(float(combined_you_pct), 2),
        "band": band,
        "band_description": band_desc,
        "unique_active_days": unique_days,
        "mean_words_per_message": round(float(total_words / total_messages), 2),
        "messages_per_active_day": round(float(total_messages / max(unique_days, 1)), 2),
        "rolling_7d_latest": round(latest_7d, 2) if np.isfinite(latest_7d) else None,
        "rolling_30d_latest": round(latest_30d, 2) if np.isfinite(latest_30d) else None,
        "delta_7d_vs_30d": round(delta_7_30, 2) if np.isfinite(delta_7_30) else None,
        "include_informal_im": bool(include_informal_im),
        "dreaddit_control_mean": DREADDIT_CONTROL_MEAN,
        "dreaddit_stress_mean": DREADDIT_STRESS_MEAN,
    }

    sorted_tokens = dict(sorted(token_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return {
        "summary": summary,
        "daily": daily,
        "token_counts": sorted_tokens,
        "by_sender": by_sender,
    }

"""
First-person singular pronoun ("I"-talk / lex_liwc_i) scoring module.

Important framing:
- This module implements a transparent, open-source LIWC-inspired proxy for
  English first-person singular pronouns (`i`, `me`, `my`, `mine`, `myself`,
  and standard contractions `i'm`, `i've`, `i'll`, `i'd`). It is NOT the
  proprietary LIWC-22 software.
- Hinglish / non-English code-switched pronouns (e.g., *main*, *mujhe*, *mera*,
  *meri*, *mere*) are NOT counted by the English lexicon and will depress
  estimated rates in bilingual chats.
- Output bands are playful, NON-CLINICAL Self-Focus indicators anchored to
  empirical Dreaddit research reference means (Normal_Control ≈ 7.11%,
  Stress ≈ 10.84%). Never interpret as a diagnosis or clinical score.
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
            "Below the Dreaddit everyday-control average (~7.11%) — your messages lean outward, conversational, or action-focused.",
        )
    if liwc_i_pct <= DREADDIT_STRESS_MEAN:
        return (
            "Balanced",
            "Right between the Dreaddit control (~7.11%) and stress (~10.84%) research averages — typical mix of sharing and chatting.",
        )
    return (
        "Elevated Self-Focus",
        "Above the Dreaddit stress-cohort average (~10.84%) — lots of 'I/me/my' lately (common when venting, journaling, or reflecting — not a diagnosis!).",
    )


def score_messages(df: pd.DataFrame, include_informal_im: bool = False) -> Dict[str, Any]:
    """
    Compute per-message counts, daily aggregates, 7d/30d word-weighted rolling
    trends, aggregate token breakdown, per-sender summary, and overall KPIs.
    """
    lexicon = build_pronoun_lexicon(include_informal_im=include_informal_im)

    if df.empty:
        empty_daily = pd.DataFrame(
            columns=["date", "messages", "words", "i_count", "daily_liwc_i_pct", "rolling_7d_pct", "rolling_30d_pct"]
        )
        return {
            "summary": {
                "total_messages": 0,
                "total_words": 0,
                "i_pronoun_count": 0,
                "lex_liwc_i_pct": float("nan"),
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
            "by_sender": pd.DataFrame(columns=["sender", "messages", "words", "i_count", "lex_liwc_i_pct", "band"]),
        }

    word_counts = []
    i_counts = []
    token_counts: Dict[str, int] = {}

    for text in df["text"].astype(str):
        toks = tokenize_english_words(text)
        w = len(toks)
        hits = [t for t in toks if t in lexicon]
        word_counts.append(w)
        i_counts.append(len(hits))
        for h in hits:
            token_counts[h] = token_counts.get(h, 0) + 1

    work = df[["timestamp", "date", "sender"]].copy()
    work["words"] = np.asarray(word_counts, dtype=int)
    work["i_count"] = np.asarray(i_counts, dtype=int)
    # Keep only messages with >= 1 scorable English word for fair rate math
    work = work[work["words"] > 0].copy()

    if work.empty:
        return score_messages(df.iloc[0:0], include_informal_im=include_informal_im)

    # Aggregate daily time series over continuous calendar index so 7d/30d are true calendar windows
    daily_raw = (
        work.groupby("date", as_index=False)
        .agg(messages=("words", "count"), words=("words", "sum"), i_count=("i_count", "sum"))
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

    # Word-weighted 7-day and 30-day rolling pronoun percentages (avoids noisy short-day bias)
    w7 = daily["words"].rolling(window=7, min_periods=1).sum()
    i7 = daily["i_count"].rolling(window=7, min_periods=1).sum()
    daily["rolling_7d_pct"] = np.where(w7 > 0, 100.0 * i7 / w7, np.nan)

    w30 = daily["words"].rolling(window=30, min_periods=1).sum()
    i30 = daily["i_count"].rolling(window=30, min_periods=1).sum()
    daily["rolling_30d_pct"] = np.where(w30 > 0, 100.0 * i30 / w30, np.nan)

    total_messages = int(len(work))
    total_words = int(work["words"].sum())
    total_i = int(work["i_count"].sum())
    overall_pct = 100.0 * total_i / total_words if total_words > 0 else float("nan")
    band, band_desc = classify_self_focus_band(overall_pct)

    unique_days = int((daily_raw["words"] > 0).sum())
    latest_7d = float(daily["rolling_7d_pct"].dropna().iloc[-1]) if daily["rolling_7d_pct"].notna().any() else float("nan")
    latest_30d = float(daily["rolling_30d_pct"].dropna().iloc[-1]) if daily["rolling_30d_pct"].notna().any() else float("nan")
    delta_7_30 = latest_7d - latest_30d if (np.isfinite(latest_7d) and np.isfinite(latest_30d)) else float("nan")

    # Per-sender aggregate metrics only
    by_sender = (
        work.groupby("sender", as_index=False)
        .agg(messages=("words", "count"), words=("words", "sum"), i_count=("i_count", "sum"))
    )
    by_sender["lex_liwc_i_pct"] = np.where(
        by_sender["words"] > 0, 100.0 * by_sender["i_count"] / by_sender["words"], np.nan
    )
    by_sender["band"] = by_sender["lex_liwc_i_pct"].map(lambda v: classify_self_focus_band(v)[0])
    by_sender = by_sender.sort_values("words", ascending=False).reset_index(drop=True)

    summary = {
        "total_messages": total_messages,
        "total_words": total_words,
        "i_pronoun_count": total_i,
        "lex_liwc_i_pct": round(float(overall_pct), 2),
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

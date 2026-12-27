"""
Aggregate behavioral rhythm, conversational-style metrics, playful non-clinical
member nicknames, and privacy-safe group report exporters.

Privacy guarantee:
- Returns ONLY aggregate numeric metrics, hour/weekday histograms, and playful
  archetype labels.
- Never stores, returns, or exports raw message text or raw URLs.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from collections import Counter

from liwc_i import (
    DREADDIT_CONTROL_MEAN,
    DREADDIT_STRESS_MEAN,
    HINGLISH_SELF_TOKENS,
    HINGLISH_WE_TOKENS,
    HINGLISH_YOU_TOKENS,
    WE_TOKENS,
    YOU_TOKENS,
    tokenize_english_words,
)

WEEKDAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NIGHT_HOURS = frozenset({22, 23, 0, 1, 2, 3})  # 10 PM–4 AM
DAYTIME_HOURS = frozenset(range(8, 18))  # 8 AM–6 PM

# Laugh tokens & common Unicode emoji ranges (counts only — never stores matched text)
_LAUGH_RE = re.compile(
    r"\b(?:ha(?:ha)+h?|he(?:he)+h?|lol+z?|lmao+o?|rofl+|xd+|lmfao+)\b",
    re.IGNORECASE,
)
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)
_URL_COUNT_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_ELONG_RE = re.compile(r"([A-Za-z])\1{2,}")
_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "it", "that", "this",
    "with", "was", "are", "be", "have", "just", "so", "but", "not", "you", "your", "we", "our",
    "i", "me", "my", "mine", "myself", "im", "its", "they", "them", "their", "she", "her", "he",
    "his", "at", "from", "as", "if", "then", "than", "too", "very", "can", "will", "would",
    "could", "should", "about", "into", "out", "up", "what", "when", "where", "who", "how",
    "why", "do", "did", "does", "doing", "been", "being", "am", "let", "lets", "ok", "okay",
    "yeah", "yep", "yes", "no", "nah", "hai", "hoon", "ho", "ka", "ki", "ke", "se", "ko", "ne",
    "par", "bhi", "toh", "aur", "ya", "kya", "nahi", "nahin", "tha", "thi", "the", "hain",
    "mein", "main", "mera", "meri", "mere", "hum", "ham", "tum", "aap",
}) | set(WE_TOKENS) | set(YOU_TOKENS) | set(HINGLISH_SELF_TOKENS) | set(HINGLISH_WE_TOKENS) | set(HINGLISH_YOU_TOKENS)

# Playful, strictly NON-CLINICAL archetype metadata
ARCHETYPES: Dict[str, Tuple[str, str, str]] = {
    "midnight_essayist": ("🦉", "Midnight Essayist", "Drops thoughtful mini-essays after dark."),
    "night_owl": ("🌙", "Night-Owl Texter", "Most lively when everyone else is half-asleep."),
    "early_bird": ("🌅", "Early-Bird Spark", "Brings the first hello before breakfast."),
    "question_detective": ("❓", "Question Detective", "Keeps the chat curious with great questions."),
    "team_rallyer": ("🫶", "Team Rallyer", "Glues the group together with 'we / us / let's'."),
    "reaction_captain": ("😂", "Reaction Captain", "High laugh & emoji energy in every scroll."),
    "main_character": ("🪞", "Main Character", "High 'I/me/my' share — classic storyteller vibes."),
    "spotlight_giver": ("🤝", "Spotlight Giver", "Frequently checks in with 'you / your'."),
    "one_word_sprinter": ("⚡", "One-Word Sprinter", "Quick-fire bursts and snappy replies."),
    "storyteller_scroll": ("📜", "Storyteller Scroll", "Saves up the best tales for longer texts."),
    "link_dropper": ("🔗", "Link Dropper", "The unofficial curator of cool finds."),
    "steady_conversationalist": ("💬", "Steady Voice", "Easygoing balance across rhythm and style."),
}

MAX_REPLY_GAP_MINUTES = 240.0  # ignore overnight/multi-day gaps in reply-latency median
BURST_GAP_MINUTES = 2.0        # consecutive messages by same sender within 2 min


def _count_emojis(text: str) -> int:
    """Count individual emoji characters in a message (approximate cluster count)."""
    count = 0
    for match in _EMOJI_RE.findall(text):
        count += len(match)
    return count


def _safe_hour_label(hour: Optional[int]) -> str:
    if hour is None or not np.isfinite(hour):
        return "N/A"
    h = int(hour) % 24
    suffix = "AM" if h < 12 else "PM"
    h12 = 12 if h % 12 == 0 else h % 12
    return f"{h12} {suffix}"


def _count_exclaim(text: str) -> int:
    return str(text).count("!")


def _count_elongations(text: str) -> int:
    return len(_ELONG_RE.findall(str(text)))


def _signature_words(texts: List[str], limit: int = 3) -> List[str]:
    """Repeated content words only (count >= 2). Never returns a full message."""
    counts: Counter = Counter()
    for text in texts:
        for tok in tokenize_english_words(text):
            if len(tok) < 3 or tok in _STOPWORDS:
                continue
            counts[tok] += 1
    repeated = [(word, count) for word, count in counts.most_common() if count >= 2]
    return [word for word, _count in repeated[:limit]]


def _compute_dynamics(df_sorted: pd.DataFrame) -> Dict[str, Any]:
    """
    Per-sender reply latency, burstiness, reply share, and follow-up questions.

    A reply is a message from a different sender within 240 minutes.
    A follow-up is a reply that also contains a question mark.
    """
    reply_gaps: Dict[str, List[float]] = {}
    burst_hits: Dict[str, int] = {}
    reply_hits: Dict[str, int] = {}
    follow_hits: Dict[str, int] = {}
    sender_totals: Dict[str, int] = {}
    all_gaps: List[float] = []
    total_replies = 0
    total_followups = 0

    prev_sender: Optional[str] = None
    prev_ts: Optional[pd.Timestamp] = None

    for row in df_sorted.itertuples(index=False):
        sender = str(row.sender)
        ts = row.timestamp
        sender_totals[sender] = sender_totals.get(sender, 0) + 1
        is_question = bool(getattr(row, "has_question", False))

        if prev_sender is not None and prev_ts is not None:
            gap_min = (ts - prev_ts).total_seconds() / 60.0
            if gap_min >= 0:
                if sender == prev_sender and gap_min <= BURST_GAP_MINUTES:
                    burst_hits[sender] = burst_hits.get(sender, 0) + 1
                elif sender != prev_sender and gap_min <= MAX_REPLY_GAP_MINUTES:
                    reply_gaps.setdefault(sender, []).append(gap_min)
                    all_gaps.append(gap_min)
                    reply_hits[sender] = reply_hits.get(sender, 0) + 1
                    total_replies += 1
                    if is_question:
                        follow_hits[sender] = follow_hits.get(sender, 0) + 1
                        total_followups += 1

        prev_sender = sender
        prev_ts = ts

    total_messages = max(sum(sender_totals.values()), 1)
    median_replies: Dict[str, Optional[float]] = {}
    burst_ratios: Dict[str, float] = {}
    reply_shares: Dict[str, float] = {}
    follow_shares: Dict[str, float] = {}
    for sender, total in sender_totals.items():
        gaps = reply_gaps.get(sender, [])
        median_replies[sender] = round(float(np.median(gaps)), 1) if gaps else None
        burst_ratios[sender] = round(100.0 * burst_hits.get(sender, 0) / max(total, 1), 1)
        reply_shares[sender] = round(100.0 * reply_hits.get(sender, 0) / max(total, 1), 1)
        follow_shares[sender] = round(100.0 * follow_hits.get(sender, 0) / max(total, 1), 1)

    return {
        "median_reply_min": median_replies,
        "burst_pct": burst_ratios,
        "reply_share_pct": reply_shares,
        "followup_pct": follow_shares,
        "group_median_reply_min": round(float(np.median(all_gaps)), 1) if all_gaps else None,
        "group_reply_share_pct": round(100.0 * total_replies / total_messages, 1),
        "group_followup_pct": round(100.0 * total_followups / total_messages, 1),
    }


def _score_archetypes_for_row(row: Dict[str, Any], cohort_stats: Dict[str, Dict[str, float]]) -> List[Tuple[str, float, str]]:
    """
    Score playful linguistic archetypes deterministically from a member's
    normalized signals relative to group medians/ranges.
    Returns sorted list of `(archetype_key, score, reason_text)`.
    """
    def _rel(key: str, val: float, higher_is_more: bool = True) -> float:
        med = cohort_stats[key]["med"]
        span = max(cohort_stats[key]["span"], 1e-6)
        raw = (val - med) / span
        return raw if higher_is_more else -raw

    scores: List[Tuple[str, float, str]] = []

    night = float(row["night_owl_pct"])
    early = float(row["early_bird_pct"])
    avg_w = float(row["avg_words_per_msg"])
    q_pct = float(row["question_pct"])
    we_pct = float(row["we_pct"])
    i_pct = float(row["lex_liwc_i_pct"])
    you_pct = float(row["you_pct"])
    laugh_emoji = float(row["laugh_emoji_per_100w"])
    burst = float(row["burst_pct"])
    links_pm = float(row["link_count"]) / max(float(row["messages"]), 1.0)

    # Midnight Essayist (late night + longer messages)
    if night >= 20.0 and avg_w >= cohort_stats["avg_words_per_msg"]["med"]:
        scores.append((
            "midnight_essayist",
            1.15 + 0.5 * _rel("night_owl_pct", night) + 0.5 * _rel("avg_words_per_msg", avg_w),
            f"{night:.0f}% late-night msgs & {avg_w:.1f} words/msg",
        ))

    if night >= 22.0:
        scores.append((
            "night_owl",
            0.95 + _rel("night_owl_pct", night),
            f"{night:.0f}% sent between 10 PM–4 AM",
        ))

    if early >= 20.0:
        scores.append((
            "early_bird",
            0.95 + _rel("early_bird_pct", early),
            f"{early:.0f}% sent between 5 AM–10 AM",
        ))

    if q_pct >= 20.0:
        scores.append((
            "question_detective",
            0.90 + _rel("question_pct", q_pct),
            f"{q_pct:.0f}% of messages ask a question",
        ))

    if we_pct >= 2.0:
        scores.append((
            "team_rallyer",
            0.92 + _rel("we_pct", we_pct),
            f"{we_pct:.2f}% collective 'we/us/our' words",
        ))

    if laugh_emoji >= 4.0:
        scores.append((
            "reaction_captain",
            0.90 + _rel("laugh_emoji_per_100w", laugh_emoji),
            f"{laugh_emoji:.1f} laughs & emojis per 100 words",
        ))

    if i_pct >= DREADDIT_STRESS_MEAN:
        scores.append((
            "main_character",
            0.88 + _rel("lex_liwc_i_pct", i_pct),
            f"{i_pct:.2f}% 'I/me/my' share (above 10.84% reference)",
        ))

    if you_pct >= 4.0:
        scores.append((
            "spotlight_giver",
            0.85 + _rel("you_pct", you_pct),
            f"{you_pct:.2f}% 'you/your' focus",
        ))

    if avg_w <= 8.5:
        scores.append((
            "one_word_sprinter",
            0.84 + 0.65 * _rel("avg_words_per_msg", avg_w, higher_is_more=False) + 0.35 * _rel("burst_pct", burst),
            f"Snappy {avg_w:.1f} words/msg ({burst:.0f}% quick bursts)",
        ))

    if avg_w >= 16.0:
        scores.append((
            "storyteller_scroll",
            0.80 + _rel("avg_words_per_msg", avg_w),
            f"Rich {avg_w:.1f} words/msg average",
        ))

    if links_pm >= 0.15 and int(row["link_count"]) >= 1:
        scores.append((
            "link_dropper",
            0.82 + _rel("links_per_msg", links_pm),
            f"{int(row['link_count'])} links shared",
        ))

    # Always keep a grounded fallback
    scores.append((
        "steady_conversationalist",
        0.10,
        "Balanced rhythm, length, and pronoun mix",
    ))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def analyze_chat_behavior(
    df: pd.DataFrame,
    by_sender_liwc: pd.DataFrame,
    sender_meta: Optional[Dict[str, Dict[str, int]]] = None,
) -> Dict[str, Any]:
    """
    Compute full-chat behavioral signals (active hours, weekday x hour heatmap,
    reply latency, burstiness, question ratio, laugh/emoji density, metadata counts)
    and assign playful non-clinical nicknames to every member.
    """
    sender_meta = sender_meta or {}
    empty_heat = np.zeros((7, 24), dtype=int)
    empty_hours = np.zeros(24, dtype=int)

    if df.empty or by_sender_liwc.empty:
        return {
            "overall": {
                "hourly_counts": empty_hours.tolist(),
                "weekday_hour_matrix": empty_heat.tolist(),
                "weekday_labels": WEEKDAY_ORDER,
                "peak_hour": None,
                "peak_hour_label": "N/A",
                "night_owl_pct": 0.0,
                "early_bird_pct": 0.0,
                "question_pct": 0.0,
                "followup_pct": 0.0,
                "reply_share_pct": 0.0,
                "median_reply_min": None,
                "laugh_emoji_per_100w": 0.0,
                "exclaim_per_100w": 0.0,
                "elongation_per_100w": 0.0,
                "day_pct": 0.0,
                "total_links": 0,
                "total_media": 0,
                "total_deleted": 0,
            },
            "roster": pd.DataFrame(),
            "hourly_by_sender": {},
        }

    work = df.sort_values("timestamp").copy()
    work["hour"] = work["timestamp"].dt.hour.astype(int)
    work["weekday"] = work["timestamp"].dt.dayofweek.astype(int)  # 0=Mon..6=Sun
    work["has_question"] = work["text"].astype(str).str.contains("?", regex=False)
    work["laugh_count"] = work["text"].astype(str).map(lambda t: len(_LAUGH_RE.findall(t)))
    work["emoji_count"] = work["text"].astype(str).map(_count_emojis)
    work["exclaim_count"] = work["text"].astype(str).map(_count_exclaim)
    work["elong_count"] = work["text"].astype(str).map(_count_elongations)
    work["link_count"] = work["text"].astype(str).map(lambda t: len(_URL_COUNT_RE.findall(t)))
    work["word_count"] = work["text"].astype(str).map(lambda t: len(tokenize_english_words(t)))

    # Overall rhythm & heatmap
    hourly_counts = np.bincount(work["hour"].to_numpy(), minlength=24)
    heat = np.zeros((7, 24), dtype=int)
    for wd, hr in zip(work["weekday"].to_numpy(), work["hour"].to_numpy()):
        heat[wd, hr] += 1

    peak_hr = int(np.argmax(hourly_counts)) if hourly_counts.sum() > 0 else None
    night_mask = work["hour"].isin(NIGHT_HOURS)
    early_mask = work["hour"].isin([5, 6, 7, 8, 9])
    day_mask = work["hour"].isin(DAYTIME_HOURS)

    total_words_all = max(int(work["word_count"].sum()), 1)
    total_laughs_emojis = int(work["laugh_count"].sum() + work["emoji_count"].sum())
    total_exclaim = int(work["exclaim_count"].sum())
    total_elong = int(work["elong_count"].sum())

    dynamics = _compute_dynamics(work)
    median_replies = dynamics["median_reply_min"]
    burst_ratios = dynamics["burst_pct"]

    # Per-sender behavioral rollups
    hourly_by_sender: Dict[str, List[int]] = {}
    liwc_lookup = by_sender_liwc.set_index("sender").to_dict(orient="index")

    raw_rows: List[Dict[str, Any]] = []
    for sender, grp in work.groupby("sender"):
        if sender not in liwc_lookup:
            continue
        ls = liwc_lookup[sender]
        meta = sender_meta.get(sender, {})
        h_counts = np.bincount(grp["hour"].to_numpy(), minlength=24)
        hourly_by_sender[sender] = h_counts.tolist()
        s_msgs = int(len(grp))
        s_words = max(int(grp["word_count"].sum()), 1)
        s_night = 100.0 * grp["hour"].isin(NIGHT_HOURS).mean()
        s_day = 100.0 * grp["hour"].isin(DAYTIME_HOURS).mean()
        s_early = 100.0 * grp["hour"].isin([5, 6, 7, 8, 9]).mean()
        s_peak = int(np.argmax(h_counts))
        s_q = 100.0 * grp["has_question"].mean()
        s_laughs = int(grp["laugh_count"].sum())
        s_emojis = int(grp["emoji_count"].sum())
        s_exclaim = int(grp["exclaim_count"].sum())
        s_elong = int(grp["elong_count"].sum())
        s_le_100 = 100.0 * (s_laughs + s_emojis) / s_words
        s_links = int(grp["link_count"].sum())
        s_media = int(meta.get("media_count", 0))
        s_deleted = int(meta.get("deleted_count", 0))
        word_counts = grp["word_count"].to_numpy()
        combined_self = ls.get("combined_self_count", ls.get("i_count", 0))
        combined_we = ls.get("combined_we_count", ls.get("we_count", 0))
        combined_you = ls.get("combined_you_count", ls.get("you_count", 0))
        combined_self_pct = ls.get("combined_self_focus_pct", ls.get("lex_liwc_i_pct", 0.0))
        combined_we_pct = ls.get("combined_we_pct", ls.get("we_pct", 0.0))
        combined_you_pct = ls.get("combined_you_pct", ls.get("you_pct", 0.0))

        raw_rows.append({
            "sender": sender,
            "messages": int(ls["messages"]),
            "words": int(ls["words"]),
            "avg_words_per_msg": round(float(ls["avg_words_per_msg"]), 1),
            "i_count": int(ls["i_count"]),
            "lex_liwc_i_pct": round(float(ls["lex_liwc_i_pct"]), 2),
            "we_count": int(ls["we_count"]),
            "we_pct": round(float(ls["we_pct"]), 2),
            "you_count": int(ls["you_count"]),
            "you_pct": round(float(ls["you_pct"]), 2),
            "other_pct": round(float(ls["other_pct"]), 2),
            "band": str(ls["band"]),
            "self_token_count": int(combined_self or 0),
            "we_token_count": int(combined_we or 0),
            "you_token_count": int(combined_you or 0),
            "combined_self_focus_pct": round(float(combined_self_pct or 0.0), 2),
            "combined_we_pct": round(float(combined_we_pct or 0.0), 2),
            "combined_you_pct": round(float(combined_you_pct or 0.0), 2),
            "night_owl_pct": round(float(s_night), 1),
            "day_pct": round(float(s_day), 1),
            "early_bird_pct": round(float(s_early), 1),
            "peak_hour": s_peak,
            "peak_hour_label": _safe_hour_label(s_peak),
            "question_pct": round(float(s_q), 1),
            "followup_pct": dynamics["followup_pct"].get(sender, 0.0),
            "reply_share_pct": dynamics["reply_share_pct"].get(sender, 0.0),
            "laugh_count": s_laughs,
            "emoji_count": s_emojis,
            "laugh_emoji_per_100w": round(float(s_le_100), 1),
            "exclaim_per_100w": round(100.0 * s_exclaim / s_words, 1),
            "elongation_per_100w": round(100.0 * s_elong / s_words, 1),
            "median_words": round(float(np.median(word_counts)), 1) if len(word_counts) else 0.0,
            "max_words": int(np.max(word_counts)) if len(word_counts) else 0,
            "signature_words": _signature_words(grp["text"].astype(str).tolist()),
            "median_reply_min": median_replies.get(sender),
            "burst_pct": burst_ratios.get(sender, 0.0),
            "link_count": s_links,
            "media_count": s_media,
            "deleted_count": s_deleted,
            "links_per_msg": s_links / max(s_msgs, 1),
        })

    # Compute cohort medians & spreads for deterministic relative scoring
    stat_keys = [
        "night_owl_pct", "early_bird_pct", "avg_words_per_msg", "question_pct",
        "we_pct", "lex_liwc_i_pct", "you_pct", "laugh_emoji_per_100w", "burst_pct", "links_per_msg",
    ]
    cohort_stats: Dict[str, Dict[str, float]] = {}
    for k in stat_keys:
        vals = np.asarray([float(r[k]) for r in raw_rows], dtype=float)
        med = float(np.median(vals)) if len(vals) else 0.0
        span = float(np.max(vals) - np.min(vals)) if len(vals) > 1 else 1.0
        cohort_stats[k] = {"med": med, "span": max(span, 1.0)}

    # Greedy unique archetype assignment so group members get distinct fun nicknames
    ranked_choices = [
        (idx, _score_archetypes_for_row(r, cohort_stats))
        for idx, r in enumerate(raw_rows)
    ]
    # Process members with strongest standout top signal first
    ranked_choices.sort(key=lambda pair: pair[1][0][1], reverse=True)

    used_keys = set()
    assigned: Dict[int, Tuple[str, str]] = {}
    for idx, options in ranked_choices:
        chosen_key, chosen_reason = options[-1][0], options[-1][2]
        for key, _score, reason in options:
            if key not in used_keys or key == "steady_conversationalist":
                chosen_key, chosen_reason = key, reason
                if key != "steady_conversationalist":
                    used_keys.add(key)
                break
        assigned[idx] = (chosen_key, chosen_reason)

    for idx, row in enumerate(raw_rows):
        akey, reason = assigned[idx]
        emoji, nickname, tagline = ARCHETYPES[akey]
        row["archetype_key"] = akey
        row["emoji"] = emoji
        row["nickname"] = nickname
        row["tagline"] = tagline
        row["nickname_reason"] = reason
        row.pop("links_per_msg", None)

    roster_df = pd.DataFrame(raw_rows).sort_values(["words", "messages"], ascending=False).reset_index(drop=True)

    overall = {
        "hourly_counts": hourly_counts.tolist(),
        "weekday_hour_matrix": heat.tolist(),
        "weekday_labels": WEEKDAY_ORDER,
        "peak_hour": peak_hr,
        "peak_hour_label": _safe_hour_label(peak_hr),
        "night_owl_pct": round(float(100.0 * night_mask.mean()), 1),
        "early_bird_pct": round(float(100.0 * early_mask.mean()), 1),
        "question_pct": round(float(100.0 * work["has_question"].mean()), 1),
        "followup_pct": dynamics["group_followup_pct"],
        "reply_share_pct": dynamics["group_reply_share_pct"],
        "median_reply_min": dynamics["group_median_reply_min"],
        "laugh_emoji_per_100w": round(float(100.0 * total_laughs_emojis / total_words_all), 1),
        "exclaim_per_100w": round(float(100.0 * total_exclaim / total_words_all), 1),
        "elongation_per_100w": round(float(100.0 * total_elong / total_words_all), 1),
        "day_pct": round(float(100.0 * day_mask.mean()), 1),
        "total_links": int(sum(r["link_count"] for r in raw_rows)),
        "total_media": int(sum(m.get("media_count", 0) for m in sender_meta.values())),
        "total_deleted": int(sum(m.get("deleted_count", 0) for m in sender_meta.values())),
    }

    return {
        "overall": overall,
        "roster": roster_df,
        "hourly_by_sender": hourly_by_sender,
    }


def build_group_export_json(
    summary: Dict[str, Any],
    roster_df: pd.DataFrame,
    overall_behavior: Dict[str, Any],
    date_min: Optional[str],
    date_max: Optional[str],
    platform_detected: str,
) -> str:
    """
    Build a strictly privacy-safe aggregate JSON report (no raw chat text or URLs).
    """
    members = []
    if not roster_df.empty:
        keep_cols = [
            "sender", "emoji", "nickname", "nickname_reason",
            "messages", "words", "avg_words_per_msg",
            "lex_liwc_i_pct", "we_pct", "you_pct", "other_pct", "band",
            "peak_hour_label", "night_owl_pct", "early_bird_pct",
            "question_pct", "laugh_emoji_per_100w", "median_reply_min",
            "burst_pct", "link_count", "media_count", "deleted_count",
        ]
        for _, r in roster_df.iterrows():
            members.append({c: (None if pd.isna(r[c]) else r[c]) for c in keep_cols if c in roster_df.columns})

    payload = {
        "disclaimer": (
            "NON-CLINICAL & PRIVACY-SAFE SUMMARY: No raw messages or URLs are included. "
            "Self-focus bands and playful nicknames are lighthearted linguistic archetypes "
            "anchored loosely to Dreaddit research averages (Control ~7.11%, Stress ~10.84%) — never diagnoses."
        ),
        "chat_window": {
            "date_min": date_min,
            "date_max": date_max,
            "platform_detected": platform_detected,
        },
        "overall_metrics": {
            "total_messages": summary.get("total_messages"),
            "total_words": summary.get("total_words"),
            "lex_liwc_i_pct": summary.get("lex_liwc_i_pct"),
            "combined_self_focus_pct": summary.get("combined_self_focus_pct"),
            "we_pct": summary.get("we_pct"),
            "you_pct": summary.get("you_pct"),
            "band": summary.get("band"),
            "peak_hour_label": overall_behavior.get("peak_hour_label"),
            "night_owl_pct": overall_behavior.get("night_owl_pct"),
            "early_bird_pct": overall_behavior.get("early_bird_pct"),
            "question_pct": overall_behavior.get("question_pct"),
            "laugh_emoji_per_100w": overall_behavior.get("laugh_emoji_per_100w"),
            "total_links": overall_behavior.get("total_links"),
            "total_media": overall_behavior.get("total_media"),
            "total_deleted": overall_behavior.get("total_deleted"),
        },
        "dreaddit_reference_context": {
            "control_mean_pct": DREADDIT_CONTROL_MEAN,
            "stress_mean_pct": DREADDIT_STRESS_MEAN,
            "note": "Reddit research reference means only; non-diagnostic.",
        },
        "member_roster": members,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_group_export_markdown(
    summary: Dict[str, Any],
    roster_df: pd.DataFrame,
    overall_behavior: Dict[str, Any],
    date_min: Optional[str],
    date_max: Optional[str],
) -> str:
    """Build a shareable, privacy-safe Markdown Group Pulse Report."""
    lines = [
        "# 💬 WhatsApp Self-Focus Pulse — Group Report",
        "",
        "> **Privacy & Non-Clinical Note:** Generated purely from aggregate statistics — **zero raw messages or URLs**. "
        "Nicknames and Self-Focus bands are playful linguistic archetypes, **not** clinical scores or diagnoses.",
        "",
        f"- **Date window:** `{date_min or 'N/A'}` → `{date_max or 'N/A'}`",
        f"- **Total messages:** {summary.get('total_messages', 0):,} · **English words:** {summary.get('total_words', 0):,}",
        f"- **Pronoun mix:** I `{summary.get('lex_liwc_i_pct', 0):.2f}%` · We `{summary.get('we_pct', 0):.2f}%` · You `{summary.get('you_pct', 0):.2f}%`",
        f"- **Overall band:** **{summary.get('band', 'N/A')}** *(Dreaddit research context: Control ≈ 7.11%, Stress ≈ 10.84%)*",
        f"- **Peak hour:** {overall_behavior.get('peak_hour_label', 'N/A')} · Night-owl `{overall_behavior.get('night_owl_pct', 0):.1f}%` · Questions `{overall_behavior.get('question_pct', 0):.1f}%`",
        f"- **Metadata counts:** Links `{overall_behavior.get('total_links', 0)}` · Media `{overall_behavior.get('total_media', 0)}` · Deleted `{overall_behavior.get('total_deleted', 0)}`",
        "",
        "## 🏆 Member Archetype Leaderboard",
        "",
        "| Member | Archetype | Msgs | Avg Words | I % | We % | You % | Peak Hour | Why |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in roster_df.iterrows():
        lines.append(
            f"| {r['sender']} | {r['emoji']} **{r['nickname']}** | {int(r['messages'])} | "
            f"{r['avg_words_per_msg']:.1f} | {r['lex_liwc_i_pct']:.2f}% | {r['we_pct']:.2f}% | "
            f"{r['you_pct']:.2f}% | {r['peak_hour_label']} | {r['nickname_reason']} |"
        )
    lines.extend([
        "",
        "---",
        "*Hinglish / code-switched pronouns (e.g., main, mujhe, mera, hum, tum) are not counted in the English lexicon.*",
    ])
    return "\n".join(lines)

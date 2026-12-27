"""
Deterministic 0–10 plain-language scores and member cards.

Privacy:
- Cards quote no raw messages and no URLs.
- Signature words are repeated tokens only (a word must show up at least twice).
- Nothing here is a clinical score.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

SCORE_ORDER = (
    "self_focus",
    "group_glue",
    "curiosity",
    "hype_laughs",
    "night_owl",
    "chat_footprint",
)

SCORE_TITLES = {
    "self_focus": "Self-Focus Score",
    "group_glue": "Group Glue Score",
    "curiosity": "Curiosity Score",
    "hype_laughs": "Hype & Laughs",
    "night_owl": "Night-Owl Index",
    "chat_footprint": "Chat Footprint",
}

FUN_LABEL = "Just for fun, not a diagnosis."

CARD_COLORS = (
    "#FFF1E6",
    "#E7F6F2",
    "#EEF2FF",
    "#FEF3C7",
    "#FCE7F3",
    "#ECFDF5",
)
CARD_ACCENTS = (
    "#C2410C",
    "#0F766E",
    "#3730A3",
    "#B45309",
    "#9D174D",
    "#047857",
)


def clamp_score(value: Any) -> float:
    """Clip to 0–10 and round to one decimal. Non-numeric or NaN becomes 0.0."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    if number < 0.0:
        number = 0.0
    elif number > 10.0:
        number = 10.0
    return float(f"{number:.1f}")


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _level(score: float) -> str:
    if score >= 7.5:
        return "High"
    if score >= 4.0:
        return "In the middle"
    return "Low"


def rate_plain_scores(metrics: Mapping[str, Any]) -> Dict[str, float]:
    """
    Map aggregate signals onto six 0–10 scores.

    Expected inputs (all optional; missing values behave as zero):
    - combined_self_pct, self_count, we_count, you_count
    - we_pct (collective pronouns, English + Hinglish)
    - reply_share_pct, median_reply_min
    - question_pct, followup_pct
    - laugh_emoji_per_100w, exclaim_per_100w, elongation_per_100w
    - night_pct, day_pct
    - msg_share, word_share (0–1) OR footprint_blend (0–1, already averaged)
    """
    self_count = _opt_float(metrics.get("self_count")) or 0.0
    we_count = _opt_float(metrics.get("we_count")) or 0.0
    you_count = _opt_float(metrics.get("you_count")) or 0.0
    combined_self_pct = _opt_float(metrics.get("combined_self_pct")) or 0.0
    density = min(max(combined_self_pct, 0.0) / 20.0, 1.0)
    pronoun_total = self_count + we_count + you_count
    if pronoun_total <= 0.0:
        mix = 0.0
    else:
        mix = self_count / pronoun_total
    self_focus = clamp_score(10.0 * (0.7 * density + 0.3 * mix))

    we_pct = _opt_float(metrics.get("we_pct")) or 0.0
    reply_share = _opt_float(metrics.get("reply_share_pct")) or 0.0
    median_reply = _opt_float(metrics.get("median_reply_min"))
    we_c = min(max(we_pct, 0.0) / 5.0, 1.0)
    reply_c = min(max(reply_share, 0.0) / 60.0, 1.0)
    if median_reply is None:
        speed_c = 0.0
    else:
        speed_c = min(max(1.0 - (median_reply / 180.0), 0.0), 1.0)
    group_glue = clamp_score(10.0 * (0.45 * we_c + 0.30 * reply_c + 0.25 * speed_c))

    question_pct = _opt_float(metrics.get("question_pct")) or 0.0
    followup_pct = _opt_float(metrics.get("followup_pct")) or 0.0
    curiosity = clamp_score(
        10.0 * (0.65 * min(max(question_pct, 0.0) / 35.0, 1.0) + 0.35 * min(max(followup_pct, 0.0) / 25.0, 1.0))
    )

    laugh = _opt_float(metrics.get("laugh_emoji_per_100w")) or 0.0
    exclaim = _opt_float(metrics.get("exclaim_per_100w")) or 0.0
    elong = _opt_float(metrics.get("elongation_per_100w")) or 0.0
    hype = clamp_score(
        10.0
        * (
            0.50 * min(max(laugh, 0.0) / 8.0, 1.0)
            + 0.30 * min(max(exclaim, 0.0) / 6.0, 1.0)
            + 0.20 * min(max(elong, 0.0) / 3.0, 1.0)
        )
    )

    night_pct = _opt_float(metrics.get("night_pct")) or 0.0
    day_pct = _opt_float(metrics.get("day_pct")) or 0.0
    night_pct = max(night_pct, 0.0)
    day_pct = max(day_pct, 0.0)
    window = night_pct + day_pct
    night_share = (night_pct / window) if window > 0 else 0.0
    night_volume = min(night_pct / 40.0, 1.0)
    night_owl = clamp_score(10.0 * (0.65 * night_share + 0.35 * night_volume))

    if "footprint_blend" in metrics and metrics.get("footprint_blend") is not None:
        blend = _opt_float(metrics.get("footprint_blend")) or 0.0
    else:
        msg_share = _opt_float(metrics.get("msg_share")) or 0.0
        word_share = _opt_float(metrics.get("word_share")) or 0.0
        blend = 0.5 * max(msg_share, 0.0) + 0.5 * max(word_share, 0.0)
    footprint = clamp_score(10.0 * blend)

    return {
        "self_focus": self_focus,
        "group_glue": group_glue,
        "curiosity": curiosity,
        "hype_laughs": hype,
        "night_owl": night_owl,
        "chat_footprint": footprint,
    }


def explain_score(key: str, score: float, scope: str = "member") -> str:
    """One deterministic plain-English line for a score card."""
    level = _level(score)
    shown = f"{score:.1f}"
    if key == "self_focus":
        return (
            f"{level} ({shown}/10): how I/me/mera-heavy this is versus we/you talk — "
            "a 10 is not bad, just high personal framing."
        )
    if key == "group_glue":
        return (
            f"{level} ({shown}/10): collective we/us/hum/hamara language, replies, and keeping threads moving."
        )
    if key == "curiosity":
        return f"{level} ({shown}/10): question marks and follow-ups on what someone else just said."
    if key == "hype_laughs":
        return f"{level} ({shown}/10): emojis, haha/lol, exclamation marks, and stretched words like sooo."
    if key == "night_owl":
        return (
            f"{level} ({shown}/10): share of messages late at night (10 PM–4 AM) versus daytime (8 AM–6 PM)."
        )
    if key == "chat_footprint" and scope == "group":
        return (
            f"{level} ({shown}/10): how much of the chat the busiest voice writes, mixing messages and words."
        )
    if key == "chat_footprint":
        return f"{level} ({shown}/10): their share of the group's messages and words."
    return f"{level} ({shown}/10)."


def _style_phrase(median_words: float) -> str:
    if median_words <= 5:
        return "mostly quick pings"
    if median_words <= 14:
        return "everyday short texts"
    return "longer, story-style messages"


def _num(row: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    value = _opt_float(row.get(key))
    return default if value is None else value


def member_metrics(row: Mapping[str, Any], total_messages: int, total_words: int) -> Dict[str, Any]:
    """Build the scorer input for one member from roster aggregates."""
    messages = _num(row, "messages")
    words = _num(row, "words")
    tm = max(int(total_messages), 1)
    tw = max(int(total_words), 1)
    self_count = row.get("self_token_count", row.get("combined_self_count", row.get("i_count", 0)))
    we_count = row.get("we_token_count", row.get("combined_we_count", row.get("we_count", 0)))
    you_count = row.get("you_token_count", row.get("combined_you_count", row.get("you_count", 0)))
    return {
        "combined_self_pct": row.get("combined_self_focus_pct", row.get("lex_liwc_i_pct", 0.0)),
        "self_count": self_count,
        "we_count": we_count,
        "you_count": you_count,
        "we_pct": row.get("combined_we_pct", row.get("we_pct", 0.0)),
        "reply_share_pct": row.get("reply_share_pct", 0.0),
        "median_reply_min": row.get("median_reply_min"),
        "question_pct": row.get("question_pct", 0.0),
        "followup_pct": row.get("followup_pct", 0.0),
        "laugh_emoji_per_100w": row.get("laugh_emoji_per_100w", 0.0),
        "exclaim_per_100w": row.get("exclaim_per_100w", 0.0),
        "elongation_per_100w": row.get("elongation_per_100w", 0.0),
        "night_pct": row.get("night_owl_pct", 0.0),
        "day_pct": row.get("day_pct", 0.0),
        "msg_share": messages / tm,
        "word_share": words / tw,
    }


def build_rule_summary(row: Mapping[str, Any], scores: Mapping[str, float]) -> str:
    """Two or three plain sentences about how this member shows up. No quotations."""
    sender = str(row.get("sender") or "This member")
    nickname = str(row.get("nickname") or "Steady Voice")
    tagline = str(row.get("tagline") or "Easygoing balance across rhythm and style.").rstrip(".")
    peak = str(row.get("peak_hour_label") or "no clear hour")
    style = _style_phrase(_num(row, "median_words", _num(row, "avg_words_per_msg")))
    first = f"{sender} shows up in this group as the {nickname} — {tagline}."
    second = (
        f"Personal framing is {scores['self_focus']:.1f}/10 and group glue is {scores['group_glue']:.1f}/10, "
        f"with curiosity at {scores['curiosity']:.1f}/10 and hype and laughs at {scores['hype_laughs']:.1f}/10."
    )
    third = (
        f"They are busiest around {peak}, the night-owl index is {scores['night_owl']:.1f}/10, "
        f"and the chat footprint is {scores['chat_footprint']:.1f}/10 with {style}."
    )
    return " ".join((first, second, third))


def _signature_list(row: Mapping[str, Any]) -> List[str]:
    raw = row.get("signature_words") or []
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        parts = [str(part).strip() for part in raw if str(part).strip()]
    return parts[:3]


def build_receipts(row: Mapping[str, Any], forward_stats: Optional[Mapping[str, int]] = None) -> List[str]:
    """Exactly three aggregate receipts. Never includes a raw message or URL."""
    peak = str(row.get("peak_hour_label") or "N/A")
    night = _num(row, "night_owl_pct")
    receipt_time = f"Most active around {peak} ({night:.0f}% of their messages are late at night)."

    words = _signature_list(row)
    if words:
        receipt_words = "Words they come back to: " + ", ".join(words) + "."
    else:
        receipt_words = "No repeated favorite words stood out yet."

    median_words = _num(row, "median_words", _num(row, "avg_words_per_msg"))
    max_words = int(_num(row, "max_words"))
    links = int(_num(row, "link_count"))
    flagged = 0
    scanned = int(_num(row, "messages"))
    if forward_stats:
        flagged = int(forward_stats.get("flagged") or 0)
        scanned = int(forward_stats.get("scanned") or scanned)
    style = _style_phrase(median_words)
    receipt_style = (
        f"Most messages are {style} (about {median_words:.0f} words; the longest is {max_words} words). "
        f"Links shared: {links}. Likely forwards or repeats: {flagged} of {scanned} (estimate)."
    )
    return [receipt_time, receipt_words, receipt_style]


def build_member_card(
    row: Mapping[str, Any],
    total_messages: int,
    total_words: int,
    forward_stats: Optional[Mapping[str, int]] = None,
    color_index: int = 0,
) -> Dict[str, Any]:
    """One colorful member card: nickname, six scores, three receipts, a short summary."""
    scores = rate_plain_scores(member_metrics(row, total_messages, total_words))
    explanations = {key: explain_score(key, scores[key], scope="member") for key in SCORE_ORDER}
    palette = CARD_COLORS[color_index % len(CARD_COLORS)]
    accent = CARD_ACCENTS[color_index % len(CARD_ACCENTS)]
    return {
        "sender": str(row.get("sender") or "Member"),
        "emoji": str(row.get("emoji") or "💬"),
        "nickname": str(row.get("nickname") or "Steady Voice"),
        "tagline": str(row.get("tagline") or ""),
        "fun_label": FUN_LABEL,
        "scores": scores,
        "explanations": explanations,
        "receipts": build_receipts(row, forward_stats),
        "summary": build_rule_summary(row, scores),
        "peak_hour_label": str(row.get("peak_hour_label") or "N/A"),
        "avg_words_per_msg": _num(row, "avg_words_per_msg"),
        "color": palette,
        "accent": accent,
    }


def build_member_cards(
    roster_rows: Sequence[Mapping[str, Any]],
    total_messages: int,
    total_words: int,
    forward_by_sender: Optional[Mapping[str, Mapping[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """Build one card per roster row, in the given order."""
    forward_by_sender = forward_by_sender or {}
    cards: List[Dict[str, Any]] = []
    for index, row in enumerate(roster_rows):
        sender = str(row.get("sender") or "")
        cards.append(
            build_member_card(
                row,
                total_messages=total_messages,
                total_words=total_words,
                forward_stats=forward_by_sender.get(sender),
                color_index=index,
            )
        )
    return cards


def build_group_plain_scores(
    summary: Mapping[str, Any],
    overall: Mapping[str, Any],
    roster_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    """Group-level 0–10 scores. Chat Footprint is the busiest member's share."""
    total_messages = int(summary.get("total_messages") or 0)
    total_words = int(summary.get("total_words") or 0)
    tm = max(total_messages, 1)
    tw = max(total_words, 1)
    blend = 0.0
    for row in roster_rows:
        msg_share = _num(row, "messages") / tm
        word_share = _num(row, "words") / tw
        blend = max(blend, 0.5 * msg_share + 0.5 * word_share)
    if not roster_rows:
        blend = 0.0
    metrics = {
        "combined_self_pct": summary.get("combined_self_focus_pct", summary.get("lex_liwc_i_pct", 0.0)),
        "self_count": summary.get("combined_self_count", summary.get("i_pronoun_count", 0)),
        "we_count": summary.get("combined_we_count", summary.get("we_count", 0)),
        "you_count": summary.get("combined_you_count", summary.get("you_count", 0)),
        "we_pct": summary.get("combined_we_pct", summary.get("we_pct", 0.0)),
        "reply_share_pct": overall.get("reply_share_pct", 0.0),
        "median_reply_min": overall.get("median_reply_min"),
        "question_pct": overall.get("question_pct", 0.0),
        "followup_pct": overall.get("followup_pct", 0.0),
        "laugh_emoji_per_100w": overall.get("laugh_emoji_per_100w", 0.0),
        "exclaim_per_100w": overall.get("exclaim_per_100w", 0.0),
        "elongation_per_100w": overall.get("elongation_per_100w", 0.0),
        "night_pct": overall.get("night_owl_pct", 0.0),
        "day_pct": overall.get("day_pct", 0.0),
        "footprint_blend": blend,
    }
    return rate_plain_scores(metrics)


def render_plain_report_markdown(
    group_scores: Mapping[str, float],
    cards: Sequence[Mapping[str, Any]],
) -> str:
    """Shareable aggregate report. Contains scores and nicknames, never message text."""
    lines = [
        "# Group chat, in plain English",
        "",
        "> Just for fun, not a diagnosis. Scores are 0–10 style snapshots. "
        "No raw messages are included. A self-focus of 10 only means very personal framing.",
        "",
        "## Group scores",
        "",
    ]
    for key in SCORE_ORDER:
        score = float(group_scores.get(key, 0.0))
        lines.append(f"- **{SCORE_TITLES[key]}:** {score:.1f}/10. {explain_score(key, score, scope='group')}")
    lines.extend(["", "## Members", ""])
    for card in cards:
        lines.append(f"### {card.get('emoji', '')} {card.get('sender', 'Member')} — {card.get('nickname', '')}")
        lines.append("")
        lines.append(f"_{card.get('fun_label', FUN_LABEL)}_")
        lines.append("")
        lines.append(str(card.get("summary") or ""))
        lines.append("")
        scores = card.get("scores") or {}
        for key in SCORE_ORDER:
            lines.append(f"- {SCORE_TITLES[key]}: {float(scores.get(key, 0.0)):.1f}/10")
        lines.append("")
        lines.append("Receipts from the chat:")
        for receipt in card.get("receipts") or []:
            lines.append(f"- {receipt}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"

"""
Privacy-preserving local-first AI reflection coach (Ollama + offline fallback).

Strict privacy contract:
- ONLY aggregate numeric metrics enter the prompt payload.
- Raw chat messages, timestamps, and participant names are NEVER sent.
- Default endpoint is strictly local (`http://localhost:11434/api/generate`).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import requests

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODELS = ("llama3.2", "phi3")

# Strictly whitelisted aggregate keys allowed to leave the scoring step
_ALLOWED_AGGREGATE_KEYS = (
    "lex_liwc_i_pct",
    "band",
    "total_messages",
    "total_words",
    "i_pronoun_count",
    "unique_active_days",
    "rolling_7d_latest",
    "rolling_30d_latest",
    "delta_7d_vs_30d",
    "dreaddit_control_mean",
    "dreaddit_stress_mean",
)

HELPLINE_RESOURCES = [
    {"region": "India", "name": "Tele-MANAS (24/7)", "contact": "14416 or 1-800-891-4416"},
    {"region": "India", "name": "iCall (TISS)", "contact": "9152987821"},
    {"region": "US & Canada", "name": "Suicide & Crisis Lifeline", "contact": "Call or text 988"},
    {"region": "UK", "name": "Samaritans", "contact": "116 123"},
    {"region": "Global", "name": "Find A Helpline", "contact": "https://findahelpline.com/"},
]


def build_aggregate_payload(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build a strictly sanitized aggregate-only metrics dictionary.
    Guarantees no raw text, filenames, or participant names are ever included.
    """
    return {k: summary.get(k) for k in _ALLOWED_AGGREGATE_KEYS if k in summary}


def build_prompt(aggregate_metrics: Dict[str, Any]) -> str:
    """Create a warm, lighthearted, strictly non-clinical reflection prompt."""
    return (
        "You are a friendly, witty, non-clinical language curiosity buddy.\n"
        "The user scanned a WhatsApp chat export locally and got ONLY these aggregate "
        "English first-person singular pronoun ('I/me/my') metrics:\n"
        f"- Overall 'I'-pronoun rate: {aggregate_metrics.get('lex_liwc_i_pct')}%\n"
        f"- Playful Self-Focus Band: {aggregate_metrics.get('band')}\n"
        f"- Messages analyzed: {aggregate_metrics.get('total_messages')} "
        f"({aggregate_metrics.get('total_words')} words over {aggregate_metrics.get('unique_active_days')} active days)\n"
        f"- 7-day rolling rate: {aggregate_metrics.get('rolling_7d_latest')}%\n"
        f"- 30-day rolling rate: {aggregate_metrics.get('rolling_30d_latest')}%\n"
        f"- Shift (7d - 30d): {aggregate_metrics.get('delta_7d_vs_30d')} percentage points\n"
        f"- Research reference ONLY (Dreaddit Reddit dataset, non-diagnostic): "
        f"Control mean ≈ {aggregate_metrics.get('dreaddit_control_mean')}%, "
        f"Stress mean ≈ {aggregate_metrics.get('dreaddit_stress_mean')}%\n\n"
        "Write a brief, warm, lighthearted reflection (3–4 sentences max) plus 1 gentle everyday curiosity prompt.\n"
        "Rules:\n"
        "1. NEVER diagnose, mention depression/anxiety rates, or give medical advice.\n"
        "2. Remind gently that 'I'-talk shifts naturally with storytelling, planning, journaling, or busy weeks.\n"
        "3. Keep tone friendly, grounded, and encouraging — never alarmist."
    )


def rule_based_fallback(aggregate_metrics: Dict[str, Any]) -> str:
    """Friendly offline fallback nudge when local Ollama is unavailable."""
    band = aggregate_metrics.get("band", "Balanced")
    pct = aggregate_metrics.get("lex_liwc_i_pct")
    delta = aggregate_metrics.get("delta_7d_vs_30d")

    if band == "Low / Chatty":
        opener = (
            f"Your 'I'-pronoun index sits at {pct}% (**Low / Chatty**) — "
            "you've been keeping the spotlight on plans, memes, logistics, or other people!"
        )
        prompt = "Curiosity nudge: check in on one small thing *you* enjoyed today and share it with a friend."
    elif band == "Elevated Self-Focus":
        opener = (
            f"Your 'I'-pronoun index sits at {pct}% (**Elevated Self-Focus**) — "
            "totally common during big life updates, storytelling, venting, or busy decision-heavy weeks."
        )
        prompt = (
            "Curiosity nudge: high 'I'-talk isn't a diagnosis! If your week feels packed, "
            "take a 2-minute breather and ask a friend how their week is going."
        )
    else:
        opener = (
            f"Your 'I'-pronoun index sits at {pct}% (**Balanced**) — "
            "a breezy middle ground right between the Dreaddit everyday-control (~7.11%) and stress (~10.84%) averages."
        )
        prompt = "Curiosity nudge: notice what kinds of days make you naturally share more 'I' updates versus quick reactions."

    if isinstance(delta, (int, float)):
        if delta >= 1.0:
            trend_note = f" Over the last 7 days, your rate nudged up by **+{delta:.2f} pp** vs. your 30-day average — maybe you've been narrating a busy stretch."
        elif delta <= -1.0:
            trend_note = f" Over the last 7 days, your rate eased down by **{delta:.2f} pp** vs. your 30-day average — shifting a bit more outward."
        else:
            trend_note = f" Your 7-day vs. 30-day trend is steady (**{delta:+.2f} pp**)."
    else:
        trend_note = ""

    return f"{opener}{trend_note}\n\n{prompt}\n\n*Note: Generated by the offline rule-based helper (non-clinical reflection only).*"


def generate_nudge(
    summary: Dict[str, Any],
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = "llama3.2",
    timeout_s: int = 12,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Attempt to generate a reflection nudge via local Ollama using ONLY aggregate
    metrics. Falls back cleanly to a rule-based nudge if Ollama is offline.

    Returns: (message_text, source_label, sanitized_payload)
    """
    payload_metrics = build_aggregate_payload(summary)
    prompt = build_prompt(payload_metrics)

    try:
        resp = requests.post(
            ollama_url,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.6, "num_predict": 220},
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text = str(data.get("response", "")).strip()
        if text:
            return text, f"local-ollama:{model}", payload_metrics
    except (requests.RequestException, ValueError, KeyError):
        pass

    return rule_based_fallback(payload_metrics), "offline-rule-based-fallback", payload_metrics


def build_narrator_payload(members: list, group_scores: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aggregate-only payload for the optional plain-English narrator.

    Keeps nicknames and 0–10 scores. Drops sender names, message text, signature
    words, and any other extra fields a caller might have attached.
    """
    safe_members = []
    for index, member in enumerate(members):
        scores = member.get("scores") if isinstance(member, dict) else None
        safe_scores = {}
        if isinstance(scores, dict):
            for key in (
                "self_focus",
                "group_glue",
                "curiosity",
                "hype_laughs",
                "night_owl",
                "chat_footprint",
            ):
                safe_scores[key] = scores.get(key)
        safe_members.append({
            "id": index,
            "nickname": str(member.get("nickname") or "Member") if isinstance(member, dict) else "Member",
            "scores": safe_scores,
            "peak_hour_label": member.get("peak_hour_label") if isinstance(member, dict) else None,
            "avg_words_per_msg": member.get("avg_words_per_msg") if isinstance(member, dict) else None,
        })
    safe_group = {}
    for key in ("self_focus", "group_glue", "curiosity", "hype_laughs", "night_owl", "chat_footprint"):
        if isinstance(group_scores, dict):
            safe_group[key] = group_scores.get(key)
    return {
        "disclaimer": "Aggregate scores only. No chat text, names, or links.",
        "group_scores": safe_group,
        "members": safe_members,
    }


def _extract_narrator_summaries(text: str, expected: int) -> list:
    """Pull `{id, summary}` objects out of a model response. Empty if unusable."""
    if not text or expected <= 0:
        return []
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    by_id = {}
    for item in parsed:
        if not isinstance(item, dict):
            continue
        summary = str(item.get("summary") or "").strip()
        if not summary:
            continue
        try:
            idx = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < expected:
            by_id[idx] = summary
    if len(by_id) != expected:
        return []
    return [by_id[i] for i in range(expected)]


def generate_plain_summaries(
    members: list,
    group_scores: Dict[str, Any],
    rule_summaries: list,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = "llama3.2",
    timeout_s: int = 20,
) -> Tuple[list, str, Dict[str, Any]]:
    """
    Ask local Ollama for 2-sentence card summaries using scores only.

    Falls back to the provided rule-based sentences when Ollama is offline or
    the reply cannot be parsed. Raw chat text is never sent.
    """
    payload = build_narrator_payload(members, group_scores)
    prompt = (
        "You write short, warm, plain-English descriptions of group-chat style.\n"
        "Use ONLY the JSON scores below. Do not invent quotes, names, or events.\n"
        "Never diagnose anyone or mention depression, anxiety, or medicine.\n"
        "A self-focus score of 10 only means personal framing, not a problem.\n"
        "Return a JSON array only, one object per member: "
        '{"id": number, "summary": "exactly two sentences"}.\n\n'
        f"{json.dumps(payload)}"
    )
    try:
        resp = requests.post(
            ollama_url,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.4, "num_predict": 700},
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        parsed = _extract_narrator_summaries(str(data.get("response", "")), len(rule_summaries))
        if parsed:
            return parsed, f"local-ollama:{model}", payload
    except (requests.RequestException, ValueError, KeyError):
        pass
    return list(rule_summaries), "offline-rule-based-fallback", payload

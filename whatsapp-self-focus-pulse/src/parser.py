"""
In-memory WhatsApp .txt chat export parser (Android & iOS).

Privacy guarantee:
- Operates strictly on in-memory bytes/strings.
- Never writes uploaded chat text to disk.
- Never logs raw message text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

# Invisible formatting / directional characters commonly emitted by WhatsApp
_INVISIBLE_CHARS_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\ufeff]")
_NARROW_SPACES_RE = re.compile(r"[\u202f\u00a0]")

# Android export: "12/05/2026, 9:41 pm - Sender: Message" (or 24h, or YYYY-MM-DD)
_ANDROID_RE = re.compile(
    r"^(?P<date>\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}),?\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?)\s*[-–]\s*"
    r"(?P<body>.*)$"
)

# iOS export: "[12/05/26, 9:41:12 PM] Sender: Message" (or 24h, or YYYY-MM-DD)
_IOS_RE = re.compile(
    r"^\[(?P<date>\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}),?\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?)\]\s*"
    r"(?P<body>.*)$"
)

# Split "Sender: Message" (DOTALL so multi-line continuations are preserved!)
_SENDER_BODY_RE = re.compile(r"^(?P<sender>[^:\n]+?):\s?(?P<text>.*)$", re.DOTALL)

# Suffix appended by WhatsApp to edited messages
_EDITED_SUFFIX_RE = re.compile(r"\s*<This message was edited>\s*$", re.IGNORECASE)

# Placeholders / deleted / media-only lines to skip from linguistic scoring
_SKIP_EXACT_OR_SUBSTR = (
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "gif omitted",
    "document omitted",
    "contact card omitted",
    "voice call",
    "video call",
    "this message was deleted",
    "you deleted this message",
    "waiting for this message",
    "missed voice call",
    "missed video call",
    "messages and calls are end-to-end encrypted",
    "location: https://maps.google.com",
    "live location shared",
    "poll:",
)

_SYSTEM_PATTERNS = (
    re.compile(r"end-to-end encrypted", re.IGNORECASE),
    re.compile(r"\b(?:created group|added|removed|left|joined using)\b", re.IGNORECASE),
    re.compile(r"\bchanged (?:the subject|this group's icon|the group description|their phone number)\b", re.IGNORECASE),
    re.compile(r"\bsecurity code changed\b", re.IGNORECASE),
    re.compile(r"\bturned (?:on|off) disappearing messages\b", re.IGNORECASE),
    re.compile(r"^null$", re.IGNORECASE),
)


@dataclass
class ParseResult:
    """Structured result containing parsed messages and aggregate-only stats."""

    df: pd.DataFrame
    stats: Dict[str, Any] = field(default_factory=dict)


def _clean_line(line: str) -> str:
    """Remove WhatsApp directional marks and normalize narrow spaces."""
    line = _INVISIBLE_CHARS_RE.sub("", line)
    line = _NARROW_SPACES_RE.sub(" ", line)
    return line.rstrip("\r\n")


def _infer_date_order(date_strings: List[str]) -> Tuple[bool, bool]:
    """
    Infer whether dates are ISO (YYYY-MM-DD) or day-first vs. month-first.
    Returns (is_iso, dayfirst).
    """
    if not date_strings:
        return False, True

    iso_hits = sum(1 for d in date_strings[:200] if re.match(r"^\d{4}[/.\-]", d))
    if iso_hits > len(date_strings[:200]) * 0.5:
        return True, False

    first_gt_12 = False
    second_gt_12 = False
    for d in date_strings[:500]:
        parts = re.split(r"[/.\-]", d)
        if len(parts) != 3:
            continue
        try:
            a, b = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if a > 12:
            first_gt_12 = True
        if b > 12:
            second_gt_12 = True

    if first_gt_12 and not second_gt_12:
        return False, True
    if second_gt_12 and not first_gt_12:
        return False, False
    # Default to day-first (common across India, UK, EU, APAC exports)
    return False, True


def _parse_timestamp(date_str: str, time_str: str, is_iso: bool, dayfirst: bool) -> Optional[pd.Timestamp]:
    """Parse date + time string safely across common WhatsApp locale formats."""
    combined = f"{date_str.strip()} {time_str.strip()}"
    normalized_time = re.sub(r"\s+", " ", combined).replace(".", "/") if not is_iso else combined
    if is_iso:
        ts = pd.to_datetime(combined, errors="coerce")
    else:
        ts = pd.to_datetime(normalized_time, dayfirst=dayfirst, errors="coerce")
    if pd.isna(ts):
        # Fallback without slash normalization (e.g., German dot formats)
        ts = pd.to_datetime(combined, dayfirst=dayfirst, errors="coerce")
    return None if pd.isna(ts) else ts


def _is_skippable_message(text: str) -> bool:
    """Return True if a message body is purely media, deleted, or system noise."""
    stripped = text.strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    if lowered in {"null", "omitted"}:
        return True
    if any(token == lowered or (token in lowered and len(lowered) <= len(token) + 28) for token in _SKIP_EXACT_OR_SUBSTR):
        return True
    if any(pat.search(stripped) for pat in _SYSTEM_PATTERNS) and len(stripped) < 140:
        return True
    return False


def parse_whatsapp_chat(raw_input: Union[str, bytes]) -> ParseResult:
    """
    Parse a WhatsApp `.txt` export completely in memory.

    Supports both Android (`DD/MM/YYYY, HH:MM am/pm - Name: msg`) and iOS
    (`[DD/MM/YY, HH:MM:SS AM] Name: msg`) exports, handles multi-line messages,
    and excludes system notices, media placeholders, and deleted lines.
    """
    if isinstance(raw_input, bytes):
        text = raw_input.decode("utf-8", errors="replace")
    else:
        text = str(raw_input)

    lines = [_clean_line(ln) for ln in text.splitlines()]
    raw_entries: List[Tuple[str, str, str, str]] = []  # (date_s, time_s, body, platform)
    skipped_system = 0
    platform_counts = {"android": 0, "ios": 0}

    for line in lines:
        if not line.strip():
            # Preserve paragraph breaks inside multi-line messages when active
            if raw_entries:
                d_s, t_s, prev_body, plat = raw_entries[-1]
                raw_entries[-1] = (d_s, t_s, prev_body + "\n", plat)
            continue

        m_ios = _IOS_RE.match(line)
        m_and = None if m_ios else _ANDROID_RE.match(line)

        if m_ios:
            platform_counts["ios"] += 1
            raw_entries.append((m_ios.group("date"), m_ios.group("time"), m_ios.group("body"), "ios"))
        elif m_and:
            platform_counts["android"] += 1
            raw_entries.append((m_and.group("date"), m_and.group("time"), m_and.group("body"), "android"))
        elif raw_entries:
            # Multi-line continuation of previous message
            d_s, t_s, prev_body, plat = raw_entries[-1]
            raw_entries[-1] = (d_s, t_s, prev_body + "\n" + line, plat)
        else:
            skipped_system += 1

    is_iso, dayfirst = _infer_date_order([e[0] for e in raw_entries])

    records: List[Dict[str, Any]] = []
    skipped_media_or_deleted = 0
    skipped_invalid_ts = 0

    for date_s, time_s, body, plat in raw_entries:
        m_sb = _SENDER_BODY_RE.match(body)
        if not m_sb:
            # System message without "Sender: " prefix
            skipped_system += 1
            continue

        sender = m_sb.group("sender").strip()
        msg_text = _EDITED_SUFFIX_RE.sub("", m_sb.group("text")).strip()

        if _is_skippable_message(msg_text):
            skipped_media_or_deleted += 1
            continue

        ts = _parse_timestamp(date_s, time_s, is_iso=is_iso, dayfirst=dayfirst)
        if ts is None:
            skipped_invalid_ts += 1
            continue

        records.append({
            "timestamp": ts,
            "date": ts.normalize(),
            "sender": sender,
            "text": msg_text,
            "platform_format": plat,
        })

    if records:
        df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=["timestamp", "date", "sender", "text", "platform_format"])

    if platform_counts["ios"] > platform_counts["android"]:
        detected = "ios"
    elif platform_counts["android"] > 0:
        detected = "android"
    else:
        detected = "unknown"

    stats = {
        "total_lines": int(len(lines)),
        "parsed_messages": int(len(df)),
        "skipped_system_lines": int(skipped_system),
        "skipped_media_or_deleted": int(skipped_media_or_deleted),
        "skipped_invalid_timestamps": int(skipped_invalid_ts),
        "unique_senders": int(df["sender"].nunique()) if not df.empty else 0,
        "senders": sorted(df["sender"].unique().tolist()) if not df.empty else [],
        "date_min": df["date"].min().strftime("%Y-%m-%d") if not df.empty else None,
        "date_max": df["date"].max().strftime("%Y-%m-%d") if not df.empty else None,
        "platform_detected": detected,
        "dayfirst_inferred": bool(dayfirst),
    }

    return ParseResult(df=df, stats=stats)

"""
In-memory WhatsApp .txt & .zip chat export parser (Android & iOS).

Privacy guarantee:
- Operates strictly on in-memory bytes/strings (`io.BytesIO` + `zipfile`).
- Never writes uploaded chat text or archive contents to disk.
- Never logs raw message text or raw URLs.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

# Safety limit against accidental huge files or zip bombs (uncompressed bytes per .txt)
MAX_UNCOMPRESSED_TXT_BYTES = 50 * 1024 * 1024  # 50 MB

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

# URL detector (used ONLY for aggregate link counts — URLs are never exported)
_URL_COUNT_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

_MEDIA_TOKENS = (
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "gif omitted",
    "document omitted",
    "contact card omitted",
    "location: https://maps.google.com",
    "live location shared",
    "poll:",
)

_DELETED_TOKENS = (
    "this message was deleted",
    "you deleted this message",
    "waiting for this message",
)

_CALL_TOKENS = (
    "voice call",
    "video call",
    "missed voice call",
    "missed video call",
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
        ts = pd.to_datetime(combined, dayfirst=dayfirst, errors="coerce")
    return None if pd.isna(ts) else ts


def _classify_skippable(text: str) -> Optional[str]:
    """
    Classify a message body as `'media'`, `'deleted'`, `'call'`, `'system'`,
    or `None` if it is a normal scorable message.
    """
    stripped = text.strip()
    if not stripped:
        return "system"
    lowered = stripped.lower()
    if lowered in {"null", "omitted"}:
        return "media"
    if any(tok == lowered or (tok in lowered and len(lowered) <= len(tok) + 28) for tok in _MEDIA_TOKENS):
        return "media"
    if any(tok == lowered or (tok in lowered and len(lowered) <= len(tok) + 28) for tok in _DELETED_TOKENS):
        return "deleted"
    if any(tok == lowered or (tok in lowered and len(lowered) <= len(tok) + 28) for tok in _CALL_TOKENS):
        return "call"
    if any(pat.search(stripped) for pat in _SYSTEM_PATTERNS) and len(stripped) < 140:
        return "system"
    return None


def _ensure_sender_meta(meta: Dict[str, Dict[str, int]], sender: str) -> Dict[str, int]:
    """Return mutable metadata counter dict for a sender."""
    if sender not in meta:
        meta[sender] = {"media_count": 0, "deleted_count": 0, "call_count": 0, "link_count": 0}
    return meta[sender]


def list_zip_txt_candidates(zip_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Inspect an uploaded WhatsApp `.zip` archive completely in memory and return
    candidate `.txt` chat logs, ignoring `__MACOSX/`, hidden `._*` files, and
    non-text attachments.

    Auto-recommendation priority:
      1. `_chat.txt` (standard iOS export filename)
      2. Filename containing `chat`
      3. Largest uncompressed `.txt` file
    """
    candidates: List[Dict[str, Any]] = []
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                p = PurePosixPath(info.filename)
                # Ignore macOS metadata folders & resource-fork files
                if any(part == "__MACOSX" for part in p.parts):
                    continue
                if p.name.startswith("._") or p.name.startswith("."):
                    continue
                if p.suffix.lower() != ".txt":
                    continue
                if info.file_size <= 0:
                    continue
                candidates.append({
                    "name": info.filename,
                    "basename": p.name,
                    "size_bytes": int(info.file_size),
                    "is_recommended": False,
                })
    except zipfile.BadZipFile as exc:
        raise ValueError("Uploaded file is not a valid `.zip` archive.") from exc

    if not candidates:
        return []

    def _priority(item: Dict[str, Any]) -> Tuple[int, int, int]:
        base = item["basename"].lower()
        is_exact_chat = 1 if base == "_chat.txt" else 0
        has_chat_word = 1 if "chat" in base else 0
        return (is_exact_chat, has_chat_word, item["size_bytes"])

    candidates.sort(key=_priority, reverse=True)
    candidates[0]["is_recommended"] = True
    return candidates


def read_zip_txt_member(zip_bytes: bytes, member_name: str) -> bytes:
    """Read a single `.txt` member from a `.zip` archive strictly in memory."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        info = zf.getinfo(member_name)
        if info.file_size > MAX_UNCOMPRESSED_TXT_BYTES:
            raise ValueError(
                f"Selected file exceeds the {MAX_UNCOMPRESSED_TXT_BYTES // (1024 * 1024)} MB safety limit."
            )
        with zf.open(info, "r") as fh:
            data = fh.read(MAX_UNCOMPRESSED_TXT_BYTES + 1)
            if len(data) > MAX_UNCOMPRESSED_TXT_BYTES:
                raise ValueError(
                    f"Selected file exceeds the {MAX_UNCOMPRESSED_TXT_BYTES // (1024 * 1024)} MB safety limit."
                )
            return data


def parse_whatsapp_chat(raw_input: Union[str, bytes]) -> ParseResult:
    """
    Parse a WhatsApp `.txt` export completely in memory.

    Supports both Android (`DD/MM/YYYY, HH:MM am/pm - Name: msg`) and iOS
    (`[DD/MM/YY, HH:MM:SS AM] Name: msg`) exports, handles multi-line messages,
    and excludes system notices, media placeholders, calls, and deleted lines
    while keeping metadata-only counts.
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
            d_s, t_s, prev_body, plat = raw_entries[-1]
            raw_entries[-1] = (d_s, t_s, prev_body + "\n" + line, plat)
        else:
            skipped_system += 1

    is_iso, dayfirst = _infer_date_order([e[0] for e in raw_entries])

    records: List[Dict[str, Any]] = []
    skipped_media = 0
    skipped_deleted = 0
    skipped_calls = 0
    skipped_invalid_ts = 0
    total_links = 0
    sender_meta: Dict[str, Dict[str, int]] = {}

    for date_s, time_s, body, plat in raw_entries:
        m_sb = _SENDER_BODY_RE.match(body)
        if not m_sb:
            skipped_system += 1
            continue

        sender = m_sb.group("sender").strip()
        msg_text = _EDITED_SUFFIX_RE.sub("", m_sb.group("text")).strip()

        skip_kind = _classify_skippable(msg_text)
        if skip_kind is not None:
            if skip_kind == "media":
                skipped_media += 1
                _ensure_sender_meta(sender_meta, sender)["media_count"] += 1
            elif skip_kind == "deleted":
                skipped_deleted += 1
                _ensure_sender_meta(sender_meta, sender)["deleted_count"] += 1
            elif skip_kind == "call":
                skipped_calls += 1
                _ensure_sender_meta(sender_meta, sender)["call_count"] += 1
            else:
                skipped_system += 1
            continue

        ts = _parse_timestamp(date_s, time_s, is_iso=is_iso, dayfirst=dayfirst)
        if ts is None:
            skipped_invalid_ts += 1
            continue

        n_links = len(_URL_COUNT_RE.findall(msg_text))
        total_links += n_links
        _ensure_sender_meta(sender_meta, sender)["link_count"] += n_links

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
        "skipped_media_count": int(skipped_media),
        "skipped_deleted_count": int(skipped_deleted),
        "skipped_call_count": int(skipped_calls),
        # Preserved aggregate key for backwards compatibility
        "skipped_media_or_deleted": int(skipped_media + skipped_deleted),
        "skipped_invalid_timestamps": int(skipped_invalid_ts),
        "total_links": int(total_links),
        "unique_senders": int(df["sender"].nunique()) if not df.empty else 0,
        "senders": sorted(df["sender"].unique().tolist()) if not df.empty else [],
        "sender_meta": sender_meta,
        "date_min": df["date"].min().strftime("%Y-%m-%d") if not df.empty else None,
        "date_max": df["date"].max().strftime("%Y-%m-%d") if not df.empty else None,
        "platform_detected": detected,
        "dayfirst_inferred": bool(dayfirst),
    }

    return ParseResult(df=df, stats=stats)


def parse_whatsapp_archive_or_txt(
    raw_bytes: bytes,
    filename: str,
    selected_member: Optional[str] = None,
) -> Tuple[ParseResult, List[Dict[str, Any]], Optional[str]]:
    """
    Unified in-memory entrypoint for `.txt` or `.zip` WhatsApp exports.
    Returns `(ParseResult, zip_candidates, chosen_member_name)`.
    """
    lower_name = (filename or "").lower()
    if lower_name.endswith(".zip"):
        candidates = list_zip_txt_candidates(raw_bytes)
        if not candidates:
            raise ValueError("No readable `.txt` chat file found inside this `.zip` archive.")
        valid_names = {c["name"] for c in candidates}
        chosen = selected_member if selected_member in valid_names else candidates[0]["name"]
        txt_bytes = read_zip_txt_member(raw_bytes, chosen)
        return parse_whatsapp_chat(txt_bytes), candidates, chosen

    return parse_whatsapp_chat(raw_bytes), [], None


# Long enough that "ok / haha / yes" repeats are not treated as forwards.
_DUP_MIN_CHARS = 40
_DUP_MIN_WORDS = 8
_FORWARD_MARK_RE = re.compile(
    r"\b(?:forwarded(?:\s+many\s+times)?|this\s+message\s+was\s+forwarded|fwd)\b",
    re.IGNORECASE,
)
_COMMENT_MARK_RE = re.compile(
    r"(replied\s+to\s+(?:your|a)\s+story|commented\s+on\s+(?:your|a)|status\s+reply)",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")


def _normalize_for_duplicate(text: str) -> str:
    """Lowercase and collapse whitespace. Used only for equality checks."""
    return _WS_RE.sub(" ", str(text).strip().lower())


def likely_forward_mask(df: pd.DataFrame) -> pd.Series:
    """
    Estimate which rows look like forwards, story comments, or repeated copy-paste.

    The second and later copies of a long message are flagged. Short replies
    such as "yes" or "haha" are kept. Explicit "forwarded" / story-comment
    wording is flagged even on the first copy. No message text is returned.
    """
    if df.empty or "text" not in df.columns:
        return pd.Series(False, index=df.index)

    if "timestamp" in df.columns:
        order = df["timestamp"].argsort(kind="mergesort")
        texts = df["text"].astype(str).iloc[order].tolist()
        index = df.index[order]
    else:
        texts = df["text"].astype(str).tolist()
        index = df.index

    flags: List[bool] = []
    seen: set = set()
    for text in texts:
        norm = _normalize_for_duplicate(text)
        marked = bool(_FORWARD_MARK_RE.search(text) or _COMMENT_MARK_RE.search(text))
        long_enough = len(norm) >= _DUP_MIN_CHARS or len(norm.split()) >= _DUP_MIN_WORDS
        duplicate = bool(long_enough and norm in seen)
        if long_enough and norm:
            seen.add(norm)
        flags.append(marked or duplicate)
    return pd.Series(flags, index=index)


def forward_hygiene_report(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Count likely forwards, story comments, and long duplicates.

    Returns counts plus a boolean mask. The report itself contains no message text.
    """
    if df.empty:
        return {
            "flagged_messages": 0,
            "scanned_messages": 0,
            "by_sender": {},
            "mask": pd.Series(dtype=bool),
        }

    mask = likely_forward_mask(df)
    by_sender: Dict[str, Dict[str, int]] = {}
    senders = df["sender"].astype(str) if "sender" in df.columns else pd.Series(["unknown"] * len(df), index=df.index)
    for sender, grp_mask in mask.groupby(senders):
        by_sender[str(sender)] = {
            "flagged": int(grp_mask.sum()),
            "scanned": int(grp_mask.shape[0]),
        }
    return {
        "flagged_messages": int(mask.sum()),
        "scanned_messages": int(len(df)),
        "by_sender": by_sender,
        "mask": mask,
    }


def apply_forward_hygiene(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Drop likely forwards/duplicates in memory and return `(kept_df, count_report)`.

    The count report's mask is removed so callers can log counts without holding
    a parallel copy of row positions longer than needed. Message text is not copied
    into the report.
    """
    report = forward_hygiene_report(df)
    mask = report.get("mask")
    if df.empty or mask is None or len(mask) == 0:
        public = {k: v for k, v in report.items() if k != "mask"}
        return df.copy(), public
    kept = df.loc[~mask].reset_index(drop=True)
    public = {k: v for k, v in report.items() if k != "mask"}
    return kept, public

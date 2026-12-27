"""
Unit tests for WhatsApp parser, lex_liwc_i scoring, privacy guardrails,
and Ollama offline fallback.

Compatible with both `pytest` and standard library `python -m unittest`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests

# Add src/ to import path
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from coach import build_aggregate_payload, generate_nudge, rule_based_fallback
from liwc_i import (
    DREADDIT_CONTROL_MEAN,
    DREADDIT_STRESS_MEAN,
    classify_self_focus_band,
    score_messages,
    tokenize_english_words,
)
from parser import parse_whatsapp_chat


class TestWhatsAppParser(unittest.TestCase):
    def test_android_multiline_and_skips(self) -> None:
        raw = (
            "\u200e10/04/2026, 9:15 am - Messages and calls are end-to-end encrypted.\n"
            "10/04/2026, 9:20\u202fam - Aarav: Hey there!\n"
            "Second line of Aarav's message.\n"
            "10/04/2026, 9:21 am - Meera: <Media omitted>\n"
            "10/04/2026, 9:22 am - Meera: This message was deleted\n"
            "10/04/2026, 9:25 am - Meera: All good now <This message was edited>\n"
        )
        res = parse_whatsapp_chat(raw)
        self.assertEqual(res.stats["platform_detected"], "android")
        self.assertEqual(res.stats["parsed_messages"], 2)
        self.assertEqual(res.stats["skipped_media_or_deleted"], 2)
        self.assertEqual(res.stats["skipped_system_lines"], 1)
        self.assertIn("Second line of Aarav's message.", res.df.iloc[0]["text"])
        self.assertEqual(res.df.iloc[1]["text"], "All good now")

    def test_ios_bracketed_format(self) -> None:
        raw = (
            "[12/05/26, 9:41:12 PM] Priya: I loved the movie!\n"
            "[12/05/26, 9:42:01 PM] Kabir: image omitted\n"
            "[13/05/26, 8:00:00 AM] Kabir: Good morning everyone\n"
        )
        res = parse_whatsapp_chat(raw)
        self.assertEqual(res.stats["platform_detected"], "ios")
        self.assertEqual(res.stats["parsed_messages"], 2)
        self.assertEqual(res.stats["unique_senders"], 2)
        self.assertEqual(res.stats["date_min"], "2026-05-12")
        self.assertEqual(res.stats["date_max"], "2026-05-13")

    def test_sample_chat_fixture_parses_cleanly(self) -> None:
        sample = Path(__file__).resolve().parent.parent / "examples" / "sample_chat.txt"
        res = parse_whatsapp_chat(sample.read_bytes())
        self.assertGreaterEqual(res.stats["parsed_messages"], 15)
        self.assertEqual(res.stats["unique_senders"], 4)


class TestLiwcIScoring(unittest.TestCase):
    def test_tokenizer_strips_urls_and_handles_contractions(self) -> None:
        toks = tokenize_english_words("I\u2019m checking https://example.com/i/me/my now!")
        self.assertEqual(toks, ["i'm", "checking", "now"])

    def test_exact_percentage_and_informal_im_toggle(self) -> None:
        df = pd.DataFrame([
            {
                "timestamp": pd.Timestamp("2026-05-01 10:00"),
                "date": pd.Timestamp("2026-05-01"),
                "sender": "A",
                "text": "I think my friend told me im ready",  # 8 words; 3 strict (i, my, me) or 4 w/ im
            }
        ])
        strict = score_messages(df, include_informal_im=False)
        self.assertEqual(strict["summary"]["total_words"], 8)
        self.assertEqual(strict["summary"]["i_pronoun_count"], 3)
        self.assertAlmostEqual(strict["summary"]["lex_liwc_i_pct"], 100.0 * 3 / 8, places=1)

        informal = score_messages(df, include_informal_im=True)
        self.assertEqual(informal["summary"]["i_pronoun_count"], 4)

    def test_hinglish_pronouns_not_counted_in_english_lexicon(self) -> None:
        df = pd.DataFrame([
            {
                "timestamp": pd.Timestamp("2026-05-01 10:00"),
                "date": pd.Timestamp("2026-05-01"),
                "sender": "A",
                "text": "Main mujhe mera chai pasand hai",
            }
        ])
        res = score_messages(df)
        self.assertEqual(res["summary"]["i_pronoun_count"], 0)
        self.assertEqual(res["summary"]["lex_liwc_i_pct"], 0.0)

    def test_rolling_weighted_average_across_days(self) -> None:
        df = pd.DataFrame([
            {
                "timestamp": pd.Timestamp("2026-05-01 10:00"),
                "date": pd.Timestamp("2026-05-01"),
                "sender": "A",
                "text": "I am happy",  # 1/3
            },
            {
                "timestamp": pd.Timestamp("2026-05-02 10:00"),
                "date": pd.Timestamp("2026-05-02"),
                "sender": "A",
                "text": "hello world nice sunny day today friend",  # 0/7
            },
        ])
        res = score_messages(df)
        # Word-weighted 7d rate = 1 / (3 + 7) = 10.0%
        self.assertAlmostEqual(res["summary"]["rolling_7d_latest"], 10.0, places=2)

    def test_band_boundaries(self) -> None:
        self.assertEqual(classify_self_focus_band(DREADDIT_CONTROL_MEAN - 0.1)[0], "Low / Chatty")
        self.assertEqual(classify_self_focus_band(DREADDIT_CONTROL_MEAN)[0], "Balanced")
        self.assertEqual(classify_self_focus_band(DREADDIT_STRESS_MEAN)[0], "Balanced")
        self.assertEqual(classify_self_focus_band(DREADDIT_STRESS_MEAN + 0.1)[0], "Elevated Self-Focus")


class TestPrivacyAndCoachFallback(unittest.TestCase):
    def test_payload_strips_raw_text_and_sender_names(self) -> None:
        fake_summary = {
            "lex_liwc_i_pct": 9.4,
            "band": "Balanced",
            "total_messages": 120,
            "total_words": 1500,
            "i_pronoun_count": 141,
            "unique_active_days": 14,
            "rolling_7d_latest": 9.8,
            "rolling_30d_latest": 9.2,
            "delta_7d_vs_30d": 0.6,
            "dreaddit_control_mean": 7.11,
            "dreaddit_stress_mean": 10.84,
            "raw_message_secret": "DO_NOT_LEAK_THIS_TEXT",
            "sender_name": "Real Person Name",
        }
        payload = build_aggregate_payload(fake_summary)
        self.assertNotIn("raw_message_secret", payload)
        self.assertNotIn("sender_name", payload)
        self.assertNotIn("DO_NOT_LEAK_THIS_TEXT", str(payload))
        self.assertNotIn("Real Person Name", str(payload))

    def test_ollama_offline_falls_back_gracefully(self) -> None:
        summary = {
            "lex_liwc_i_pct": 12.1,
            "band": "Elevated Self-Focus",
            "total_messages": 40,
            "total_words": 500,
            "i_pronoun_count": 60,
            "unique_active_days": 10,
            "rolling_7d_latest": 12.8,
            "rolling_30d_latest": 11.2,
            "delta_7d_vs_30d": 1.6,
            "dreaddit_control_mean": 7.11,
            "dreaddit_stress_mean": 10.84,
        }
        with patch("coach.requests.post", side_effect=requests.ConnectionError("offline")):
            msg, source, payload = generate_nudge(summary)
        self.assertEqual(source, "offline-rule-based-fallback")
        self.assertIn("Elevated Self-Focus", msg)
        self.assertIn("diagnosis", msg.lower())
        self.assertEqual(payload["band"], "Elevated Self-Focus")
        self.assertTrue(len(rule_based_fallback(payload)) > 20)


if __name__ == "__main__":
    unittest.main()

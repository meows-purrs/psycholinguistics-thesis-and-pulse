"""
WhatsApp Self-Focus Pulse — Local-First, Non-Clinical Streamlit App
===================================================================
Scans exported WhatsApp `.txt` chats completely in memory for English
first-person singular pronoun usage (`lex_liwc_i` proxy) and optionally
pairs aggregate-only metrics with a friendly local Ollama reflection nudge.

Run locally:
    streamlit run whatsapp-self-focus-pulse/src/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# Ensure sibling imports work whether launched via `streamlit run src/app.py` or from repo root
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from coach import (
    DEFAULT_MODELS,
    DEFAULT_OLLAMA_URL,
    HELPLINE_RESOURCES,
    build_aggregate_payload,
    generate_nudge,
)
from liwc_i import DREADDIT_CONTROL_MEAN, DREADDIT_STRESS_MEAN, score_messages
from parser import parse_whatsapp_chat

SAMPLE_CHAT_PATH = _SRC_DIR.parent / "examples" / "sample_chat.txt"

BAND_COLORS = {
    "Low / Chatty": "#2B6CB0",
    "Balanced": "#2F855A",
    "Elevated Self-Focus": "#C05621",
    "Insufficient Data": "#718096",
}


def build_trend_figure(daily_df) -> go.Figure:
    """Create interactive Plotly rolling trend chart with Dreaddit reference context."""
    fig = go.Figure()

    # Daily markers (light, secondary)
    active = daily_df[daily_df["words"] > 0]
    fig.add_trace(
        go.Scatter(
            x=active["date"],
            y=active["daily_liwc_i_pct"],
            mode="markers",
            name="Daily 'I' rate (%)",
            marker=dict(size=6, color="#A0AEC0", opacity=0.65),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Daily rate: %{y:.2f}%<extra></extra>",
        )
    )

    # 7-day rolling weighted trend
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["rolling_7d_pct"],
            mode="lines",
            name="7-day rolling (weighted)",
            line=dict(color="#3182CE", width=2.4),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>7d trend: %{y:.2f}%<extra></extra>",
        )
    )

    # 30-day rolling weighted trend
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["rolling_30d_pct"],
            mode="lines",
            name="30-day rolling (weighted)",
            line=dict(color="#2D3748", width=2.2, dash="dot"),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>30d trend: %{y:.2f}%<extra></extra>",
        )
    )

    # Non-diagnostic Dreaddit reference lines
    fig.add_hline(
        y=DREADDIT_CONTROL_MEAN,
        line_dash="dash",
        line_color="#2F855A",
        line_width=1.4,
        annotation_text=f"Dreaddit Control M ≈ {DREADDIT_CONTROL_MEAN:.2f}% (non-diagnostic)",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#2F855A"),
    )
    fig.add_hline(
        y=DREADDIT_STRESS_MEAN,
        line_dash="dash",
        line_color="#C05621",
        line_width=1.4,
        annotation_text=f"Dreaddit Stress M ≈ {DREADDIT_STRESS_MEAN:.2f}% (non-diagnostic)",
        annotation_position="top right",
        annotation_font=dict(size=10, color="#C05621"),
    )

    fig.update_layout(
        title='Self-Focus / "I"-Pronoun Index Over Time',
        xaxis_title="Date",
        yaxis_title='English 1st-Person Singular ("I/me/my") %',
        hovermode="x unified",
        template="plotly_white",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=55, r=30, t=70, b=50),
    )
    return fig


def build_token_bar_figure(token_counts: dict[str, int]) -> go.Figure:
    """Create horizontal bar chart of aggregate pronoun token counts."""
    top_items = list(token_counts.items())[:10]
    labels = [k for k, _ in reversed(top_items)]
    values = [v for _, v in reversed(top_items)]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color="#4A90E2",
            hovertemplate="<b>'%{y}'</b>: %{x:,} occurrences<extra></extra>",
        )
    )
    fig.update_layout(
        title="Aggregate Pronoun Breakdown (No Raw Messages Displayed)",
        xaxis_title="Total Count",
        yaxis_title="Token",
        template="plotly_white",
        height=320,
        margin=dict(l=65, r=25, t=55, b=40),
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="WhatsApp Self-Focus Pulse",
        page_icon="💬",
        layout="wide",
    )

    st.title("💬 WhatsApp Self-Focus Pulse")
    st.caption(
        'A playful, local-first psycholinguistics explorer for first-person singular ("I/me/my") pronoun patterns.'
    )

    # Prominent Non-Clinical & Privacy Banner
    st.info(
        "**Non-Clinical & Privacy Guarantee:** This app runs **in memory only** — uploaded chats are "
        "**never saved to disk** or logged. It does **not** calculate a depression rate, anxiety score, "
        "or medical diagnosis. Self-focus bands are lighthearted reflections anchored to research averages "
        "from Dreaddit (`Normal_Control M ≈ 7.11%`, `Stress M ≈ 10.84%`)."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("1. Load Chat Export")
        uploaded = st.file_uploader(
            "Upload WhatsApp `.txt` export",
            type=["txt"],
            help="Parsed completely in memory. Works with Android & iOS exports.",
        )
        use_sample = st.checkbox(
            "Load synthetic sample chat",
            value=(uploaded is None),
            help="Uses examples/sample_chat.txt (purely fictional fixture).",
        )

        st.header("2. Scoring Options")
        include_im = st.checkbox(
            'Count informal "im" (no apostrophe)',
            value=False,
            help='Counts exact token "im" alongside standard I/me/my/mine/myself and contractions.',
        )

        st.header("3. Local-First AI Nudge (Opt-in)")
        enable_ai = st.checkbox("Enable opt-in reflection nudge", value=False)
        ollama_url = st.text_input("Ollama endpoint", value=DEFAULT_OLLAMA_URL, disabled=not enable_ai)
        ollama_model = st.selectbox(
            "Ollama model",
            options=list(DEFAULT_MODELS),
            index=0,
            disabled=not enable_ai,
        )

        with st.expander("Support & Helpline Resources"):
            st.markdown(
                "This app is **not** a mental health service. If you ever feel overwhelmed, "
                "reaching out to someone you trust or a professional helpline can help:"
            )
            for item in HELPLINE_RESOURCES:
                st.markdown(f"- **{item['region']} — {item['name']}:** {item['contact']}")

    # Determine source bytes strictly in memory
    raw_content = None
    source_label = None
    if uploaded is not None:
        raw_content = uploaded.getvalue()
        source_label = "Uploaded WhatsApp export (in-memory)"
    elif use_sample and SAMPLE_CHAT_PATH.exists():
        raw_content = SAMPLE_CHAT_PATH.read_text(encoding="utf-8")
        source_label = "Synthetic sample chat (`examples/sample_chat.txt`)"

    if raw_content is None:
        st.warning("Upload a WhatsApp `.txt` export or toggle **Load synthetic sample chat** in the sidebar to begin.")
        return

    parsed = parse_whatsapp_chat(raw_content)
    pstats = parsed.stats
    df = parsed.df

    if df.empty:
        st.error(
            "No valid messages could be parsed from this file. Check that it is a standard Android or iOS WhatsApp `.txt` export."
        )
        return

    st.caption(
        f"**Source:** {source_label} · **Format detected:** `{pstats['platform_detected'].upper()}` · "
        f"**Messages parsed:** {pstats['parsed_messages']:,} "
        f"(skipped {pstats['skipped_media_or_deleted']} media/deleted & {pstats['skipped_system_lines']} system lines)"
    )

    # Sender filter (allows focusing on your own messages in a 1:1 or group export)
    sender_options = ["All participants"] + pstats["senders"]
    selected_sender = st.selectbox("Filter participant (recommended: pick yourself)", sender_options, index=0)
    df_view = df if selected_sender == "All participants" else df[df["sender"] == selected_sender]

    scored = score_messages(df_view, include_informal_im=include_im)
    summary = scored["summary"]
    daily_df = scored["daily"]
    token_counts = scored["token_counts"]
    by_sender_df = scored["by_sender"]

    # KPI Row
    band = summary["band"]
    band_color = BAND_COLORS.get(band, "#718096")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Messages", f"{summary['total_messages']:,}")
    c2.metric("English Words", f"{summary['total_words']:,}")
    c3.metric('"I"-Pronoun Index', f"{summary['lex_liwc_i_pct']:.2f}%")
    delta_txt = (
        f"{summary['delta_7d_vs_30d']:+.2f} pp vs 30d"
        if summary["delta_7d_vs_30d"] is not None
        else "N/A"
    )
    c4.metric("7-Day Rolling", f"{summary['rolling_7d_latest']:.2f}%" if summary["rolling_7d_latest"] is not None else "N/A", delta=delta_txt)
    with c5:
        st.markdown("**Self-Focus Band**")
        st.markdown(
            f"<div style='display:inline-block;padding:6px 12px;border-radius:16px;"
            f"background:{band_color};color:white;font-weight:600;font-size:0.95rem;'>{band}</div>",
            unsafe_allow_html=True,
        )
    st.caption(summary["band_description"])

    # Main trend chart
    st.plotly_chart(build_trend_figure(daily_df), use_container_width=True)

    # Secondary breakdown row (strictly aggregate — never prints raw chat lines)
    col_left, col_right = st.columns([1.05, 1.0])
    with col_left:
        if token_counts:
            st.plotly_chart(build_token_bar_figure(token_counts), use_container_width=True)
        else:
            st.info("No English first-person singular pronouns found in the selected slice.")
    with col_right:
        st.subheader("Participant Summary (Aggregate Only)")
        if not by_sender_df.empty:
            show_df = by_sender_df.rename(
                columns={
                    "sender": "Participant",
                    "messages": "Msgs",
                    "words": "Words",
                    "i_count": "'I' Hits",
                    "lex_liwc_i_pct": "'I' %",
                    "band": "Band",
                }
            ).copy()
            show_df["'I' %"] = show_df["'I' %"].map(lambda v: f"{v:.2f}%")
            st.dataframe(show_df, use_container_width=True, hide_index=True)

    # Opt-in AI Coach Section
    st.divider()
    st.subheader("🤖 Optional Local-First Reflection Nudge")
    sanitized_payload = build_aggregate_payload(summary)

    with st.expander("Inspect exact payload sent to local Ollama (zero chat text!)"):
        st.code(json.dumps(sanitized_payload, indent=2), language="json")

    if enable_ai:
        if st.button("Generate friendly nudge", type="primary"):
            with st.spinner(f"Contacting local Ollama ({ollama_model}) with aggregate metrics only..."):
                nudge_text, source_used, _ = generate_nudge(
                    summary, ollama_url=ollama_url, model=ollama_model
                )
            badge = "Local Ollama" if source_used.startswith("local-ollama") else "Offline Rule-Based Fallback"
            st.success(f"**Source:** `{badge}` (`{source_used}`)")
            st.markdown(nudge_text)
    else:
        st.caption("Enable **Enable opt-in reflection nudge** in the sidebar to try local Ollama (with automatic offline fallback).")

    # Transparency footer
    st.divider()
    st.caption(
        "**Language & Methodological Notes:** Uses an open-source English first-person singular proxy "
        "(`i, me, my, mine, myself, i'm, i've, i'll, i'd`), not proprietary LIWC-22. "
        "In **Hinglish / code-switched chats**, Hindi/regional self-pronouns (*main, mujhe, mera, meri, mere*) "
        "are **not counted**, which can lower reported percentages. Dreaddit reference means (~7.11% Control, ~10.84% Stress) "
        "come from Reddit disclosures and serve solely as non-diagnostic context — not a clinical threshold."
    )


if __name__ == "__main__":
    main()

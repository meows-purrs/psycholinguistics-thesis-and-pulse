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
import zipfile
from io import BytesIO
from html import escape as html_escape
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
from behavior import analyze_chat_behavior, build_group_export_json
from liwc_i import DREADDIT_CONTROL_MEAN, DREADDIT_STRESS_MEAN, score_messages
from parser import parse_whatsapp_chat
from plain_scores import (
    SCORE_ORDER,
    SCORE_TITLES,
    build_group_plain_scores,
    build_member_cards,
    clamp_score,
    render_plain_report_markdown,
)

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


def _score_meter_html(title: str, score: float, compact: bool = False) -> str:
    shown_score = clamp_score(score)
    width = shown_score * 10
    classes = "vibe-meter compact" if compact else "vibe-meter"
    return (
        f'<div class="{classes}">'
        f'<div class="vibe-meter-heading"><span>{html_escape(title)}</span>'
        f'<strong>{shown_score:.1f}<small>/10</small></strong></div>'
        f'<div class="vibe-track" role="meter" aria-valuemin="0" aria-valuemax="10" '
        f'aria-valuenow="{shown_score:.1f}" aria-label="{html_escape(title)}">'
        f'<span style="width:{width:.1f}%"></span></div></div>'
    )


def _member_carousel_html(member_cards: list[dict]) -> str:
    rendered_cards = []
    for card in member_cards:
        scores_html = "".join(
            _score_meter_html(SCORE_TITLES[key], card["scores"][key], compact=True)
            for key in SCORE_ORDER
        )
        rendered_cards.append(
            '<article class="member-card">'
            '<div class="member-card-heading">'
            f'<span class="member-emoji">{html_escape(str(card["emoji"]))}</span>'
            '<div class="member-identity">'
            f'<div class="member-nickname">{html_escape(str(card["nickname"]))}</div>'
            f'<div class="member-sender">{html_escape(str(card["sender"]))}</div>'
            '</div></div>'
            f'<p class="member-tagline">{html_escape(str(card["tagline"]))}</p>'
            f'<div class="member-scores">{scores_html}</div>'
            '</article>'
        )
    return (
        '<div class="member-carousel" aria-label="Swipeable participant personality cards">'
        + "".join(rendered_cards)
        + "</div>"
    )


def main() -> None:
    st.set_page_config(
        page_title="WhatsApp Self-Focus Pulse",
        page_icon="💬",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        :root {
            --pulse-ink: #20233a;
            --pulse-muted: #69708b;
            --pulse-accent: #6959d8;
            --pulse-track: #e8eaf4;
            --pulse-surface: rgba(255, 255, 255, .82);
        }
        html, body, [class*="stApp"] {
            font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
                "Segoe UI", sans-serif;
            color: var(--pulse-ink);
        }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(160deg, #f3f5ff 0%, #fafbff 42%, #fff 100%);
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1120px;
            padding-top: 1.25rem;
            padding-bottom: 2rem;
        }
        [data-testid="stHeader"] { background: transparent; }
        section[data-testid="stSidebar"] { display: none; }
        h1, h2, h3 {
            color: var(--pulse-ink);
            letter-spacing: -.035em;
        }
        h1 { font-weight: 780; }
        [data-testid="stFileUploader"], [data-testid="stExpander"] {
            border: 1px solid rgba(118, 124, 164, .18);
            border-radius: 20px;
            background: var(--pulse-surface);
            box-shadow: 0 8px 28px rgba(44, 49, 92, .055);
        }
        .participant-list {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 0 0 12px;
        }
        .participant-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            border: 1px solid rgba(105, 89, 216, .17);
            border-radius: 999px;
            padding: 7px 12px;
            background: rgba(255, 255, 255, .78);
            color: var(--pulse-ink);
            font-size: .88rem;
            box-shadow: 0 3px 12px rgba(44, 49, 92, .045);
        }
        .participant-nickname { color: var(--pulse-muted); }
        .group-score-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin: 8px 0 22px;
        }
        .group-score-card, .member-card {
            border: 1px solid rgba(118, 124, 164, .2);
            border-radius: 20px;
            background: var(--pulse-surface);
            box-shadow: 0 10px 28px rgba(44, 49, 92, .075);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
        }
        .group-score-card { padding: 15px 16px; }
        .vibe-meter-heading {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            color: var(--pulse-ink);
            font-size: .9rem;
            font-weight: 650;
        }
        .vibe-meter-heading strong { white-space: nowrap; }
        .vibe-meter-heading small {
            color: var(--pulse-muted);
            font-size: .72rem;
            font-weight: 500;
            margin-left: 2px;
        }
        .vibe-track {
            height: 7px;
            overflow: hidden;
            margin-top: 9px;
            border-radius: 999px;
            background: var(--pulse-track);
        }
        .vibe-track span {
            display: block;
            height: 100%;
            border-radius: inherit;
            background: linear-gradient(90deg, #8b7cf6, var(--pulse-accent));
        }
        .member-carousel {
            display: flex;
            gap: 16px;
            overflow-x: auto;
            padding: 8px 2px 18px;
            scroll-snap-type: x mandatory;
            -webkit-overflow-scrolling: touch;
            scrollbar-width: thin;
        }
        .member-card {
            box-sizing: border-box;
            flex: 0 0 320px;
            min-width: 320px;
            padding: 20px;
            scroll-snap-align: center;
        }
        .member-card-heading {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .member-emoji {
            display: grid;
            width: 52px;
            height: 52px;
            flex: 0 0 52px;
            place-items: center;
            border: 1px solid rgba(105, 89, 216, .16);
            border-radius: 18px;
            background: linear-gradient(145deg, #f2efff, #fff);
            font-size: 1.8rem;
        }
        .member-nickname {
            color: var(--pulse-ink);
            font-size: 1.15rem;
            font-weight: 760;
            line-height: 1.2;
        }
        .member-sender {
            margin-top: 4px;
            color: var(--pulse-muted);
            font-size: .9rem;
        }
        .member-tagline {
            min-height: 2.6em;
            margin: 14px 0 18px;
            color: #525a75;
            font-size: .91rem;
        }
        .member-scores { display: grid; gap: 11px; }
        .vibe-meter.compact .vibe-meter-heading { font-size: .82rem; }
        .vibe-meter.compact .vibe-track { height: 6px; margin-top: 6px; }
        [data-testid="stDownloadButton"] button, .stButton button {
            border-radius: 14px;
            font-weight: 650;
        }
        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"] {
                padding: .8rem .85rem 1.5rem;
            }
            h1 { font-size: 1.8rem; }
            .group-score-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; }
            .group-score-card { padding: 12px; }
            .vibe-meter-heading { font-size: .82rem; }
            .member-card {
                flex-basis: 85vw;
                min-width: 85vw;
                max-width: 85vw;
                padding: 17px;
            }
            .member-carousel { gap: 12px; }
            .participant-pill { padding: 7px 10px; font-size: .82rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("💬 WhatsApp Self-Focus Pulse")
    st.caption("A playful group-chat pulse. In-memory, private, and not a diagnosis.")

    uploaded = st.file_uploader(
        "Drop your WhatsApp `.txt` or `.zip` export here",
        type=["txt", "zip"],
        help="ZIP archives must contain exactly one `.txt` chat export.",
    )
    use_sample = st.checkbox(
        "Try a fictional sample chat",
        value=(uploaded is None),
        help="The sample contains no real chat data.",
    )

    with st.expander("How to export WhatsApp chat (Without Media)"):
        android_tab, iphone_tab = st.tabs(["Android", "iPhone"])
        with android_tab:
            st.markdown(
                "1. Open the chat → **⋮** → **More** → **Export chat**.\n"
                "2. Choose **Without Media**, then save or share the export."
            )
        with iphone_tab:
            st.markdown(
                "1. Open the chat → tap the name at the top → **Export Chat**.\n"
                "2. Choose **Without Media**, then save or share the export."
            )

    st.caption("Chats are analyzed in memory and never saved by the app.")

    # Determine source bytes strictly in memory
    raw_content = None
    source_label = None
    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        if uploaded.name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(BytesIO(upload_bytes)) as archive:
                    text_files = [
                        entry for entry in archive.infolist()
                        if not entry.is_dir() and entry.filename.lower().endswith(".txt")
                    ]
                    if len(text_files) != 1:
                        st.error("The ZIP must contain exactly one `.txt` WhatsApp chat export.")
                        return
                    raw_content = archive.read(text_files[0])
            except (zipfile.BadZipFile, KeyError, RuntimeError, OSError):
                st.error("Could not read this ZIP. Check that it is a valid, unencrypted archive.")
                return
            source_label = "ZIP export"
        else:
            raw_content = upload_bytes
            source_label = "TXT export"
    elif use_sample and SAMPLE_CHAT_PATH.exists():
        raw_content = SAMPLE_CHAT_PATH.read_text(encoding="utf-8")
        source_label = "Fictional sample"

    if raw_content is None:
        st.info("Upload a WhatsApp export to see your group pulse.")
        return

    parsed = parse_whatsapp_chat(raw_content)
    pstats = parsed.stats
    df = parsed.df
    if df.empty:
        st.error("No valid WhatsApp messages were found in this export.")
        return

    with st.expander("Advanced settings"):
        include_im = st.checkbox(
            'Count informal "im" (no apostrophe)',
            value=False,
            help='Counts exact token "im" alongside standard I/me/my/mine/myself and contractions.',
        )
        enable_ai = st.checkbox("Enable opt-in reflection nudge", value=False)
        ollama_url = st.text_input("Ollama endpoint", value=DEFAULT_OLLAMA_URL, disabled=not enable_ai)
        ollama_model = st.selectbox(
            "Ollama model",
            options=list(DEFAULT_MODELS),
            index=0,
            disabled=not enable_ai,
        )
        sender_options = ["All participants"] + pstats["senders"]
        selected_sender = st.selectbox(
            "Participant filter",
            sender_options,
            index=0,
            help="Choose one participant for the pronoun trend details below.",
        )
        with st.expander("Support & helpline resources"):
            st.markdown(
                "This app is not a mental health service. If you feel overwhelmed, consider "
                "reaching out to someone you trust or a professional helpline:"
            )
            for item in HELPLINE_RESOURCES:
                st.markdown(f"- **{item['region']} — {item['name']}:** {item['contact']}")

    st.caption(
        f"{source_label} · {pstats['platform_detected'].upper()} · {pstats['parsed_messages']:,} messages"
    )

    df_view = df if selected_sender == "All participants" else df[df["sender"] == selected_sender]

    scored = score_messages(df_view, include_informal_im=include_im)
    summary = scored["summary"]
    daily_df = scored["daily"]
    token_counts = scored["token_counts"]
    by_sender_df = scored["by_sender"]

    # Group cards and reports always describe the complete uploaded chat,
    # regardless of the participant filter used for the charts above.
    group_scored = (
        scored
        if selected_sender == "All participants"
        else score_messages(df, include_informal_im=include_im)
    )
    behavior = analyze_chat_behavior(df, group_scored["by_sender"])
    group_summary = group_scored["summary"]
    roster_df = behavior["roster"]
    overall_behavior = behavior["overall"]
    roster_rows = roster_df.to_dict(orient="records")
    group_scores = build_group_plain_scores(group_summary, overall_behavior, roster_rows)
    member_cards = build_member_cards(
        roster_rows,
        total_messages=group_summary["total_messages"],
        total_words=group_summary["total_words"],
    )

    st.subheader("Group vibe scores")
    st.caption("Just for fun · not a diagnosis")
    group_score_cards = "".join(
        f'<div class="group-score-card">{_score_meter_html(SCORE_TITLES[key], group_scores[key])}</div>'
        for key in SCORE_ORDER
    )
    st.markdown(f'<div class="group-score-grid">{group_score_cards}</div>', unsafe_allow_html=True)

    st.subheader("Who’s in the chat")
    participant_pills = "".join(
        '<span class="participant-pill">'
        f'{html_escape(str(card["emoji"]))} {html_escape(str(card["sender"]))}'
        f'<span class="participant-nickname">· {html_escape(str(card["nickname"]))}</span>'
        '</span>'
        for card in member_cards
    )
    st.markdown(f'<div class="participant-list">{participant_pills}</div>', unsafe_allow_html=True)

    st.subheader("Swipe to meet the group")
    st.markdown(_member_carousel_html(member_cards), unsafe_allow_html=True)

    group_report = json.loads(
        build_group_export_json(
            group_summary,
            roster_df,
            overall_behavior,
            pstats["date_min"],
            pstats["date_max"],
            pstats["platform_detected"],
        )
    )
    group_report["group_vibe_scores"] = group_scores
    member_scores_by_sender = {card["sender"]: card["scores"] for card in member_cards}
    for member in group_report["member_roster"]:
        member["vibe_scores"] = member_scores_by_sender.get(member["sender"], {})
    json_report = json.dumps(group_report, indent=2, ensure_ascii=False)
    markdown_report = render_plain_report_markdown(group_scores, member_cards)

    report_json_col, report_markdown_col = st.columns(2)
    report_json_col.download_button(
        "Download JSON report",
        data=json_report,
        file_name="whatsapp_group_report.json",
        mime="application/json",
        width="stretch",
    )
    report_markdown_col.download_button(
        "Download Markdown report",
        data=markdown_report,
        file_name="whatsapp_group_report.md",
        mime="text/markdown",
        width="stretch",
    )

    with st.expander("Pronoun trends & details"):
        # KPI row for the existing pronoun-focused analysis.
        band = summary["band"]
        band_color = BAND_COLORS.get(band, "#718096")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Messages", f"{summary['total_messages']:,}")
        c2.metric("English words", f"{summary['total_words']:,}")
        c3.metric('"I" pronoun index', f"{summary['lex_liwc_i_pct']:.2f}%")
        delta_txt = (
            f"{summary['delta_7d_vs_30d']:+.2f} pp vs 30d"
            if summary["delta_7d_vs_30d"] is not None
            else "N/A"
        )
        c4.metric(
            "7-day rolling",
            f"{summary['rolling_7d_latest']:.2f}%"
            if summary["rolling_7d_latest"] is not None
            else "N/A",
            delta=delta_txt,
        )
        with c5:
            st.markdown("**Self-focus band**")
            st.markdown(
                f"<div style='display:inline-block;padding:6px 12px;border-radius:16px;"
                f"background:{band_color};color:white;font-weight:600;font-size:0.95rem;'>{band}</div>",
                unsafe_allow_html=True,
            )
        st.caption(summary["band_description"])

        st.plotly_chart(build_trend_figure(daily_df), width='stretch')

        col_left, col_right = st.columns([1.05, 1.0])
        with col_left:
            if token_counts:
                st.plotly_chart(build_token_bar_figure(token_counts), width='stretch')
            else:
                st.info("No English first-person singular pronouns found in this slice.")
        with col_right:
            st.markdown("**Participant summary**")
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
                st.dataframe(show_df, width='stretch', hide_index=True)

    if enable_ai:
        with st.expander("Optional local reflection nudge"):
            sanitized_payload = build_aggregate_payload(summary)
            with st.expander("Inspect the aggregate-only payload sent to local Ollama"):
                st.code(json.dumps(sanitized_payload, indent=2), language="json")
            if st.button("Generate friendly nudge", type="primary"):
                with st.spinner(f"Contacting local Ollama ({ollama_model}) with aggregate metrics only..."):
                    nudge_text, source_used, _ = generate_nudge(
                        summary, ollama_url=ollama_url, model=ollama_model
                    )
                badge = "Local Ollama" if source_used.startswith("local-ollama") else "Offline rule-based fallback"
                st.success(f"**Source:** `{badge}` (`{source_used}`)")
                st.markdown(nudge_text)

    st.caption(
        "Uses an English-language pronoun proxy; Hinglish and regional pronouns are not included."
    )


if __name__ == "__main__":
    main()

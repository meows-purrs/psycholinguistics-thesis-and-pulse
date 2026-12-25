# Psycholinguistics Thesis & Self-Focus Pulse

A combined **M.Sc. Psychology computational psycholinguistics research pipeline** and **local-first, non-clinical Streamlit companion app** centered on first-person singular pronoun usage (`lex_liwc_i`, LIWC "I").

```text
psycholinguistics-thesis-and-pulse/
├── data/
│   └── dreaddit_jamovi_streamlined_ready.csv   # Frozen copy of N=2,838 Dreaddit dataset (SHA-256 verified)
├── thesis_pipeline/
│   ├── run_analysis.py                         # Reproducible end-to-end thesis pipeline
│   └── outputs/                                # manifest.json, CSV tables, benchmark .md, Jamovi checklist, fig1–fig3.png
└── whatsapp-self-focus-pulse/
    ├── src/                                    # In-memory parser, lex_liwc_i scorer, aggregate-only Ollama coach, Streamlit UI
    ├── tests/                                  # Unit tests (parser, scoring, privacy, offline fallback)
    └── examples/sample_chat.txt                # Synthetic fixture only
```

## Deliverable 1 — Reproducible Thesis Pipeline (`thesis_pipeline/`)
- **Dataset (`data/dreaddit_jamovi_streamlined_ready.csv`):** Byte-for-byte frozen copy of `dreaddit_final_cleaned.csv` (`N = 2,838`, `SHA-256: 1e681a046956f174f71980d60b7aba351cbc8042209aa02be9cb63d8c9d3f812`). `Normal_Control` (`n = 1,350`) vs. `Stress` (`n = 1,488`) across 10 subreddits including `r/anxiety` (`n = 503`) and `r/ptsd` (`n = 584`).
- **Key Empirical Finding:** `lex_liwc_i` is the strongest marker separating `Stress` (`M = 10.84%`, `SD = 4.02`) from `Normal_Control` (`M = 7.11%`, `SD = 4.52`), with **Hedges' *g* = 0.875** (`95% CI [0.797, 0.957]`, Cliff's *δ* = `+0.463`), outperforming `absolutist_density` (*g* = `0.103`, `54.0%` zeros) and remaining robust under HC3 SEs, subreddit fixed effects, `post_id`-clustered SEs (`2,343` unique posts), and 5-fold stratified CV logistic regression (`AUC = 0.731` alone vs. `0.531` for `absolutist_density`).
- **Scientific Scope Guardrail:** This CSV contains **no clinical depression label**. Depression comparisons are strictly scoped as an **external literature benchmark** (`thesis_pipeline/outputs/depression_anxiety_benchmark_template.md` and `table4_external_benchmark_scaffold.csv`), never merged into `N = 2,838`.

Run:
```bash
python3 thesis_pipeline/run_analysis.py
```

## Deliverable 2 — WhatsApp Self-Focus Pulse (`whatsapp-self-focus-pulse/`)
- **Non-Clinical Framing:** Displays a playful **Self-Focus / "I"-Pronoun Index** (`Low / Chatty`, `Balanced`, `Elevated Self-Focus`) anchored strictly as non-diagnostic context to Dreaddit means (`Control ≈ 7.11%`, `Stress ≈ 10.84%`). **Never outputs a depression rate or diagnosis.**
- **Privacy Architecture:** Parses WhatsApp `.txt` exports **in memory only** — no chat text is saved, logged, or sent to any API. Even when the optional local AI nudge is enabled, **only aggregate numeric metrics** are passed.
- **Local-First AI (Ollama):** Defaults to `http://localhost:11434/api/generate` (`llama3.2` or `phi3`). Automatically falls back to a warm, rule-based offline reflection nudge if Ollama isn't running.
- **Hinglish & Code-Switching Limitation:** Uses an open-source English first-person singular proxy (`i, me, my, mine, myself, i'm, i've, i'll, i'd`). Non-English self-pronouns (*main, mujhe, mera, meri, mere*) are not counted, which can lower reported rates in Hinglish or multilingual chats.

Run:
```bash
pip install -r requirements.txt
streamlit run whatsapp-self-focus-pulse/src/app.py
```

Optional local Ollama setup:
```bash
ollama serve
ollama pull llama3.2   # or: ollama pull phi3
```

## Ethics & Helpline Resources
This repository is for educational, thesis research, and personal language-curiosity purposes only — **not** for medical diagnosis, screening, or clinical triage.
- **India:** Tele-MANAS `14416` / `1-800-891-4416` (24/7) · iCall (TISS) `9152987821`
- **US & Canada:** Call or text `988`
- **UK:** Samaritans `116 123`
- **Global:** https://findahelpline.com/

## License
MIT License — see [LICENSE](LICENSE).

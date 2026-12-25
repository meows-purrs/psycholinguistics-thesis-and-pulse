# WhatsApp Self-Focus Pulse

A playful, **non-clinical**, local-first Streamlit app that analyzes exported WhatsApp `.txt` chats **in memory** for English first-person singular pronoun usage (`I / me / my / mine / myself` + contractions).

> **Not a clinical tool.** This app never calculates a depression rate, anxiety score, or diagnosis. Bands (`Low / Chatty`, `Balanced`, `Elevated Self-Focus`) are lighthearted reflections anchored solely for context to Dreaddit research averages (`Normal_Control M ≈ 7.11%`, `Stress M ≈ 10.84%`).

## Privacy Architecture
- **In-memory only:** Uploaded `.txt` files are decoded and scored in RAM — never saved to disk or logged.
- **Aggregate-only AI payload:** The optional local Ollama prompt receives **only** aggregate numeric metrics (e.g., overall `%`, word count, active days, 7d/30d rolling rates). Raw chat text and participant names are never sent.
- **Local-first AI:** Defaults to Ollama on `http://localhost:11434/api/generate` (`llama3.2` or `phi3`). If Ollama is offline, the app seamlessly uses a friendly rule-based fallback.

## Hinglish & Code-Switching Limitation
The scorer uses a transparent English LIWC-inspired proxy (`i, me, my, mine, myself, i'm, i've, i'll, i'd`, plus optional informal `im`). It is **not** proprietary LIWC-22 software. In **Hinglish or other code-switched chats**, non-English self-pronouns (e.g., *main*, *mujhe*, *mera*, *meri*, *mere*) are **not counted**, which can artificially lower reported percentages.

## Quickstart
```bash
pip install -r requirements.txt
streamlit run src/app.py
```

### Optional: Run Ollama Locally
```bash
ollama serve
ollama pull llama3.2   # or: ollama pull phi3
```

### Run Tests
```bash
pytest tests/test_parser_and_i.py
# or without pytest:
python3 -m unittest tests/test_parser_and_i.py
```

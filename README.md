# PromptWaves | Autonomous Multi-Agent AI Research Desk (Indian Equities)

An educational Streamlit web application built for the **PromptWaves Hackathon**. It provides Indian retail investors with an autonomous, multi-agent equity research desk combining live NSE market data (`yfinance`) and Google Gemini AI (`google-genai`) with prompt-injection defense, structured agent debate, strict citation verification, and beginner-friendly paper-trading guidance.

> **Educational Disclaimer:** This project is strictly for **educational and paper-trading demonstration purposes only**. It does **not** provide financial, investment, or tax advice, and the authors are not SEBI-registered investment advisors.

---

## Key Features

1. **Live Input & Judge Evaluation Console**
   - Select popular NSE tickers (`RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, etc.) or enter any custom `.NS` / `.BO` symbol.
   - Paste custom news headlines/articles or use 1-click **Judge Test Presets** (valid bullish news, valid headwind news, prompt-injection attack, and pump-and-dump WhatsApp rumor).
2. **Manipulation & Prompt Injection Security Gate**
   - A dedicated Guardrail Agent (backed by deterministic defense-in-depth regex heuristics) inspects pasted news *before* analysis for prompt-injection overrides (e.g., `"ignore previous instructions"`) and pump-and-dump / unverified rumor hype.
   - Malicious or manipulative inputs are quarantined and blocked from entering the debate pipeline.
3. **3-Agent Debate + Chief Judge Forecast**
   - **Bull Agent**, **Bear Agent**, and **Risk Agent** run concurrently via `google-genai` structured outputs, with an optional Round 2 cross-examination rebuttal.
   - **Judge Agent** synthesizes all arguments and outputs a calibrated probability forecast (e.g., *"64% chance to outperform Nifty 50 over 4 weeks"*).
4. **Strict Grounded Citations & Programmatic Verification**
   - Live metrics and news are compiled into an immutable **Evidence Ledger** (`[YF-LTP]`, `[YF-4W-ALPHA]`, `[YF-VOL-BETA]`, `[YF-NEWS-1]`, `[USER-NEWS-1]`, etc.).
   - Every agent claim must reference an exact `evidence_id` and quote the underlying metric/snippet, which is deterministically audited in Python (`src/citation_verifier.py`).
5. **Virtual Paper Portfolio & Beginner Summary**
   - Computes a conservative virtual paper-trading allocation (virtual INR only) scaled by probability and 30D volatility, paired with an ATR-anchored stop-loss rule and a jargon-free summary for first-time investors.

---

## Data Sources & AI Disclosure

- **Market & Fundamental Data:** [`yfinance`](https://pypi.org/project/yfinance/) (Yahoo Finance NSE stock OHLCV history, fundamentals, recent headlines, and Nifty 50 `^NSEI` benchmark data).
- **AI Reasoning & Structured Agents:** [Google Gemini API](https://ai.google.dev/) via the official `google-genai` Python SDK (`gemini-2.5-flash` default).
- **Development Tooling Disclosure:** **Google Antigravity** was used to design, scaffold, and build this project.

---

## Project Structure

```text
promptwaves-indian-research-desk/
├── app.py                     # Streamlit UI, Plotly charts, and Judge testing dashboard
├── src/
│   ├── __init__.py
│   ├── config.py              # NSE presets, risk profiles, judge test presets, disclaimers
│   ├── schemas.py             # Pydantic schemas for Guardrail, Claims, Debate, Judge, Portfolio
│   ├── market_data.py         # yfinance NSE + Nifty 50 fetcher and Evidence Ledger builder
│   ├── citation_verifier.py   # Deterministic citation & quote auditor
│   ├── agents.py              # Guardrail, Bull/Bear/Risk debate, Rebuttals, and Judge agents
│   └── portfolio.py           # Virtual paper-trading allocation & stop-loss calculator
├── tests/
│   └── test_core.py           # Unit tests for heuristics, citations, ticker normalization, portfolio
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure your Gemini API key

Copy `.env.example` to `.env` and add your key (or paste it directly in the Streamlit sidebar):

```bash
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

### 4. Run unit tests

```bash
pytest -v
```

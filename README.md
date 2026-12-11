---
title: Job Affinity Analyzer
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Job Affinity Analyzer (Multi-AI Public Edition)

A public-ready, profile-agnostic FastAPI web app that takes **any user's CV** (PDF, DOCX, or TXT) and **any LinkedIn job search link** (or pasted job descriptions), evaluates up to **200 positions per link** across **multiple free-tier AI providers** with automatic failover, and lets visitors download a color-coded **Excel (`.xlsx`)** report or **1-click copy** the table straight into their own Google Sheet (`sheets.new`).

---

## Project Structure

```text
core/
  config.py            # Multi-provider free AI server config (.env)
  models.py            # Pydantic schemas (JobPosting, UserPreferences, JobEvaluation, etc.)
  cv_parser.py         # Extracts clean text from PDF, DOCX, and TXT resumes
  linkedin_scraper.py  # Login-free public LinkedIn collector (multi-geoId safe) + manual paste
  ai_router.py         # Multi-AI router with round-robin, failover, and per-model cooldowns
  analyzer.py          # Generalized ATS engine (EN/ES, step-back detection, mode bonuses, presets)
  exporter.py          # Styled 2-tab Excel (.xlsx) generator

fastapi_app/
  main.py              # Async FastAPI backend with SSE live streaming & stateless Excel export
  static/index.html    # Responsive single-page UI (drag-and-drop, filters, Observations, copy to Sheets)

tests/
  test_core_and_api.py # Automated unit & end-to-end API tests
```

---

## 1. Setup Free Multi-AI Keys (Server-Side — Visitors Never Need Keys)

Copy `.env.example` to `.env` and add **at least one** free API key. Adding **2 or 3 free providers** virtually eliminates `429` / `503` limits because the router spreads load across providers and puts rate-limited models on temporary cooldown.

| Provider | Env Variable | Free Tier Highlights | Where to Get Free Key |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | `GEMINI_API_KEY` | Structured JSON output, multiple flash models | https://aistudio.google.com/apikey |
| **Groq** | `GROQ_API_KEY` | Extremely fast Llama 3.3 70B & Qwen3 32B | https://console.groq.com/keys |
| **OpenRouter** | `OPENROUTER_API_KEY` | Pool of `:free` community models + `openrouter/free` auto-router | https://openrouter.ai/keys |
| **Mistral AI** | `MISTRAL_API_KEY` | Free Experiment tier (`mistral-small-latest`) | https://console.mistral.ai/api-keys |
| **Cerebras** | `CEREBRAS_API_KEY` | Ultra-fast free Llama 3.3 70B inference | https://cloud.cerebras.ai/ |

---

## 2. Running Locally

```powershell
.venv\Scripts\uvicorn.exe fastapi_app.main:app --reload --port 8000
```

- Open **http://127.0.0.1:8000** in your browser.
- Auto-generated API docs: **http://127.0.0.1:8000/docs**.
- Run tests: `.venv\Scripts\pytest.exe -v`.

---

## 3. Deploying to a Free Public Link

The included [Dockerfile](Dockerfile) works out of the box on **Render** (Web Service), **Hugging Face Spaces** (Docker SDK), or **Railway**:
1. Push this repo to GitHub (`.env` is gitignored so your keys stay private).
2. Connect the repo on Render / Hugging Face Spaces using the Dockerfile.
3. Add your free API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, etc.) in the platform's **Environment Variables / Secrets** panel.

# Machine Learning Essentials — NidusLab Grounded PDF Chatbot

A grounded question-answering service for `data/Machine_Learning_Essentials.pdf` (48 pages) built with Python, PyMuPDF, FAISS, BM25, deterministic Python calculation helpers, configurable LLM providers, and FastAPI.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the offline/online pipeline diagrams and [TEST_REPORT.md](TEST_REPORT.md) for full 25-question evaluation metrics, live `POST /ask` benchmark outputs, and documented failures.

---

## Fresh-Clone Setup & Run (Windows PowerShell)

`.gitignore` excludes `data/*.pdf` and generated `output/` artifacts, so a fresh clone from GitHub needs a one-time local build before starting the server:

> **Python / Windows note:** This repository runs in `.venv` on **CPython 3.14.6** (or Python 3.12+). Under Windows Application Control on this host, `transformers>=5.0`, `faiss-cpu>=1.13.2`, and `uvicorn[standard]` trigger blocked native binaries. [requirements.txt](requirements.txt) pins verified working versions (`faiss-cpu==1.12.0`, `sentence-transformers==5.7.0`, `transformers==4.57.6`, `uvicorn==0.56.0` plain, `fastapi==0.166.0`, `httpx==0.29.0`, `requests==2.34.2`, `PyMuPDF==1.26.6`, `rank-bm25==0.2.2`, `numpy>=1.26`).

```powershell
# 1. Create venv and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Place the textbook PDF in data/ (gitignored):
#    data/Machine_Learning_Essentials.pdf

# 3. Build local extraction, chunk, and search artifacts once into output/
#    (src/layout.py already includes saved figure descriptions and Figure 7.1.1 path rules, so no vision API is required)
.\.venv\Scripts\python.exe -m src.extract
.\.venv\Scripts\python.exe -m src.chunk
.\.venv\Scripts\python.exe -m src.index

# 4. Copy .env.example to .env (gitignored) and configure an LLM provider:
#    Supported LLM_PROVIDER values: groq, openai, openai_compatible, gemini, ollama
Copy-Item .env.example .env
# Example (Groq):
#   LLM_PROVIDER=groq
#   LLM_MODEL=llama-3.3-70b-versatile
#   LLM_API_KEY=<your-api-key>
# (Or Gemini: LLM_PROVIDER=gemini, LLM_MODEL=gemini-2.5-flash, LLM_API_KEY=<key>)
# (Or local Ollama: LLM_PROVIDER=ollama, LLM_MODEL=qwen2.5:7b-instruct, LLM_BASE_URL=http://localhost:11434/v1)

# 5. Start the unified app (same-origin Web UI + API at http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# Or run with the zero-dependency Node launcher:
npm run dev
```

Open **http://127.0.0.1:8000** for the unified ChatGPT-style UI, citations, `/assets/` figure/table crops, and API endpoints (`GET /health`, `POST /ask`).

### API Request Examples

**Health check (`GET /health`):**

```powershell
# Windows PowerShell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

```bash
# curl (macOS/Linux, or use curl.exe in PowerShell)
curl -s http://127.0.0.1:8000/health
```

Expected response: `{"status":"ok","index_loaded":true,"chunk_count":166}` (returns `"degraded"` with `index_loaded: false` if index files are missing or stale).

**Ask a question (`POST /ask`):**

```powershell
# Windows PowerShell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/ask" `
  -ContentType "application/json" `
  -Body '{"question":"House-price model: 70 m2, 5 years old. Price?"}' | ConvertTo-Json -Depth 5
```

```bash
# curl (macOS/Linux)
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "House-price model: 70 m2, 5 years old. Price?"}'
```

```powershell
# curl.exe in Windows PowerShell (single-escaped quotes)
curl.exe -s -X POST "http://127.0.0.1:8000/ask" -H "Content-Type: application/json" -d "{\"question\":\"Loan tree: income above 40k, debt ratio 0.5. Approve?\"}"
```

Public `POST /ask` HTTP `200` responses always contain strictly two keys (`answer` and `sources`), where `page` is the PDF viewer page `1..48`, `type` is `"text" | "table" | "figure" | "formula"`, and `label` is empty `""` for `text`/`formula`. Unsupported book questions return HTTP `200` with `{"answer": "I could not find that information in the supplied book.", "sources": []}`.

### Web UI (Unified `:8000` or Standalone `:3000`)

The ChatGPT-style Web UI lives in [frontend/](frontend/) as a separate zero-build directory. `src/api.py` serves it directly on the same origin (`GET /`, `/styles.css`, `/app.js`) when launched at **http://127.0.0.1:8000**, and also enables `CORSMiddleware` (defaulting to ports `3000` and `5173`, overridable via `CORS_ORIGINS`) if you prefer serving `frontend/` standalone on **http://127.0.0.1:3000**:

```powershell
# Unified single-link launch (recommended): open http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# Concurrent Node.js launcher (starts both :8000 and standalone :3000, zero external npm packages)
npm run dev
# Or run standalone frontend only on :3000:
npm run dev:frontend          # or: .\.venv\Scripts\python.exe -m http.server 3000 --directory frontend
```

The workspace provides a dark-mode-default ChatGPT-style interface with a collapsible multi-thread sidebar (`localStorage`), centered chat with preset question cards, inline table/figure previews, a slide-over `Sources` drawer (`/assets/` PDF crops + zoom lightbox), Light/Dark toggle, and raw `API JSON` inspection. (Set `window.LIPIQO_API_BASE` in the browser console if pointing at a non-default backend URL.)

---

## Rebuild Pipeline & Verification Commands (Optional)

All extraction, chunking, indexing, retrieval benchmarking, CLI queries, and tests run from the repository root:

```powershell
# Rebuild extraction, chunks, and indices from data/Machine_Learning_Essentials.pdf
.\.venv\Scripts\python.exe -m src.extract
.\.venv\Scripts\python.exe -m src.chunk
.\.venv\Scripts\python.exe -m src.index
.\.venv\Scripts\python.exe -m src.benchmark

# Verify environment and run all 76 automated tests (extraction, chunking, retrieval, answering, FastAPI contract, Web UI & dev launchers)
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Single CLI question & offline/live evaluation
.\.venv\Scripts\python.exe -m src.answer --question "Which algorithms are slow to scale to big data?"
.\.venv\Scripts\python.exe -m src.eval_stage4            # Offline evidence + Python calc check
.\.venv\Scripts\python.exe -m src.eval_stage4 --live     # Full end-to-end eval against configured .env provider
```

Only `data/Machine_Learning_Essentials.pdf` is indexed as source truth. Keep the original PDF untouched because layout extraction validates its SHA-256 (`0ad5b52fa4b2788ce6e1d288882eab3b000ba5b307be7e7d0881de3834ab954e`). Open `output/review.html` locally to compare PDF crops with extracted records.

---

## Main Design Choices

- **Tables (`15` tables, `71` data rows):** Extracted using measured column/row coordinates (`src/layout.py`) rather than generic table heuristics that missed 6 tables (including `Table A.1.1` on p. 47). Kept row-aligned and **indivisible** as single chunks (`src/chunk.py`) so side-by-side comparisons stay intact.
- **Figures without a runtime vision API (`18` figures):** Textbook figures are vector drawings rather than embedded images. During ingestion, `src/extract.py` renders 2x PNG crops (`output/assets/*.png`) for `output/review.html`, pairs each figure with saved text descriptions in `src/layout.py`, and programmatically reconstructs all 4 branch paths of `Figure 7.1.1` (`tree_paths()`) into structured `paths` metadata. Runtime `/ask` calls therefore require no multimodal vision model.
- **Chunking & Embeddings (`166` chunks, `0` truncated):** Ordinary narrative prose is grouped up to ~200 words (`0` overlap) within `(page, section, subtype)`, while tables, figures, equations, and worked examples stay indivisible (`100%` ID and character coverage). Replaced `all-MiniLM-L6-v2` (`max_seq_length=256`, which silently truncated `9.2` and `Table A.1.1`) with `BAAI/bge-small-en-v1.5` (`max_seq_length=512`, 384-dim FAISS `IndexFlatIP`, `0` truncated chunks) fused via RRF (`k=60`) with technical `BM25Okapi` (`hybrid_metadata`: `Hit@1 = 0.857`, `Hit@3 = 1.000`).
- **Deterministic Maths in Python (`src/calculate.py`):** Numeric calculations and `Figure 7.1.1` decision-tree traversal run in allowlisted Python helpers (zero `eval`/`exec`, strict zero-denominator and domain checks). Extracted metadata provides exact coefficients (e.g., page 16 fitted house-price model distinct from `Table 1.2.1` and `Figure 3.2.1`), `build_grounded_prompts()` requires showing formula/substitution/intermediate steps/units, and post-generation verification rejects numerical contradictions (`$17,950` vs `$179,500`) or negated loan decisions.
- **LLM Provider Options (`src/llm.py`):** Configurable via `.env` or environment variables with bounded HTTP 429 retry/backoff (`openai_compatible` for Groq/OpenAI/local Ollama `/v1`, plus `gemini`). API keys are redacted from all HTTP error responses and logs.

---

## What Does Not Work Well Yet

1. **Edition-locked layout profile (`src/layout.py`):** Table row/column bounds and figure crops are verified against the exact SHA-256 of the supplied 48-page PDF (`0ad5b52fa4b2788ce6e1d288882eab3b000ba5b307be7e7d0881de3834ab954e`); a different edition would fail SHA validation rather than guessing coordinates. Also, PDF text extraction leaves `m2`/`R2` as plain ASCII characters and drops standalone chapter numbers on pages `5, 10, 20, 24, 38` (retaining chapter titles).
2. **`s4_calc_05` parenthetical precision scoring quirk (`src/calculate.py`):** When the live LLM writes rounded outer percentages followed by exact decimals in parentheses (`"about 66%, 24%, and 10% (more precisely 0.659, 0.242, 0.099)"`), `_score_softmax_list()` verifies consistency with the parenthetical vector and scores `[0.66, 0.24, 0.1]` from the outer clause, failing `0.002` tolerance on `0.24` vs `0.242433` (`stage4_live_20261209_190356.json`).
3. **Free-tier Groq TPM throttling:** Sequential live bursts (25 calls) can hit Groq tokens-per-minute limits (observed `18/25` HTTP 429 failures on `openai/gpt-oss-20b` at 8,000 TPM before `_post_with_429_retry()` backoff was added). Heavy traffic on low-TPM free keys can still exceed retry budgets.
4. **Qualitative keyword-evaluation brittleness (`src/eval_stage4.py`):** Strict literal substring checks scored `8/15` on `text`/`table`/`figure` even when all `15/15` live answers were judged factually accurate on manual inspection—caused by valid paraphrases and LLM output of Unicode non-breaking hyphens (`U+2011`, e.g., `Q‑learning`, `degree‑1`) instead of ASCII hyphens.
5. **Windows Application Control dependency pins on Python 3.14:** Newer wheels (`transformers>=5.0`, `faiss-cpu>=1.13.2`, `uvicorn[standard]`) load blocked native extensions on this host, so versions are pinned tightly in [requirements.txt](requirements.txt).


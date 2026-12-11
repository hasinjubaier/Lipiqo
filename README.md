# Lipiqo — Grounded PDF Question-Answering System

![Python](https://img.shields.io/badge/Python-3.12%2B%20%7C%203.14-3776AB?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.166.0-009688?style=flat-square)
![Retrieval](https://img.shields.io/badge/Search-FAISS%20%2B%20BM25%20RRF-4B5563?style=flat-square)
![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--small--en--v1.5-2563EB?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-76%2F76%20passing-16A34A?style=flat-square)

Lipiqo is a strictly grounded Python and FastAPI question-answering system built for the 48-page *Machine Learning Essentials* textbook (`data/Machine_Learning_Essentials.pdf`). It solves the four failure modes common in naive PDF RAG pipelines—flattened multi-column tables, invisible vector-drawn figures, LLM arithmetic mistakes, and hallucinated answers—by combining layout-anchored extraction, zero-truncation hybrid retrieval, deterministic Python calculation helpers, and post-generation claim verification.

[Quickstart](#quickstart) · [Architecture](#system-architecture) · [API Contract](#api-contract) · [Engineering Decisions](#engineering-decisions) · [Evaluation Results](#evaluation-results) · [Web UI](#bonus-web-ui) · [Limitations](#what-does-not-work-well-yet) · Supporting Docs: [ARCHITECTURE.md](ARCHITECTURE.md) · [TEST_REPORT.md](TEST_REPORT.md) · [AI_USAGE.md](AI_USAGE.md)

---

## Key Capabilities and Verified Highlights

| Capability | Implementation | Verified Result |
| --- | --- | --- |
| **Structured Table Extraction** | Coordinate-anchored PyMuPDF parser (`src/layout.py`, `src/extract.py`) with indivisible table chunks | **15 tables / 71 rows** extracted intact, including `Table A.1.1` (p. 47) |
| **Vector-Drawn Figures** | 2x PNG crops (`output/assets/`) paired with saved descriptions (`src/layout.py`) + vector path reconstruction (`Figure 7.1.1`) | **18 figures** searchable and inspectable with **zero runtime vision API calls** |
| **Zero-Truncation Hybrid Search** | `BAAI/bge-small-en-v1.5` (512 tokens, FAISS `IndexFlatIP`) + technical `BM25Okapi` via RRF (`k=60`) and metadata boosts | **Hit@3 = 1.000**, **MRR = 0.929**, **19.13 ms/query** across 28 questions; **0/166** truncated chunks |
| **Deterministic Python Maths** | **11 allowlisted helpers** (`src/calculate.py`, zero `eval`/`exec`) + prompt step enforcement + post-generation numerical/polarity checks | **5/5** offline calc accuracy; rejects unit contradictions (`$17,950` vs `$179,500`) and negated decisions |
| **Grounded Citations & Refusals** | Strict PDF viewer pages `1–48` (`+4` printed offset handled) built in Python from validated chunks; out-of-book topics return `sources: []` | Live eval: **20/20** evidence support, **25/25** citation accuracy, **5/5** refusals (`0` errors) |
| **Bonus Single-Link Web UI** | Zero-build ChatGPT-style interface in [frontend/](frontend/) served directly by FastAPI on `:8000` (or standalone `:3000` via CORS) | Light/Dark themes, local thread history, zoomable table/figure previews, latency & raw JSON drawer |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Ingestion and Indexing"]
        direction TB
        PDF["Machine_Learning_Essentials.pdf<br/>48 pages, SHA-256 verified"]
        PDF --> EXT["Layout-Anchored Extraction<br/>src/extract.py + src/layout.py<br/>359 records, 33 PNG crops"]
        EXT --> CHK["Indivisible Chunking<br/>src/chunk.py<br/>166 chunks, 100% char coverage"]
        CHK --> IDX["Hybrid Index Builder<br/>src/index.py<br/>bge-small-en-v1.5 FAISS + BM25"]
        IDX --> ART["Persisted Artifacts<br/>output/ chunks, faiss, bm25, assets"]
    end

    subgraph Online["Online Query Service and Verification"]
        direction TB
        UI["ChatGPT-Style Web UI<br/>frontend/ at :8000 or :3000 CORS"]
        CLI["API Clients<br/>POST /ask, GET /health"]
        UI --> API["FastAPI App<br/>src/api.py<br/>Lifespan Retriever Cache"]
        CLI --> API
        API --> RET["Hybrid Retrieval<br/>src/retrieve.py<br/>FAISS + BM25 RRF + Boosts"]
        RET --> SEL["Evidence Selection and Guards<br/>src/answer.py<br/>Top-5 + Links + Disambiguation"]
        SEL --> CALC["Deterministic Python Maths<br/>src/calculate.py<br/>11 Allowlisted Helpers"]
        CALC --> LLM["Bounded JSON LLM<br/>src/llm.py<br/>Groq / OpenAI / Gemini / Ollama"]
        LLM --> VER["Post-Generation Verification<br/>src/answer.py<br/>Citations, Math, Polarity, Claims"]
        VER --> RES["Strict JSON Response<br/>answer + validated sources or refusal"]
    end

    Offline -->|"Lifespan load and /assets/ crops"| Online
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full component breakdown, metadata link rules, and error boundaries.

---

## Quickstart

### Prerequisites
- **Python 3.12+** (verified on **Python 3.14.6** on Windows)
- **Textbook PDF:** Copy `Machine_Learning_Essentials.pdf` into `data/Machine_Learning_Essentials.pdf` (both `data/*.pdf` and generated `output/` files are excluded by [.gitignore](.gitignore) so a fresh clone must build local artifacts once)
- **Optional:** **Node.js** if you want the single-command `npm run dev` launcher

### Fresh-Clone Setup (Windows PowerShell)

```powershell
# 1. Create virtual environment and install pinned dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Create data/ and place the textbook PDF at data/Machine_Learning_Essentials.pdf
New-Item -ItemType Directory -Force data | Out-Null

# 3. Build extraction records, chunks, and FAISS/BM25 indices once into output/
#    (Figure descriptions and Figure 7.1.1 path rules are saved in src/layout.py — no vision API needed)
.\.venv\Scripts\python.exe -m src.extract
.\.venv\Scripts\python.exe -m src.chunk
.\.venv\Scripts\python.exe -m src.index

# 4. Configure your LLM provider (groq, openai, openai_compatible, gemini, or ollama)
Copy-Item .env.example .env
# Edit .env and set LLM_PROVIDER, LLM_MODEL, and LLM_API_KEY (or LLM_BASE_URL for local Ollama)

# 5. Launch the unified FastAPI + Web UI server (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
# Or run both backend (:8000) and standalone frontend (:3000) with Node:
npm run dev
```

<details>
<summary>macOS / Linux bash commands &amp; Python 3.14 Windows wheel note</summary>

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data
# Copy textbook PDF to data/Machine_Learning_Essentials.pdf
.venv/bin/python -m src.extract
.venv/bin/python -m src.chunk
.venv/bin/python -m src.index
cp .env.example .env
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

**Windows Application Control note:** On Python 3.14.6 under Windows Application Control, `transformers>=5.0`, `faiss-cpu>=1.13.2`, and `uvicorn[standard]` load native binaries blocked by host policy. [requirements.txt](requirements.txt) intentionally pins verified wheel versions (`faiss-cpu==1.12.0`, `transformers==4.57.6`, `sentence-transformers==5.7.0`, plain `uvicorn==0.56.0`, `fastapi==0.166.0`, `httpx==0.29.0`).

</details>

Once running:
- **Web UI:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/health`

Only `data/Machine_Learning_Essentials.pdf` is indexed. Open `output/review.html` locally after running `src.extract` to inspect rendered PDF crops side-by-side against extracted records.

---

## API Contract

- **`GET /health`**: Reports readiness without exposing `.env` values or secrets (`{"status": "ok", "index_loaded": true, "chunk_count": 166}`, or `"degraded"` with `index_loaded: false` if indices are missing/stale).
- **`POST /ask`**: Accepts `{"question": "..."}` and returns strictly two top-level keys (`answer` and `sources`). Every item in `sources` has `{section, page, type, label}` where `page` is the PDF viewer page `1..48`, `type` is `"text" | "table" | "figure" | "formula"`, and `label` is `""` for `text`/`formula` and non-empty for `table`/`figure`.

### Request Examples

```powershell
# PowerShell: Health check
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"

# PowerShell: Supported calculation query
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/ask" `
  -ContentType "application/json" `
  -Body '{"question":"House-price model: 70 m2, 5 years old. Price?"}' | ConvertTo-Json -Depth 5
```

```bash
# macOS / Linux (curl)
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "House-price model: 70 m2, 5 years old. Price?"}'
```

### Verified JSON Responses

**Supported Calculation Response (`HTTP 200`):**
```json
{
  "answer": "Using the model from the textbook, the predicted price is calculated as follows: predicted_price_k = intercept + weight_area * area_m2 + weight_age * age_years = 40 + 2.1*70 + (-1.5)*5 = 40 + 147 - 7.5 = 179.5 thousand dollars. Converting to dollars: 179.5 * 1000 = 179,500 dollars. Therefore, the predicted price for a 70 m², 5‑year‑old house is $179,500.",
  "sources": [
    {
      "section": "3.2 Fitting by Least Squares",
      "page": 16,
      "type": "formula",
      "label": ""
    }
  ]
}
```

**Out-of-Book Refusal Response (`HTTP 200`):**
```json
{
  "answer": "I could not find that information in the supplied book.",
  "sources": []
}
```

### HTTP Status & Error Mapping

`src/api.py` runs `_sanitize_detail()` on all error messages so API keys, token prefixes, and local host paths never leak.

| HTTP Status | Trigger |
| --- | --- |
| `200` | Verified grounded answer or out-of-book refusal (`"sources": []`) |
| `400` | `InvalidQuestionError` (empty/whitespace, control characters, >2000 chars, invalid calc domain/zero denominator) |
| `422` | Pydantic schema mismatch (missing `"question"` key or non-string field) |
| `502` | `ProviderError`, `MalformedModelOutputError`, or `GroundingVerificationError` |
| `503` | `IndexUnavailableError` or `ConfigurationError` |
| `504` | `ProviderTimeoutError` |

---

## Engineering Decisions

| Problem / Challenge | Design Choice Made | Why (Measured Trade-Off) |
| --- | --- | --- |
| **Multi-column tables flattened** | Measured PDF coordinates in `src/layout.py` + structured rows (`15` tables, `71` rows) | Default `pdfplumber` table detection missed 6 tables (including `Table A.1.1` on p. 47). Explicit bounds trade multi-edition generality for 100% cell accuracy on the target textbook. |
| **Vector-drawn figures invisible to text extractors** | Render 2x PNG crops (`output/assets/`) + saved descriptions in `src/layout.py` + code-reconstructed `Figure 7.1.1` branches (`tree_paths()`) | Makes all 18 figures searchable offline and inspectable in the UI with zero runtime vision API calls, latency, or external PDF uploads. |
| **Naive fixed-window chunking splits tables & formulas** | Indivisible chunks for tables, figures, equations, and examples; ~200-word prose grouping (`0` overlap) within `(page, section, subtype)` | Prevents row/column splits (e.g., 250-word `Table A.1.1`) and multi-page section drift; achieves `100%` ID and `85,975 / 85,975` character coverage across 166 deterministic chunks. |
| **Embedding truncation drops table tail rows** | Replaced `all-MiniLM-L6-v2` (256 tokens) with `BAAI/bge-small-en-v1.5` (512 tokens) + technical `BM25Okapi` via RRF (`k=60`) + metadata boosts | Probing `all-MiniLM-L6-v2` showed silent truncation on `9.2` (280 tokens) and `Table A.1.1` (289 tokens, `tail_l2_diff = 0.0`). Switching yielded `0/166` truncated chunks and boosted `Hit@1` to `0.857`. |
| **LLMs miscalculate & accept false premises** | `11` allowlisted Python math/tree helpers in `src/calculate.py` + forced step-by-step prompt + post-generation polarity/unit/`Table 3.5.1` checks | Eliminates decimal/scaling errors (`$179,500` vs `$17,950`), validates affirmative vs negated loan clauses, and blocks wrong claims even when valid citations are returned. |
| **Book page vs PDF page ambiguity (`+4` offset)** | Strict PDF viewer page numbers `1–48` enforced in extraction, chunking, retrieval integrity, and Pydantic (`StrictInt` `1..48`) | Cover and front matter occupy PDF pages `1–4`, shifting printed page 1 to PDF page 5. Explicit `1..48` enforcement eliminates off-by-four citation bugs. |
| **Configurable LLM provider & rate-limit retry** | `src/llm.py` supports `groq`, `openai`, `openai_compatible`, `gemini`, and local `ollama` via `.env` with `_post_with_429_retry()` | Keeps keys outside the repo; live evaluation ran against **Groq**, while local Ollama allows zero-key offline serving. |

---

## Evaluation Results

Full per-question breakdowns, live Mr. X benchmark transcripts, and failure root-cause analyses live in [TEST_REPORT.md](TEST_REPORT.md).

### Retrieval Benchmark (28 Questions — `output/retrieval_benchmark.json`)

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Mean Latency | Citation Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` (BM25) | 0.7143 | 0.8929 | 1.0000 | 0.8167 | 0.80 ms/q | 0 |
| `semantic` (FAISS) | 0.7857 | 0.9643 | 0.9643 | 0.8810 | 20.10 ms/q | 0 |
| `hybrid_rrf` | 0.7857 | 1.0000 | 1.0000 | 0.8810 | 20.03 ms/q | 0 |
| **`hybrid_metadata`** | **0.8571** | **1.0000** | **1.0000** | **0.9286** | **19.13 ms/q** | **0** |

### Live End-to-End Evaluation (25 Questions across 5 Categories — `output/stage4_live_20261209_190356.json`)

| Metric | Automated Score | Rate | Notes |
| --- | ---: | ---: | --- |
| Offline Evidence Selection Recall | **20 / 20** | 100.0% | Zero retrieval misses across all answerable queries |
| Offline Python Calculation Accuracy | **5 / 5** | 100.0% | Exact within fixture tolerances |
| Live Evidence Support | **20 / 20** | 100.0% | Every answer grounded in supporting pages |
| Live Citation Accuracy (All 25) | **25 / 25** | 100.0% | Validated `section`, `page`, `type`, `label`, and empty `[]` on refusals |
| Live Appropriate Refusals | **5 / 5** | 100.0% | Exact `I could not find that information in the supplied book.` |
| Live Calculation Correctness | **4 / 5** | 80.0% | `s4_calc_01..04` pass; `s4_calc_05` hit reversed parenthetical rounding quirk |
| Live Qualitative Keyword Match (Strict) | **8 / 15** | 53.3% | Literal ASCII substring checks undercounted valid paraphrases & `U+2011` hyphens |
| Overall Automated `answer_correctness` | **17 / 25** | 68.0% | Strict unadjusted automated pass count (`0` runtime/schema errors) |

> **Manual qualitative audit note:** Automated scoring is reported unadjusted above (`17/25`). Separate human inspection of all `15` qualitative live outputs confirmed **15/15** were factually accurate—the 7 automated misses came from LLM Unicode non-breaking hyphens (`U+2011`, e.g., `Q‑learning`, `degree‑1`) on `3` items and accurate paraphrases on `4` items.

### Running Tests and Benchmarks

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v    # 76/76 passing tests
.\.venv\Scripts\python.exe -m src.benchmark                    # 28-question retrieval ablation
.\.venv\Scripts\python.exe -m src.eval_stage4                  # Offline evidence + Python calc verification
.\.venv\Scripts\python.exe -m src.eval_stage4 --live           # End-to-end eval via configured .env provider
.\.venv\Scripts\python.exe -m src.answer --question "Which algorithms are slow to scale to big data?"
```

---

## Bonus Web UI

The zero-build UI in [frontend/](frontend/) requires no bundler or external npm dependencies. It launches on the same origin (`http://127.0.0.1:8000/`) when starting FastAPI, or runs standalone on `http://127.0.0.1:3000` (`npm run dev` or `npm run dev:frontend`) backed by `CORSMiddleware`:

- **Workspace & History:** Dark-mode-default layout with light toggle, 5 one-click benchmark starter prompts, and collapsible multi-thread history persisted in `localStorage` (up to 25 threads).
- **Visual Crop Inspector:** Clickable inline previews and a slide-over `Sources` drawer rendering matching `/assets/` table/figure PNG crops with an Esc-closeable zoom lightbox.
- **XSS-Safe Formatting:** Strict entity escaping for user prompts and model text while preserving step-by-step calculation line spacing.
- **Diagnostics for Reviewers:** Live `/health` status pill, per-query latency badge (`ms`), and a collapsible raw `API JSON` inspector with one-click copy.

---

## Project Structure

```text
Lipiqo/
├── src/
│   ├── api.py              # FastAPI service, /ask, /health, /assets/, CORS, error redaction
│   ├── answer.py           # Evidence selection, prompts, claim & calculation verification
│   ├── calculate.py        # 11 allowlisted deterministic math and decision-tree helpers
│   ├── llm.py              # Groq, OpenAI, Gemini, Ollama JSON clients & 429 retry
│   ├── retrieve.py         # Hybrid RRF + metadata retrieval and citation integrity check
│   ├── index.py            # bge-small-en-v1.5 FAISS + technical BM25 index builder
│   ├── chunk.py            # Deterministic indivisible & ~200-word prose chunker
│   ├── extract.py          # PyMuPDF text/table/asset extractor & Figure 7.1.1 tree_paths()
│   ├── layout.py           # Verified PDF bounds, table headers, and saved figure notes
│   ├── review.py           # Local output/review.html visual inspection generator
│   ├── benchmark.py        # 28-question retrieval ablation runner
│   └── eval_stage4.py      # Offline and live 25-question grounded evaluation harness
├── frontend/
│   ├── index.html          # Semantic split-pane ChatGPT-style UI markup
│   ├── styles.css          # Dark/light CSS design system & responsive drawer styles
│   ├── app.js              # XSS-safe state, /ask integration, crops & lightbox logic
│   ├── dev-server.mjs      # Zero-dependency Node static dev server (:3000)
│   └── package.json        # Standalone frontend dev script definition
├── tests/
│   ├── test_extraction.py  # 17 PDF layout, table, tree path & asset checks
│   ├── test_chunking.py    # 10 indivisibility, coverage & reproducibility tests
│   ├── test_retrieval.py   # 8 RRF, tokenization, truncation & benchmark tests
│   ├── test_answering.py   # 22 math, verification, provider & scoring tests
│   ├── test_api.py         # 19 FastAPI contract, CORS, UI & launcher tests
│   └── fixtures/           # 28 retrieval + 25 evaluation benchmark question sets
├── scripts/dev.mjs         # Concurrent Node launcher for backend (:8000) + UI (:3000)
├── ARCHITECTURE.md         # End-to-end offline & online pipeline design documentation
├── TEST_REPORT.md          # Full 25-question live eval, Mr. X runs & 4 failure analyses
├── AI_USAGE.md             # Transparent disclosure of AI tools, choices & caught bugs
├── requirements.txt        # Pinned Python dependencies (Windows App Control safe)
├── package.json            # Root npm run dev scripts (zero external dependencies)
├── .env.example            # Provider environment variable template
└── .gitignore              # Excludes .env, .venv/, data/*.pdf, and output/
```

---

## What Does Not Work Well Yet

1. **Edition-locked layout profile (`src/layout.py`):** Extraction validates the exact SHA-256 of the supplied textbook (`0ad5b52f...`) rather than guessing table bounds on altered editions, leaves `m2`/`R2` as ASCII, and omits standalone chapter numbers on pages `5, 10, 20, 24, 38` (retaining chapter titles).
   *Scaling to arbitrary multi-PDF libraries:* Replace static bounds with an async ingestion worker running layout/OCR detection (`Docling`/table transformers), VLM figure captioning at ingest time, and document-ID metadata filtering inside the vector store.
2. **Softmax reversed parenthetical precision quirk (`src/calculate.py`):** On `s4_calc_05`, when the LLM leads with rounded percentages before exact decimals (`"about 66%, 24%, and 10% (more precisely 0.659, 0.242, 0.099)"`), `_score_softmax_list()` scores the outer coarse vector `[0.66, 0.24, 0.1]`, missing `0.002` tolerance on `0.24` vs `0.242433`.
3. **Free-tier Groq TPM throttling:** Rapid 25-call bursts against 8,000 TPM free keys initially failed `18/25` requests with HTTP 429 before bounded retry/backoff (`_post_with_429_retry()`) was added; sustained burst traffic on low-TPM keys can still exhaust retry budgets.
4. **Qualitative keyword-evaluation brittleness (`src/eval_stage4.py`):** Case-insensitive substring matching (`8/15` automated) penalizes accurate paraphrases and Unicode non-breaking hyphens (`U+2011`), requiring manual or rubric-based review for prose answers.
5. **Windows Application Control wheel pins on Python 3.14:** Newer native wheels (`transformers>=5.0`, `faiss-cpu>=1.13.2`, `uvicorn[standard]`) fail host binary policy checks here, requiring the strict pins in [requirements.txt](requirements.txt).

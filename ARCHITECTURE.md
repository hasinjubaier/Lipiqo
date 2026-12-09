# Architecture — NidusLab Grounded PDF Chatbot

The system is split into two distinct pipelines so expensive PDF parsing, figure crop inspection, chunk validation, and index construction happen once offline, while online `POST /ask` requests run deterministically over persisted artifacts with a lifespan-cached retriever, allowlisted Python calculations, and strict post-generation citation and claim verification.

---

## End-to-End Pipeline Diagram (ASCII)

```text
OFFLINE INGESTION & INDEXING
==============================
[data/Machine_Learning_Essentials.pdf (48 pages, SHA-256 verified)]
   |
   v  src/extract.py + src/layout.py + src/review.py
[output/records.json: 359 records (pp. 5-48, sorted by visual bbox)]
  + output/pages.json (48 pages, inspection only)
  + output/assets/*.png (33 crops: 15 tables, 18 figures) + output/review.html
  + saved figure descriptions (src/layout.py) & Figure 7.1.1 tree paths
   |
   v  src/chunk.py (deterministic validation, 0-overlap ~200w prose)
[output/chunks.jsonl: 166 chunks (100% ID/text coverage)] + output/chunking_report.json
  (tables, figures, equations, worked examples kept indivisible)
   |
   v  src/index.py (BAAI/bge-small-en-v1.5 384-dim + technical BM25)
[output/faiss.index (255,021 B)] + [output/bm25_corpus.json (2,349 terms)]
  + output/index_meta.json (SHA-256 guard) + output/index_report.json
   |
   |  (loaded ONCE at FastAPI lifespan startup -> app.state.retriever)
   v
ONLINE SERVING QUERY PIPELINE (Unified/Standalone Frontend & FastAPI)
=======================================================================
Browser -> http://127.0.0.1:8000 (same-origin GET /, /styles.css, /app.js -> frontend/)
       or  http://127.0.0.1:3000 (standalone frontend/ --[CORS]--> :8000 API)
   |
   v  src/api.py (POST /ask, GET /health, /assets/, conditional frontend/ routes)
   |
   +--> Pydantic AskRequest / validate_question() ---> [HTTP 422 / HTTP 400]
   |
   +--> Missing/stale index or .env config ----------> [HTTP 503]
   |
   v  src/retrieve.py (hybrid_metadata: dense FAISS + BM25 RRF k=60 + boosts)
[Top-3 -> Top-5 expansion + continuation/neighbor links + distractor guards]
   |  select_evidence() (p.16 fitted model != Table 1.2.1 / Fig. 3.2.1)
   v
[src/calculate.py: allowlisted Python math & decision paths, zero eval/exec]
   |  Invalid domain / zero denominator -------------> [HTTP 400]
   v
[src/llm.py: Groq / OpenAI-compatible / Gemini / Ollama JSON + 429 retry]
   |  Timeout / Provider HTTP / Malformed JSON ------> [HTTP 504 / HTTP 502]
   v
[src/answer.py: Python citation builder + Table 3.5.1 / math / polarity checks]
   |  Citation, claim, or arithmetic mismatch -------> [HTTP 502]
   v
[HTTP 200 JSON]: {"answer": "...", "sources": [{"section", "page", "type", "label"}]}
             or  {"answer": "I could not find that information in the supplied book.", "sources": []}
```

---

## Pipeline Stages

### 1. Offline Ingestion (`src/extract.py`, `src/chunk.py`, `src/index.py`)
1. **Layout-Anchored Extraction (`src/extract.py`, `src/layout.py`, `src/review.py`):**
   - Verifies the exact SHA-256 fingerprint of `data/Machine_Learning_Essentials.pdf` (`0ad5b52fa4b2788ce6e1d288882eab3b000ba5b307be7e7d0881de3834ab954e`), writes all 48 raw pages to `output/pages.json` (used strictly for inspection/validation), skips front matter (PDF pages 1–4), and extracts **359** structured records across PDF pages 5–48 sorted top-to-bottom by visual `(bbox[1], bbox[0])` reading order (`output/records.json`).
   - Captures **15** tables (`71` structured rows + headers), **18** figures with 2x-rendered PNG crops in `output/assets/` (paired with descriptions in `src/layout.py` and reconstructed vector edges `paths` for `Figure 7.1.1`), **4** numbered display equations, and **10** worked examples (including parsed numeric coefficients `{"intercept": 40.0, "area_m2": 2.1, "age_years": -1.5}` and `"thousands of dollars"` unit metadata for PDF page 16).
2. **Deterministic Validation & Chunking (`src/chunk.py`):**
   - Consumes `output/records.json` exclusively (never mixing in `pages.json`, documentation, or test fixtures).
   - Packs narrative prose within `(page, section, subtype)` up to ~200 words with `0` overlap while protecting decimals (`0.50.`), abbreviations (`e.g.`), and equation IDs (`(3.1.1)`) during sentence splits.
   - Keeps every table, figure, equation, and worked example indivisible in one primary chunk, yielding **166** chunks (`128` text [`100` prose, `10` chapter summaries, `9` exercises, `9` worked examples], `15` tables, `18` figures, `5` formulas [`4` numbered equations + `1` worked-example model]) with `1.0` ID and character coverage (`85,975 / 85,975` chars) and byte-identical SHA-256 reproducibility across runs.
3. **Embeddings & Hybrid Index (`src/index.py`, `src/retrieve.py`, `src/benchmark.py`):**
   - Encodes all 166 chunks with `BAAI/bge-small-en-v1.5` (384-dim, L2-normalized, `max_seq_length = 512`, `0` truncated chunks) into an exact inner-product FAISS index (`output/faiss.index`, `255,021` bytes) alongside a technical `BM25Okapi` index (`output/bm25_corpus.json`, `2,349` unique terms) and SHA-256 index integrity guard (`output/index_meta.json`).

### 2. Online Serving, Verification & Error Handling (`frontend/`, `src/api.py`, `src/answer.py`, `src/calculate.py`, `src/llm.py`)
**Unified & Standalone UI/API boundary:** `frontend/` lives as a separate top-level zero-build directory outside `src/`. For single-link launch at `http://127.0.0.1:8000`, `src/api.py` conditionally registers same-origin routes (`GET /`, `/styles.css`, `/app.js`) when `frontend/` exists (and boots cleanly as API-only if `frontend/` is absent), while `frontend/app.js` uses relative `API_BASE_URL = ""` on port `8000`. `CORSMiddleware` also remains active so `frontend/` can be served standalone on port `3000` or `5173` (with `API_BASE_URL` automatically targeting `http://127.0.0.1:8000`).
1. **FastAPI Lifecycle (`src/api.py`):** Loads `HybridRetriever` once during `lifespan` startup onto `app.state`. If index files are missing or stale at startup, `/health` reports `{"status": "degraded", "index_loaded": false, "chunk_count": 0}` without crashing and `POST /ask` returns HTTP `503`. Incoming questions are validated before retrieval/LLM dependencies (`InvalidQuestionError` -> HTTP `400`; schema errors -> HTTP `422`).
2. **Hybrid Retrieval & Evidence Selection (`src/retrieve.py`, `src/answer.py`):** `hybrid_metadata` fuses dense FAISS and technical BM25 rankings via Reciprocal Rank Fusion (`k = 60`), applies bounded boosts for explicit `Table X.Y.Z` / `Figure X.Y.Z` / `Equation X.Y.Z` / section-number references, and mildly downweights exercises (`× 0.85`) and chapter summaries (`× 0.94`). `select_evidence()` expands from top-3 to top-5 and follows verified continuation/neighbor links on demand while keeping distractors isolated (e.g., PDF 16 fitted house-price model vs `Table 1.2.1` vs `Figure 3.2.1`, Section `5.1` leakage vs `6.1` scaling).
3. **Python Math & Bounded LLM Grounding (`src/calculate.py`, `src/answer.py`, `src/llm.py`):** Relevant quantitative or tree queries trigger allowlisted Python functions (`calculate_house_price`, `evaluate_decision_tree`, `calculate_bayes_posterior`, `calculate_sigmoid`, `calculate_gradient_descent_step`, `calculate_confusion_metrics`, `calculate_softmax`, `calculate_linear_model`, `calculate_mlp_parameters`, `calculate_credit_odds_multiplier`, `calculate_prediction_residual`) with zero `eval`/`exec`. `build_grounded_prompts()` wraps question and evidence as untrusted XML tags and instructs the LLM to show step-by-step calculation working alongside exact `<python_calculation>` numbers.
4. **Post-Generation Grounding Verification:** `answer_question()` constructs `sources` strictly in Python from validated chunk metadata, rejects unverified chunk IDs or table/claim contradictions (`Table 3.5.1` Ridge/Lasso claims), checks clause-level loan decision polarity and converted house-price currency/units, and sanitizes all error details (`_sanitize_detail`) so API keys and host paths never leak.

---

## Key Design Rationales

- **Indivisible Structured Elements & ~200-Word Prose Packing:** Tables, figures, equations, and worked examples are never split across chunks. For example, splitting `Table A.1.1` (250 words / 289 WordPiece tokens) or `Figure 7.1.1` would separate row headers, column values, or tree branches and cause hallucinated comparisons or broken decisions. Ordinary prose is packed up to ~200 words with `0` overlap without crossing `(page, section, subtype)` boundaries so citations never span multiple pages or sections.
- **Switching from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5`:** Tokenizer probing showed `sentence-transformers/all-MiniLM-L6-v2` (`max_seq_length = 256`) silently truncated 2 chunks: `9.2 Gaussian Mixture Models` (280 tokens) and `Table A.1.1` (289 tokens, losing `Kernel SVM | Scales to big data = slow` and the `Neural network` row with tail-perturbation `L2_diff = 0.0`). Switching to `BAAI/bge-small-en-v1.5` (`max_seq_length = 512`) eliminated truncation (`0/166` truncated chunks, `tail_l2_diff = 0.10416395`, `Hit@1 = 0.857`, `Hit@3 = 1.000`).
- **Searchable Vector-Drawn Figures Without Runtime Vision Calls:** The textbook's 18 figures are drawn as vector paths in the PDF rather than embedded image files. During extraction, 2x PNG crops (`output/assets/*.png`) were rendered for human review in `output/review.html` and paired with figure descriptions in `src/layout.py`; additionally, `tree_paths()` in `src/extract.py` programmatically reconstructs all 4 decision paths of `Figure 7.1.1` from PyMuPDF line segments and edge labels so runtime `/ask` calls need no vision API.
- **Deterministic Math in Python (Not in the LLM):** LLMs frequently mis-multiply decimals, drop thousand-dollar scaling (`$179,500` vs `$17,950`), or mis-traverse multi-step trees (`income > 40k`, `debt ratio = 0.45` vs `0.50`, `income == 40k` -> guarantor). Computing exact results in `src/calculate.py` and verifying every LLM claim back against Python intermediate/final values prevents silent arithmetic errors while enforcing step-by-step explanations.
- **Strict Separation of PDF Page Numbers (`1–48`) vs Printed Page Numbers (`+4` offset):** PDF pages `1–4` are the cover, Roman-numeral front matter (`ii`–`iii`), and table of contents, so printed page `1` starts on PDF page `5` (`PDF page = printed page + 4`). The NidusLab API contract requires `page` in `1..48` (the PDF viewer page), which is validated across extraction, chunking (`MIN_PAGE = 1`, `MAX_PAGE = 48`), retrieval citation integrity checks, and the FastAPI Pydantic schema (`SourceItem.page: StrictInt`).


# Machine Learning Essentials | NidusLab internship project

This repository implements **Stage 1 (extraction and verification)**, **Stage 2 (deterministic validation and chunking)**, **Stage 3 (embedding, persistent FAISS/BM25 indexing, hybrid RRF + metadata-aware retrieval, and benchmarking)**, and **Stage 4 (evidence selection, allowlisted Python calculations, configurable LLM grounding, and citation verification)** for `data/Machine_Learning_Essentials.pdf` (48 pages). Open `output/review.html` directly to compare source PDF crops with extracted table cells, figure descriptions, equations, and worked examples. Stages 1–3 and Stage 4 offline verification run locally without API keys; Stage 4 generation supports any configured OpenAI-compatible or Gemini endpoint or local Ollama server.

> **Environment note:** The starter README targeted CPython 3.12 with `PyMuPDF==1.26.6`. On this local machine Python 3.12 was not installed, so verification ran in `.venv` using **CPython 3.14.6**. Under Windows Application Control on this host, `transformers>=5.0` triggers a blocked `kernels._rust.pyd` binary and `faiss-cpu>=1.13.2` triggers a blocked `_swigfaiss.pyd` binary. `requirements.txt` pins the verified compatible versions (`faiss-cpu==1.12.0`, `sentence-transformers==5.7.0`, `transformers==4.57.6`, `rank-bm25==0.2.2`, `PyMuPDF==1.26.6`, `numpy>=1.26`), which install and pass cleanly on Python 3.14.6.

## Reproduce (Windows PowerShell)

Run all commands from the `NidusLab` project root using the virtual environment interpreter:

```powershell
# Use py -3.12 -m venv .venv when Python 3.12 is installed; otherwise use python -m venv .venv
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.extract
.\.venv\Scripts\python.exe -m src.chunk
.\.venv\Scripts\python.exe -m src.index
.\.venv\Scripts\python.exe -m src.benchmark
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Sample retrieval CLI query:

```powershell
.\.venv\Scripts\python.exe -m src.retrieve --query "Which algorithms are slow to scale to big data?" --mode hybrid_metadata --top-k 3
```

### Stage 4 Answer CLI & Evaluation (requires LLM configuration for generation)

Copy `.env.example` to `.env` (gitignored) or export variables in PowerShell:

```powershell
# Example A: OpenAI-compatible / Groq API
$env:LLM_PROVIDER="groq"          # or openai / openai_compatible
$env:LLM_MODEL="llama-3.3-70b-versatile"
$env:LLM_API_KEY="<your-key>"

# Example B: Google Gemini REST API
$env:LLM_PROVIDER="gemini"
$env:LLM_MODEL="gemini-2.5-flash"
$env:LLM_API_KEY="<your-key>"

# Example C: Local Ollama (no API key needed)
$env:LLM_PROVIDER="ollama"
$env:LLM_MODEL="qwen2.5:7b-instruct"
$env:LLM_BASE_URL="http://localhost:11434/v1"

.\.venv\Scripts\python.exe -m src.answer --question "Using the fitted house-price model, predict the price of a 70 m2 house that is 5 years old."
.\.venv\Scripts\python.exe -m src.eval_stage4            # Offline evidence + Python calc check
.\.venv\Scripts\python.exe -m src.eval_stage4 --live     # Full end-to-end eval with configured LLM
```

Only `data/Machine_Learning_Essentials.pdf` is used as answer source content. The task brief under `reference/`, documentation, prompts, test fixtures (`tests/fixtures/retrieval_benchmark.json`), and raw `output/pages.json` dumps are excluded from `output/chunks.jsonl` and the retrieval indices. Keep the original textbook PDF untouched because layout geometry is tied to its SHA-256 (`0ad5b52fa4b2788ce6e1d288882eab3b000ba5b307be7e7d0881de3834ab954e`).

## Architecture (Stages 1–3)

1. **Stage 1 — Extraction (`src/extract.py`, `src/layout.py`, `src/review.py`)**
   - Extracts raw text for all 48 PDF pages into `output/pages.json` (inspection and validation only).
   - Skips front matter (pages 1–4) and extracts 359 structured records across pages 5–48 into `output/records.json`: 15 tables (71 data rows), 18 figures (with `assets/*.png` crops and descriptions, plus all 4 vector paths for `Figure 7.1.1`), 4 numbered display equations, and 10 worked examples (including parsed numeric coefficients for the page 16 house-price model).
   - Records `bbox` and 1-based per-page `reading_order` and sorts each page top-to-bottom (`(y0, x0)`) before assigning `pXX-YYYY` IDs.
2. **Stage 2 — Validation & Chunking (`src/chunk.py`)**
   - Reads `output/records.json` as the sole corpus and checks `output/pages.json` only for page validation (never concatenating the two).
   - Packs ordinary prose up to ~200 words (0 overlap) within `(page, section, subtype)`, protects decimals/abbreviations/equation IDs when splitting oversized prose, preserves all 15 tables, 18 figures, 4 numbered equations, and 10 worked examples intact (single primary chunk each), keeps summaries and exercises distinct, links cross-page continuations, verifies 100% ID and character coverage, and writes `output/chunks.jsonl` + `output/chunking_report.json` atomically.
3. **Stage 3 — Embeddings, Indexing & Hybrid Retrieval (`src/index.py`, `src/retrieve.py`, `src/benchmark.py`)**
   - Assesses candidate local embedding models (`sentence-transformers/all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`) for runtime compatibility, true untruncated token lengths, and embedding tail-perturbation sensitivity.
   - Encodes all 166 chunks with `BAAI/bge-small-en-v1.5` (384-dim, L2-normalized, `max_seq_length = 512`, `0` truncated chunks) and persists an exact cosine `faiss.IndexFlatIP` index (`output/faiss.index`) plus SHA-256-fingerprinted metadata (`output/index_meta.json`) and a technical `BM25Okapi` lexical corpus (`output/bm25_corpus.json`).
   - Supports four retrieval modes (`lexical`, `semantic`, `hybrid_rrf` with `k=60`, and `hybrid_metadata`) plus hard metadata filtering (`page`, `type`, `subtype`, `exclude_subtypes`, `section`, `label`) and citation integrity verification (`section`, `page`, `type`, `label` matching `POST /ask` contract).
4. **Stage 4 — Grounded Answers, Verification & Evaluation (`src/calculate.py`, `src/llm.py`, `src/answer.py`, `src/eval_stage4.py`)**
   - `select_evidence()` retrieves top-3 `hybrid_metadata` hits, expands to top-5 and follows validated continuation/adjacent links when claims or modalities require it, and separates ambiguous distractors (`Table 1.2.1` vs PDF 16 fitted house model vs `Figure 3.2.1`, Equation `2.3.1` vs prose, Section `5.1` leakage vs `6.1` scaling, Section `8.1` architecture vs `8.2` activation functions).
   - `src/calculate.py` runs allowlisted finite-numeric Python helpers (zero `eval`/`exec`, strict input/zero-denominator validation) grounded on extracted metadata (`model`, `paths`, equations, confusion matrix formulas). Input parsing handles qualifiers (e.g., `"exactly 40k"`, `"exactly 0.45"`, `"guarantor present/absent/unspecified"`, Unicode `m²`), and `verify_answer_against_calculation()` checks clause-level decision polarity (accepting `"Approve."` and `"The loan is approved."`, rejecting `"The loan is not approved."`, while allowing explanations to mention alternative branches) plus post-conversion final currency amounts and units (rejecting `$17,950` or rounded `$180,000` when the exact Python result is `$179,500`, and repeating cleanly for `90 m²` / `8 years` -> `$217,000`).
   - `src/answer.py` enforces claim-level verification on cited boolean table entries (`Table 3.5.1`, rejecting responses that claim Ridge sets weights to zero and requiring false-premise questions to correct using both Ridge and Lasso entries) alongside missing-branch guards (`guarantor` requested only when the `income <= 40k` branch selects `Has guarantor?`).
   - `src/eval_stage4.py` scores returned calculation prose directly via `score_calculation_response()` (scalar results, ordered softmax probabilities, separately labelled precision and recall, units and percentage/probability equivalence, flagging unscorable responses for review without counting them correct), marks test-double runs as `evaluation_mode = "scripted_test_double"` with `live_llm_verified = false`, preserves completed rows and per-question errors if a later call fails, flags live qualitative answers for human review, and reports counts/denominators separately for answer correctness, evidence support, citation accuracy, and refusals.
   - `src/llm.py` supports configurable `openai_compatible` (OpenAI, Groq, local Ollama) and `gemini` REST providers via env/dotenv (keys never persisted or logged) and defines explicit exceptions (`InvalidQuestionError`, `ConfigurationError`, `IndexUnavailableError`, `ProviderTimeoutError`, `ProviderError`, `MalformedModelOutputError`, `GroundingVerificationError`) distinct from unsupported-book refusals (`{"answer": "I could not find that information in the supplied book.", "sources": []}`).
   - `answer_question(question, retriever, llm)` and `python -m src.answer --question "..."` emit strictly `{"answer": "...", "sources": [{"section": ..., "page": <1..48>, "type": ..., "label": ...}]}` (`label == ""` for `text` and `formula`), keeping private selection/calculation diagnostics out of the public payload.

## Output files

| File | Contents |
| --- | --- |
| `output/pages.json` | Text for all 48 PDF pages, including front matter (inspection/validation only). |
| `output/records.json` | 359 extracted source records (pages 5–48) with `bbox` and `reading_order`. |
| `output/assets/` | 15 table and 18 figure PNG crops from the source PDF. |
| `output/manifest.json` | Book SHA-256 fingerprint and Stage 1 counts. |
| `output/review.html` | Local comparison of PDF crops, tables, figures, equations, and worked examples. |
| `output/chunks.jsonl` | 166 UTF-8 JSONL retrieval chunks (`id_coverage = 1.0`, `text_coverage = 1.0`). |
| `output/chunking_report.json` | Stage 2 word counts, coverage, duplicates, validation, and reproducibility check. |
| `output/faiss.index` | Persistent FAISS `IndexFlatIP` vector index (`166` × `384` float32, `255,021` bytes). |
| `output/index_meta.json` | Model config, `chunks.jsonl` SHA-256 guard, and ordered `chunk_id` mapping. |
| `output/bm25_corpus.json` | Persisted technical lexical token lists (`2,349` unique terms, `59.22` avg tokens/chunk). |
| `output/index_report.json` | Model compatibility, tokenizer chunk-length validation, truncation probe, and FAISS persistence parity. |
| `output/retrieval_benchmark.json` | 28-question comparative benchmark across `lexical`, `semantic`, `hybrid_rrf`, and `hybrid_metadata`. |
| `output/stage4_eval_report.json` | Original Stage 4 offline evaluation report (`20/20` evidence hits, `5/5` Python calculations, `live_llm_verified = false`). |
| `output/stage4_offline_*.json` | Timestamped Stage 4 offline verification runs preserving the baseline report untouched (`55` unit tests verified after repairs). |

## Stage 3 Design Choices & Measured Results

- **Model compatibility & truncation validation:**
  - `sentence-transformers/all-MiniLM-L6-v2` (`max_seq_length = 256`) truncated **2 chunks**: `chk-p44-63d914410050feba` (`9.2 Gaussian Mixture Models`, `280` tokens) and `chk-p47-e48bbc7900282509` (`Table A.1.1`, `289` tokens—silently cutting off `Kernel SVM | Scales to big data = slow` and `Neural network`, verified by tail-perturbation `L2_diff = 0.0`).
  - `BAAI/bge-small-en-v1.5` (`max_seq_length = 512`) encoded all `166` chunks with **`0` truncated chunks** (`min = 13`, `max = 289`, `mean = 119.2`, `median = 103.0`, `p95 = 222` WordPiece tokens; `223` tokens headroom) and preserved tail semantics (`tail_l2_diff = 0.10416395`).
- **BM25 technical tokenization:** `tokenize_lexical()` preserves dotted numbers and labels (`0.45`, `7.1.1`, `a.1.1`), compound/assignment tokens (`k-nn`, `k=15`, `auc=0.95` → keeps `0.95` intact), and decision tokens (`no`, `yes`, `not`).
- **Metadata-aware RRF:** Combines dense and BM25 rankings (`k = 60`), adds bounded boosts for explicit `Table X.Y.Z` / `Figure X.Y.Z` / `Equation X.Y.Z` / section-number references, and mildly downweights `exercise` (`× 0.85`) and `chapter_summary` (`× 0.94`) chunks unless the query asks for exercises or summaries, so textbook questions/summaries do not outrank primary definitions or tables.
- **Measured Retrieval Benchmark (`28` independent questions: `7` each on `text`, `table`, `figure`, `formula_calculation`, including `17` unseen paraphrases; `100%` citation integrity across all modes):**

| Mode | Hit@1 | Hit@3 | Hit@5 | Recall@1 | Recall@3 | Recall@5 | MRR | Mean ms/q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 0.714 | 0.893 | 1.000 | 0.679 | 0.839 | 0.946 | 0.817 | 0.8 |
| `semantic` | 0.786 | 0.964 | 0.964 | 0.768 | 0.929 | 0.929 | 0.881 | 21.7 |
| `hybrid_rrf` | 0.786 | 1.000 | 1.000 | 0.768 | 0.964 | 0.982 | 0.881 | 20.5 |
| `hybrid_metadata` | **0.857** | **1.000** | **1.000** | **0.821** | **0.964** | **0.982** | **0.929** | 20.0 |

## Known Limitations & Scope Boundary

- **Stage 1 layout dependency:** `src/layout.py` targets the exact SHA-256 of the supplied 48-page PDF.
- **Stage 1–2 text nuances:** Standalone chapter numbers on pages `5, 10, 20, 24, 38` are skipped by `extract.py` (chapter titles retained); `m2` and `R2` are plain characters; `output/chunking_report.json` leaves Stage 2 `token_counts.available = false` while Stage 3 `output/index_report.json` measures exact WordPiece token counts via the named HuggingFace tokenizer.
- **Windows dependency constraints:** Pinned `faiss-cpu==1.12.0` and `transformers==4.57.6` (`sentence-transformers==5.7.0`) to stay compatible with Windows Application Control on Python 3.14.6.
- **Stage 4 live LLM status:** Offline verification is complete (`55/55` unit tests passing, `pip check` clean, `166` indexed chunks, `20/20` offline evidence hits, `5/5` offline Python calculations, and offline/test-double scoring for decision-tree wording, house-price units/contradictions, Table 3.5.1 claim checks, and Stage 4 calculation scoring). Live end-to-end quality (`live_llm_verified = true`) remains unverified on this host because no `.env`/API keys are configured and no local Ollama weights are pulled (`localhost:11434` is not running and `$env:USERPROFILE\.ollama\models\manifests` only contains `*-cloud` manifests). Single local setup step to run `--live`: copy `.env.example` to `.env` and fill in `LLM_PROVIDER`, `LLM_MODEL`, and `LLM_API_KEY` (or run `ollama serve` with a pulled local model), then run `.\.venv\Scripts\python.exe -m src.eval_stage4 --live --output "output/stage4_live_<timestamp>.json"`.
- **Stopped after Stage 4:** FastAPI (`POST /ask`), frontend UI, deployment, `ARCHITECTURE.md`, `TEST_REPORT.md`, and demo recording belong to Stage 5 and are not implemented yet.

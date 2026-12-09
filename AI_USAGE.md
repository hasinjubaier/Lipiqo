# AI Use During Development

## PDF Extraction & Review

ChatGPT inspected the assignment, analyzed the supplied textbook, drafted the initial Python extraction and review code (`src/extract.py`, `src/review.py`), prepared layout annotations and figure descriptions (`src/layout.py`), and wrote initial extraction checks. I supplied the task brief and textbook, agreed to start with extraction, reviewed the outputs locally, and chose Google Antigravity for continued development alongside Gemini for architecture review and final auditing.

An early suggestion from ChatGPT was to rely on `pdfplumber`'s default table detection and call a separate Gemini vision model for figures at runtime. Default detection missed tables on six pages known to contain tables, including PDF page 47 (`Table A.1.1`). The implemented extractor uses measured PyMuPDF coordinates for the fixed PDF edition and saved figure descriptions rendered locally; no runtime vision API calls are required.

ChatGPT's initial heading heuristic incorrectly used Exercise 3.1 on PDF page 19 as the section for Equation 3.1.1 on page 15. Inspecting the section list exposed the error, so the extractor checks heading names against the document outline and a regression test verifies both locations. An early text normalization attempt also joined `"high-dimensional"` into `"highdimensional"` in the appendix; comparing against the PDF surfaced the bug and `clean()` now preserves compound hyphenation across line breaks.

## Extraction Audit & Deterministic Chunking

Google Antigravity audited extraction outputs against the textbook PDF, fixed confirmed extraction defects, implemented deterministic chunking (`src/chunk.py`, `tests/test_chunking.py`), and kept documentation aligned in English. No external AI API calls were made and no PDFs were uploaded during development; I directed the audit and ran the verification checks locally.

Observed fixes during extraction and chunking:

1. **Line-break hyphenation in `src/extract.py` (`clean()`):** Auditing all 40 hyphenated line breaks exposed `"gradient-\ndescent"` (p. 13) collapsing into `"gradientdescent"` and `"eigen-\nvalue"` (p. 10) staying `"eigen-value"` while line 1 used `"eigenvalue"`. Updated `clean()` and added `test_hyphenation_cleanliness`.
2. **Non-visual JSON ordering in `src/extract.py`:** Appending tables, figures, and equations before prose caused section oscillation (`Table 4.4.1` before `4.3` prose on p. 22; `Table 1.3.1` ahead of `Self-supervised learning` continuation on p. 7). Kept `bbox` and 1-based `reading_order`, sorted visually by `(bbox[1], bbox[0])`, and verified visual ordering in `test_visual_reading_order_and_bbox` and `src/chunk.py`.
3. **Sentence splitter decimal edge case (`src/chunk.py`):** Replaced a naive `"." in token[:-1]` check that treated `"0.50."` as an abbreviation with an alphabetic multi-dot regex (`^(?:[A-Za-z]{1,4}\.){2,}$`), and updated the unit test count from 4 to 5 sentences.
4. **Intra-section links around equations/examples (`src/chunk.py`):** Grouped `prev_in_section_chunk_id` and `next_in_section_chunk_id` by `section` rather than `(section, subtype)` so equations and worked examples stay linked with surrounding prose.

## Embeddings & Hybrid Retrieval

Google Antigravity implemented local embedding indexing, hybrid RRF search, metadata boosts, and benchmarking (`src/index.py`, `src/retrieve.py`, `src/benchmark.py`, `tests/fixtures/retrieval_benchmark.json`, `tests/test_retrieval.py`), with pinned dependencies in `requirements.txt`.

Key fixes and measurements:

1. **Windows Application Control compatibility:** `transformers>=5.0` and `faiss-cpu>=1.13.2` triggered blocked native DLL loads (`kernels._rust.pyd`, `_swigfaiss.pyd`) on Python 3.14.6 under Windows App Control. Pinned `transformers==4.57.6`, `sentence-transformers==5.7.0`, and `faiss-cpu==1.12.0`.
2. **Embedding truncation fix (`all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`):** Tokenizer probing showed `all-MiniLM-L6-v2` (`max_seq_length = 256`) truncated 2 chunks (`9.2` at 280 tokens and `Table A.1.1` at 289 tokens, dropping `Kernel SVM | Scales to big data = slow` with `tail_l2_diff = 0.0`). Switched to `BAAI/bge-small-en-v1.5` (`max_seq_length = 512`, `0` truncated chunks, `tail_l2_diff = 0.10416395`) and enforced `fail_on_truncation=True` in `build_indices()`.
3. **Metadata disambiguation (`src/retrieve.py`):** Removed generic `section_token_overlap` Jaccard scoring that let chapter titles/summaries outrank `Figure 8.1.1` and `Table A.1.1`, replacing it with subtype downweights (`exercise` × `0.85`, `chapter_summary` × `0.94` unless asked) and explicit label/equation/section boosts (`hybrid_metadata` reached `Hit@1 = 0.857`, `Hit@3 = 1.000`, `MRR = 0.929`).
4. **Lexical tokenization regex (`src/index.py`):** Fixed `_SUBWORD_RE` from `[a-z0-9]+` (which split `AUC=0.95` into `0` and `95`) to `[a-z0-9]+(?:\.[a-z0-9]+)*`, and corrected three stale `source_record_id` values in `retrieval_benchmark.json`.

## Grounded Answers, Python Calculations & Verification Repairs

Google Antigravity implemented the calculation engine, provider clients, grounded answer pipeline, and evaluation runner (`src/calculate.py`, `src/llm.py`, `src/answer.py`, `src/eval_stage4.py`, `tests/fixtures/stage4_eval_set.json`, `tests/test_answering.py`).

Fixes made from offline and live Groq verification runs:

1. **Disambiguation & evidence links (`src/answer.py`):** Resolved multi-clause queries (`Figure 8.1.1` vs `Section 8.2`), `Section 5.1` leakage vs `Section 6.1` scaling, and `Table 1.2.1` / `Figure 3.2.1` vs the p. 16 fitted house-price model.
2. **Decision-tree wording and branch checks (`src/calculate.py`, `src/answer.py`):** Handled qualifiers such as `"exactly 40k"`, `"exactly 0.45"`, and guarantor status (`present`/`absent`/`unspecified`), matched both `"Approve."` and `"The loan is approved."` via clause-level polarity checks while allowing explanations to mention alternative branches, and asked for a guarantor only when the `income <= 40k` branch requires it.
3. **House-price unit conversion and verification (`src/calculate.py`):** Prevented false passes on contradictory unit statements (`$17,950` after `179.5 thousand dollars`) and rounded values (`$180,000`), fixing a regex word-boundary bug on `179.5 thousand dollars` and verifying `90 m²` / `8 years` -> `$217,000`.
4. **Live evaluation & calculation scoring (`src/eval_stage4.py`, `src/llm.py`, `src/answer.py`):** Scored returned numerical prose directly (scalars, ordered softmax probabilities, labelled precision/recall), ensured test doubles never set `live_llm_verified = true`, added HTTP 429 retry/backoff in `_post_with_429_retry()` after an `18/25` Groq TPM burst failure (`output/stage4_live_20261209_185223.json`), raised `max_tokens` from `512` to `1024` after JSON truncation on `s4_calc_01`, fixed the `(≈66%)` softmax dual-token pairing crash on `s4_calc_05`, and strengthened `build_grounded_prompts()` so calculations always show formula, substitution, intermediate steps, and exact units (fixing bare `"$179,500"` answers on Mr. X Q3).
5. **`Table 3.5.1` claim checks (`src/answer.py`):** Added `_verify_cited_table_claims()` to reject answers claiming Ridge sets weights to zero even if `Table 3.5.1` is cited, and to require both Ridge and Lasso entries on false-premise questions.

## FastAPI Service, Standalone ChatGPT-Style UI & Launcher

Google Antigravity implemented the FastAPI service and contract tests (`src/api.py`, `tests/test_api.py`), the zero-build ChatGPT-style frontend (`frontend/index.html`, `frontend/styles.css`, `frontend/app.js`), the zero-dependency Node.js dev server and launcher (`frontend/dev-server.mjs`, `frontend/package.json`, `scripts/dev.mjs`, `package.json`), and unified same-origin UI routes (`GET /`, `/styles.css`, `/app.js`) alongside `CORSMiddleware`. Gemini was used for architecture review and final pre-submission auditing of code hygiene, documentation, and fresh-clone setup instructions.

---

## Summary Disclosure (NidusLab Questions)

1. **Which AI tools I used, and what I used them for:**
   - **ChatGPT:** I used ChatGPT initially to inspect the brief and textbook, draft the Python PDF extraction/review scripts (`src/extract.py`, `src/review.py`), create layout bounds and figure descriptions (`src/layout.py`), and draft initial extraction checks.
   - **Google Antigravity:** I used Antigravity to audit and fix extraction, build chunking (`src/chunk.py`), build FAISS/BM25 hybrid retrieval and benchmarking (`src/index.py`, `src/retrieve.py`, `src/benchmark.py`), implement Python calculation verification, grounded answering, and evaluation (`src/calculate.py`, `src/llm.py`, `src/answer.py`, `src/eval_stage4.py`), build the FastAPI service (`src/api.py`), standalone ChatGPT-style `frontend/`, `npm run dev` launcher, and all automated tests (`76/76` passing) and docs.
   - **Gemini:** I used Gemini for architecture review and final pre-submission auditing of the repository and documentation.
   - **Groq API (runtime `openai_compatible` client):** Used strictly at runtime during local evaluation and `POST /ask` smoke tests via my local `.env` configuration (an earlier evaluation run tested `openai/gpt-oss-20b`), sending only selected retrieved textbook passages rather than uploading the PDF.
2. **Which parts AI mostly wrote vs what I directed, tested, and changed:**
   - AI tools generated most of the Python modules, unit tests, layout annotations, zero-build HTML/CSS/JS frontend, Node.js dev scripts, and documentation drafts.
   - I supplied the brief and textbook, defined the core engineering constraints (deterministic extraction, indivisible tables/figures, Python arithmetic over LLM math, strict `{"answer", "sources"}` citation schema, unified `:8000` UI serving with standalone `:3000` CORS support, and zero external JS/npm packages), configured local `.env` credentials, ran the full test suite and live Groq checks locally, and reviewed outputs and fresh-clone steps before submission.
3. **Concrete AI ideas I did NOT accept and why:**
   - **Default `pdfplumber` tables + runtime Gemini vision API calls:** Rejected because default table detection missed 6 tables (including `Table A.1.1` on p. 47) and runtime vision calls add cost and latency; I kept measured PyMuPDF coordinates, saved figure descriptions in `src/layout.py`, and programmatic vector `tree_paths()` extraction for `Figure 7.1.1` so reviewers need no vision API.
   - **Generic `section_token_overlap` Jaccard boost (`src/retrieve.py`):** Rejected after retrieval benchmarking showed short chapter titles and summaries outranked `Figure 8.1.1` and `Table A.1.1`.
   - **`uvicorn[standard]` and heavy JS bundlers:** Rejected `uvicorn[standard]` because Windows Application Control blocks its compiled binaries on Python 3.14.6, and rejected Vite/React/external CDNs in favor of zero-build vanilla HTML/CSS/JS and built-in Node.js modules so the project works cleanly offline.
4. **Concrete mistakes AI made and how they were caught:**
   - **Extraction hyphenation and ordering bugs:** Comparing extracted text against the PDF exposed `"gradientdescent"` / `"eigen-value"` errors and non-visual ordering (`Table 4.4.1` ahead of `4.3` prose); fixed with `test_hyphenation_cleanliness` and visual `(bbox[1], bbox[0])` sorting.
   - **Embedding truncation on `Table A.1.1`:** Tokenizer validation caught `all-MiniLM-L6-v2` (256 tokens) silently dropping the end of `Table A.1.1` (`L2_diff = 0.0`); resolved by switching to `BAAI/bge-small-en-v1.5` (512 tokens, `0` truncated chunks).
   - **Arithmetic, regex, and live Groq failures:** Unit tests caught decimal/money regex bugs (`"0.50."`, `"179.5 thousand dollars"`), and real live Groq runs revealed HTTP 429 TPM burst failures (`output/stage4_live_20261209_185223.json`), `max_tokens=512` JSON truncation on `s4_calc_01`, the `(≈66%)` softmax dual-token crash on `s4_calc_05`, and Mr. X Q3 returning bare `"$179,500"` without showing steps before updating `build_grounded_prompts()`.
   - **Pre-submission documentation drift:** Final review caught stale `README.md` setup instructions assuming `output/` was tracked in Git, stale `ARCHITECTURE.md` text omitting unified `GET /` routing, stale test counts, omitted `.env.example` providers, and placeholder review notes in `AI_USAGE.md`.

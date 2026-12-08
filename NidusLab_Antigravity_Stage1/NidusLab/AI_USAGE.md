# AI use during development

## Stage 1 record

ChatGPT inspected the assignment, analyzed the supplied textbook, drafted the Python extraction and review code, prepared layout annotations and figure descriptions, and wrote and ran the extraction tests. The candidate supplied the brief and textbook, agreed to start with extraction, and chose Google Antigravity for continued development. This record makes no claim that the candidate wrote the generated code or has independently verified it.

An early suggestion from ChatGPT was to rely on pdfplumber's default table detection and use a separate Gemini vision call for figures. Default detection found no tables on six pages known to contain tables, including PDF page 47. The implemented version uses measured PyMuPDF positions for the fixed edition and descriptions based on rendered figures. No Gemini call was made. The candidate should record the AI suggestion they personally chose to reject and explain their own reason when preparing the submission.

ChatGPT's initial heading heuristic incorrectly used exercise 3.1 on PDF page 19 as the section for Equation 3.1.1 on page 15. Inspecting the section list exposed the error. The extractor now checks heading names against the document outline. A regression test checks both locations.

One early normalization attempt changed “high-dimensional” to “highdimensional” in the appendix. Checking the extracted row against the PDF revealed the issue. The current code preserves this compound across line breaks.

The 14 checks measure extraction behavior only. The candidate should keep a factual record of subsequent Antigravity work, personal changes and tests, and review the final AI disclosure before submission.

## Stage 1 audit and Stage 2 implementation record

Google Antigravity verified Stage 1 outputs against the textbook PDF, fixed confirmed extraction defects, implemented Stage 2 (`src/chunk.py`, `tests/test_chunking.py`), updated `ANTIGRAVITY.md` (changing the response-language instruction in the active handoff from Bangla to English per task requirements while keeping unrelated content intact), and updated `README.md` and this log. No external AI API calls were made and no PDFs were uploaded. No claim is made that the candidate independently authored or rejected these changes without their confirmation.

### Stage 1–2 observed defects, errors, and corrections

1. **Line-break hyphenation bug in `src/extract.py` (`clean()`):** Auditing all 40 hyphenated line breaks across the 48-page PDF exposed two defects in the starter: `"gradient-\ndescent"` on PDF page 13 became `"gradientdescent"`, and `"eigen-\nvalue"` on PDF page 10 became `"eigen-value"` (whereas line 1 of the same paragraph uses `"eigenvalue"`). Updated `clean()` in `src/extract.py` to preserve `"gradient-descent"` and `"eigen-decomposition"` while rejoining `"eigenvalue"`, and added `test_hyphenation_cleanliness` in `tests/test_extraction.py`.
2. **Non-visual JSON order in `src/extract.py`:** The starter appended tables and figures first, then equations, then prose on each page, causing section oscillation (`Table 4.4.1` before `4.3` prose on p. 22; `Equation 3.1.1` before the chapter heading on p. 15) and placing `Table 1.3.1` ahead of the continuation of `Self-supervised learning` on p. 7. Retained `bbox` and 1-based `reading_order` on each record, sorted each page visually by `(bbox[1], bbox[0])`, added `test_visual_reading_order_and_bbox`, and ensured `src/chunk.py` sorts by visual reading order independently.
3. **Sentence splitter decimal edge case in `src/chunk.py`:** An initial multi-dot abbreviation check (`"." in token[:-1] and len(token) <= 6`) risked treating sentence-ending decimals such as `"0.50."` as abbreviations. Replaced it with an alphabetic multi-dot regex (`^(?:[A-Za-z]{1,4}\.){2,}$`) and verified `"0.50."` splits cleanly.
4. **Section neighbor links around inline formulas/examples in `src/chunk.py`:** Initial `prev_in_section_chunk_id` / `next_in_section_chunk_id` linking grouped by `(section, subtype)`, isolating `Equation 3.1.1` and worked examples from surrounding section chunks. Changed grouping to `section`.
5. **Unit test assertion error in `tests/test_chunking.py`:** An initial assertion expected `4` split sentences instead of the actual `5` sentences in a synthetic fixture ending in `"0.50."`; corrected to `5`.

## Stage 3 implementation record (Embedding & Hybrid Retrieval)

Google Antigravity implemented Stage 3 (`src/index.py`, `src/retrieve.py`, `src/benchmark.py`, `tests/fixtures/retrieval_benchmark.json`, `tests/test_retrieval.py`), updated `requirements.txt`, and documented measured results in `README.md` and this log. No LLM answer generation, FastAPI, or frontend code was implemented, and no PDFs were uploaded or sent to external AI APIs.

### Stage 3 observed errors, compatibility findings, and corrections

1. **Windows Application Control & dependency compatibility:** Initial installation of `transformers==5.27.0` (`sentence-transformers==6.3.0`) and `faiss-cpu==1.16.1` / `1.13.2` failed DLL loading under Windows Application Control (`kernels._rust.pyd` and `_swigfaiss.pyd`). Diagnosed the failing imports directly and pinned `transformers==4.57.6`, `sentence-transformers==5.7.0`, and `faiss-cpu==1.12.0`, all of which load cleanly on Python 3.14.6.
2. **256-token embedding truncation discovered (`all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`):** Tokenizer validation and tail-perturbation probing showed `all-MiniLM-L6-v2` (`max_seq_length = 256`) truncated `2` chunks (`9.2 Gaussian Mixture Models` at `280` tokens and `Table A.1.1` at `289` tokens, `tail_l2_diff = 0.0`). Switched to `BAAI/bge-small-en-v1.5` (`max_seq_length = 512`), achieving `0` truncated chunks (`max_tokens = 289`, `tail_l2_diff = 0.10416395`) and enforcing `fail_on_truncation=True` in `build_indices()`.
3. **Naive `section_token_overlap` regression in `src/retrieve.py`:** An initial metadata boost computed Jaccard overlap over all section title words, which caused 2-word chapter titles (`"Neural Networks"`) and `"Chapter Summary — What Is Machine Learning?"` to outrank `Figure 8.1.1` (`q_fig_04`) and `Table A.1.1` (`q_table_02`). Removed generic `section_token_overlap` and replaced it with structural subtype disambiguation (`exercise` × `0.85`, `chapter_summary` × `0.94` unless requested) plus explicit label/equation/section-number matches, raising `hybrid_metadata` `Hit@1` from `0.750` to `0.857` and `MRR` from `0.838` to `0.929`.
4. **Benchmark ground-truth ID drift fixed in `tests/fixtures/retrieval_benchmark.json`:** Three `source_record_id` values (`q_text_04`, `q_text_07`, `q_calc_04`) initially referenced pre-visual-sort IDs; updated them to verified post-sort `records.json` IDs (`p31-0210`, `p39-0273`, `p20-0126`).
5. **Lexical subword regex bug caught by `test_lexical_tokenization_preserves_technical_terms`:** `_SUBWORD_RE` (`[a-z0-9]+`) split `"AUC=0.95"` into `['auc', '0', '95']` instead of `['auc', '0.95']`. Fixed `_SUBWORD_RE` to `[a-z0-9]+(?:\.[a-z0-9]+)*` in `src/index.py` and re-verified all indices, benchmarks, and unit tests.

## Stage 4 implementation record (Grounded Answers & Python Calculations)

Google Antigravity implemented Stage 4 (`src/calculate.py`, `src/llm.py`, `src/answer.py`, `src/eval_stage4.py`, `tests/fixtures/stage4_eval_set.json`, `tests/test_answering.py`), updated `.env.example`, and documented the changes in `README.md` and this log. No live external LLM API calls were made, no PDFs were uploaded, and no secrets were stored in `.env.example`, code, or reports. Offline verification covers calculations, evidence selection, provider payload/error handling via test doubles, grounding guards, and offline evaluation on `stage4_eval_set.json`; live LLM output quality awaits user configuration of `LLM_PROVIDER`, `LLM_MODEL`, and `LLM_API_KEY` (or a pulled local Ollama model).

### Stage 4 observed gaps, ambiguities, and fixes

1. **Multi-part neural-network ambiguity (`Figure 8.1.1` vs `Section 8.2`):** Probing `hybrid_metadata` on `"What is the architecture of the neural network diagram versus the activation functions discussed in Chapter 8?"` returned `8.2` prose, `Table 8.2.1`, chapter intro, `8.5`, and `Figure 8.2.1` in top-5, omitting `Figure 8.1.1`. Fixed generally in `select_evidence()` (`src/answer.py`) via multi-clause gap checks, adjacent/continuation link traversal, and bounded secondary clause search so both halves of a comparison query are represented cleanly.
2. **Data leakage vs feature scaling ambiguity (`Section 5.1` vs `Section 6.1`):** Probing `"Why must feature scaling not be computed before splitting data?"` ranked `6.1 k-Nearest Neighbours` scaling prose at `#1` ahead of the two `5.1 Splitting the Data` chunks at `#2` and `#3`. Updated `select_evidence()` to prioritize `5.1` leakage rules (and follow intra-section links) when leakage/splitting is asked, while avoiding transferring `Table 1.2.1` or `Figure 3.2.1` chunks into fitted house-price calculations.
3. **Softmax Oxford-comma input parsing in `src/calculate.py`:** Initial score-list regex missed `, and ` in phrases such as `"2.0, 1.0, and 0.1"`; corrected the delimiter pattern to handle Oxford commas.
4. **Offline test fixture defects caught during verification in `tests/test_answering.py`:** Two initial test errors surfaced when running `tests.test_answering`: `shutil.copy2` looked for `bm25.pkl` instead of `bm25_corpus.json`, and `build_grounded_prompts()` expected normalized chunk keys (`page`, `section`) rather than raw `retriever.search()` hit nesting (`citation["page"]`). Updated `_format_evidence_block()` to normalize both shapes and fixed the test file list.

The candidate should review all Stage 1–4 code, run `python -m src.eval_stage4 --live` once a real provider key or local Ollama model is configured, inspect real error cases, and keep this log current in Stage 5.

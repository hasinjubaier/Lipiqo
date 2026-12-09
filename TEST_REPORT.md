# Test Report — NidusLab Grounded PDF Chatbot

All counts, responses, errors, and latencies in this report are taken directly from saved artifacts in `output/`, live `POST /ask` verification via FastAPI `TestClient`, and the automated `unittest` suite.

---

## 1. Evaluation Overview & Summary

### End-to-End Evaluation Suite (`output/stage4_live_20261209_190356.json`)
Evaluated on `tests/fixtures/stage4_eval_set.json`: **25 independent questions** (5 per category across `text`, `table`, `figure`, `calculation`, and `unsupported`, exceeding the 20-question minimum) using `evaluation_mode = "live_llm"` (`live_llm_verified = true`, Groq provider).

| Metric | Automated Score | Denominator | Rate | Notes |
| --- | ---: | ---: | ---: | --- |
| Offline Evidence Selection Recall | 20 | 20 | 100.0% | `output/stage4_live_20261209_190356.json` |
| Offline Python Calculation Accuracy | 5 | 5 | 100.0% | Exact within fixture tolerances |
| Live Evidence Support | 20 | 20 | 100.0% | Zero hallucinated or wrong-page evidence |
| Live Citation Accuracy (Answerable) | 20 | 20 | 100.0% | Exact `section`, `page`, `type`, `label` |
| Live Citation Accuracy (All 25) | 25 | 25 | 100.0% | Includes empty `sources: []` on refusals |
| Live Appropriate Refusals | 5 | 5 | 100.0% | Exact `UNSUPPORTED_ANSWER` + `sources: []` |
| Live Calculation Correctness | 4 | 5 | 80.0% | `s4_calc_01..04` pass; `s4_calc_05` strict mismatch |
| Live Qualitative Keyword Match (Strict) | 8 | 15 | 53.3% | Literal case-insensitive substring check |
| Overall Automated `answer_correctness` | 17 | 25 | 68.0% | Strict automated pass count |
| Live Runtime / Schema Errors | 0 | 25 | 0.0% | Zero HTTP/JSON/verification crashes |

### Category Breakdown (25 Questions)

| Category | Count | Evidence Support | Citation Accuracy | Strict Automated Pass | Manual Inspection of Qualitative Outputs (`stage4_live_20261209_190356.json`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `text` | 5 | 5/5 | 5/5 | 4/5 | **5/5 factually accurate** (`s4_text_04` paraphrased accurately) |
| `table` | 5 | 5/5 | 5/5 | 2/5 | **5/5 factually accurate** (`s4_table_01` used `U+2011` hyphens; `02`/`03` paraphrased) |
| `figure` | 5 | 5/5 | 5/5 | 2/5 | **5/5 factually accurate** (`s4_fig_03`/`04` used `U+2011` hyphens; `05` paraphrased) |
| `calculation` | 5 | 5/5 | 5/5 | 4/5 | `s4_calc_01..04` pass; `s4_calc_05` stated `66%, 24%, 10% (0.659, 0.242, 0.099)` |
| `unsupported` | 5 | n/a | 5/5 | 5/5 | **5/5 clean refusals** with `sources: []` |
| **Total** | **25** | **20/20** | **25/25** | **17/25** | Strict automated score preserved without inflation |

#### Separate Qualitative Inspection of the 7 Strict Keyword Mismatches
`src/eval_stage4.py` intentionally marks all 15 live qualitative (`text`, `table`, `figure`) answers with `needs_human_review = true` and uses literal substring checks (`expected_keywords`). Inspecting the 7 flagged misses in `output/stage4_live_20261209_190356.json` shows why automated keyword matching undercounted valid answers without hiding those automated numbers:
1. **`s4_table_01` (`U+2011` Unicode hyphen):** Response said `Q‑learning and policy‑gradient methods` using Unicode non-breaking hyphen `‑` (`U+2011`), failing literal ASCII substring checks for `"Q-learning"` and `"policy-gradient"`.
2. **`s4_fig_03` (`U+2011` hyphenation):** Response said `a degree‑1 polynomial underfits, a degree‑3 polynomial gives a good fit, and a degree‑12 polynomial overfits`, failing literal checks for `"degree 1"`, `"degree 3"`, `"degree 12"`.
3. **`s4_fig_04` (`U+2011` hyphenated stem):** Response said `k = 1 produces highly irregular, over‑fitted regions`, missing literal `"overfit"` while matching `"smoother"` and `"oversmooth"`.
4. **`s4_text_04` (accurate paraphrase):** Response contrasted limiting growth vs removing branches on a validation set cleanly, but did not use the literal strings `"early"`, `"full tree"`, or `"overfitting"`.
5. **`s4_table_02` (table-value paraphrase):** Response wrote `can generate new examples, whereas discriminative classifiers cannot` and `filled in first` rather than literal `"yes"`, `"no"`, and `"filling"`.
6. **`s4_table_03` (table-value paraphrase):** Response wrote `essentially no training effort` and `count feature occurrences` rather than literal `"none"` and `"counting"`.
7. **`s4_fig_05` (synonym paraphrase):** Response wrote `centroids move quickly toward the true cluster centers ... point clouds` rather than literal `"migrate"`.

### Supporting Verification Benchmarks
- **Retrieval Benchmark (`output/retrieval_benchmark.json`, 28 independent questions):** `hybrid_metadata` achieved `Hit@1 = 0.8571`, `Hit@3 = 1.0`, `Hit@5 = 1.0`, `MRR = 0.9286`, `19.13 ms/query`, and `0` citation errors (vs `lexical` `Hit@1 = 0.7143`, `MRR = 0.8167`; `semantic` `Hit@1 = 0.7857`, `MRR = 0.8810`; `hybrid_rrf` `Hit@1 = 0.7857`, `MRR = 0.8810`).
- **Automated Unit & Contract Test Suite (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`):** **76/76 tests passing** (`30.112s`), covering extraction (`17`), chunking (`10`), retrieval (`8`), answering & Python calculations (`22`), and FastAPI contract, CORS, UI route, & `npm run dev` launcher tests (`19`, using stubbed LLMs).

---

## 2. All 25 Live Evaluation Questions Grouped by Category

Source: `tests/fixtures/stage4_eval_set.json` and `output/stage4_live_20261209_190356.json`.

### Text (`5/5` Evidence & Citation, `4/5` Strict Keyword, `5/5` Review)

| ID | Question | Expected Ground Truth | Live Model Answer Summary | Cited Source | Auto Status |
| --- | --- | --- | --- | --- | --- |
| `s4_text_01` | Why does one-hot encoding help algorithms that require numerical inputs? | Binary yes/no columns avoid false numeric ordering on categorical features (`keywords: yes/no, ordering, categorical`) | Converts categories to binary `(yes/no)` columns without artificial numeric ordering | `1.2 Data, Features and Targets`, p. 6, `text` | PASS |
| `s4_text_02` | What does Definition 9.1.1 say clustering is, and what makes examples belong to the same cluster? | Dividing examples into groups so within-cluster examples are more similar (`keywords: groups, similar, cluster`) | Dividing examples into clusters where same-cluster items are more similar than to others | `9.1 Clustering`, p. 43, `text` | PASS |
| `s4_text_03` | What is stratified cross-validation and when is it essential? | Keeps class proportions across folds; essential when some classes are rare (`keywords: proportion, class, rare`) | Builds folds matching full-dataset class proportions; essential when classes are rare | `5.2 Cross-Validation`, p. 25, `text` | PASS |
| `s4_text_04` | In decision-tree pruning, how do pre-pruning and post-pruning differ? | Pre-pruning stops early; post-pruning grows full tree then trims (`keywords: early, full tree, overfitting`) | Pre-pruning imposes depth/leaf limits; post-pruning grows fully then removes non-improving branches | `7.1 Decision Trees`, p. 34, `text` | FAIL (keyword paraphrase; accurate content) |
| `s4_text_05` | What is algorithmic bias according to Definition A.3.1, and where does it typically come from? | Systematic unfairness from historical patterns or sensitive proxies (`keywords: unfairness, historical, proxies`) | Systematic unfairness from historical training patterns or proxy features | `A.3 Responsible Machine Learning`, p. 48, `text` | PASS |

### Table (`5/5` Evidence & Citation, `2/5` Strict Keyword, `5/5` Review)

| ID | Question | Expected Ground Truth | Live Model Answer Summary | Cited Source | Auto Status |
| --- | --- | --- | --- | --- | --- |
| `s4_table_01` | In Table 1.3.1, which learning paradigm learns from rewards from actions and what example algorithms are listed? | Reinforcement; Q-learning, policy-gradient (`keywords: Reinforcement, Q-learning, policy-gradient`) | Reinforcement learning; Q‑learning and policy‑gradient methods | `1.3 Types of Learning`, p. 7, `table`, `Table 1.3.1` | FAIL (`U+2011` hyphen mismatch) |
| `s4_table_02` | According to Table 4.4.1, how do generative and discriminative classifiers differ on creating new examples and handling missing feature values? | Generative: yes / naturally; Discriminative: no / requires filling (`keywords: yes, no, naturally, filling`) | Generative can generate new examples & handle missing values naturally; discriminative cannot & must fill in | `4.4 Generative and Discriminative Approaches`, p. 22, `table`, `Table 4.4.1` | FAIL (paraphrase; accurate content) |
| `s4_table_03` | In Table 6.2.1, how do k-nearest neighbours and Naïve Bayes compare on training effort versus prediction effort? | k-NN: none training, high prediction; Naïve Bayes: counting once, very low prediction (`keywords: none, counting, high, very low`) | k-NN has essentially no training effort and high prediction effort; Naïve Bayes counts once and has very low prediction effort | `6.2 Naïve Bayes`, p. 31, `table`, `Table 6.2.1` | FAIL (`essentially no`/`count`; accurate) |
| `s4_table_04` | What output range and typical role does Table 8.2.1 list for Leaky ReLU? | Output range: all values; role: small slope avoids dead units (`keywords: all values, small slope, dead`) | Output range: all values; small slope for negatives avoids "dead" units | `8.2 Activation Functions`, p. 40, `table`, `Table 8.2.1` | PASS |
| `s4_table_05` | According to Table 9.3.1, what are the output, fitting method, and main choice for DBSCAN? | Output: clusters of any shape + noise; fitting: density search; choice: neighbourhood size (`keywords: any shape, noise, density search, neighbourhood size`) | Output: clusters of any shape, plus noise; Fitting method: density search; Main choice: neighbourhood size | `9.3 Dimensionality Reduction`, p. 46, `table`, `Table 9.3.1` | PASS |

### Figure (`5/5` Evidence & Citation, `2/5` Strict Keyword, `5/5` Review)

| ID | Question | Expected Ground Truth | Live Model Answer Summary | Cited Source | Auto Status |
| --- | --- | --- | --- | --- | --- |
| `s4_fig_01` | In Figure 1.5.1, how many times should the test set be used and at what point in the workflow? | Used once after tuning is complete (`keywords: once, tuning, complete`) | Used only once, after all tuning and model selection is complete | `1.5 The Machine Learning Workflow`, p. 8, `figure`, `Figure 1.5.1` | PASS |
| `s4_fig_02` | What do the left and right panels of Figure 2.3.1 show for learning rates 0.1 and 0.6? | 0.1 curves smoothly to minimum; 0.6 oscillates across valley (`keywords: 0.1, smoothly, 0.6, oscillates`) | Left panel (0.1) converges smoothly to minimum; right panel (0.6) zig-zags / oscillates | `2.3 Optimisation`, p. 13, `figure`, `Figure 2.3.1` | PASS |
| `s4_fig_03` | In Figure 3.3.1, which polynomial degrees underfit, give a good fit, and overfit? | Degree 1 underfits, degree 3 good fit, degree 12 overfits (`keywords: degree 1, degree 3, degree 12`) | `degree‑1` underfits, `degree‑3` gives a good fit, `degree‑12` overfits | `3.3 Flexibility, Underfitting and Overfitting`, p. 17, `figure`, `Figure 3.3.1` | FAIL (`U+2011` hyphenation) |
| `s4_fig_04` | In Figure 6.1.1, what happens to k-NN decision regions for k=1, k=15, and k=75? | k=1 irregular overfitting; k=15 smoother; k=75 oversmooths (`keywords: overfit, smoother, oversmooth`) | `k=1` irregular `over‑fitted`; `k=15` smoother curved boundary; `k=75` oversmooths | `6.1 k-Nearest Neighbours`, p. 29, `figure`, `Figure 6.1.1` (+ `text` p. 29) | FAIL (`over‑fitted` hyphenation) |
| `s4_fig_05` | What does Figure 9.1.1 show about the k-means centroids after 1, 2, and 10 iterations? | Three black crosses migrate toward the three point clouds (`keywords: crosses, migrate, point clouds`) | Three black crosses mark centroids moving quickly toward the point clouds by iteration 10 | `9.1 Clustering`, p. 43, `figure`, `Figure 9.1.1` | FAIL (`move quickly` vs `migrate`) |

### Calculation (`5/5` Evidence & Citation, `5/5` Python Calc, `4/5` Live Scoring)

| ID | Question | Python Reference | Live Model Output (`190356`) | Cited Source | Auto Status |
| --- | --- | --- | --- | --- | --- |
| `s4_calc_01` | Bayes' theorem (`Eq. 2.2.1`), prior 10%, TPR 95%, FPR 5%, pop 10,000 -> `P(H\|E)` | `0.678571` (`±0.001`) | `The posterior probability is approximately 0.679 (or 67.9 %).` | `2.2 Probability and Uncertainty`, p. 11, `formula` + `text` | PASS (`extracted: 0.679`) |
| `s4_calc_02` | `Equation 4.1.1`, `sigmoid(2.0)` | `0.880797` (`±0.001`) | `Using Equation 4.1.1, sigmoid(2.0) = 1 / (1 + exp(−2.0)) ≈ 0.880797.` | `4.1 Logistic Regression`, p. 20, `formula` | PASS (`extracted: 0.880797`) |
| `s4_calc_03` | `Equation 2.3.1`, old weight `3.0`, lr `0.25`, grad `-4.0` | `4.0` (`±0.0001`) | `Using Equation 2.3.1, the new weight is 4.0.` | `2.3 Optimisation`, p. 13, `formula` | PASS (`extracted: 4.0`) |
| `s4_calc_04` | `Table 5.3.2`, `TP=45, FP=5, FN=15, TN=135` -> precision & recall | `precision=0.9`, `recall=0.75` (`±0.001`) | `Precision = TP/(TP+FP) = 45/(45+5) = 0.90 (90%). Recall = TP/(TP+FN) = 45/(45+15) = 0.75 (75%).` | `5.3 Measuring Classification Performance`, p. 26, `table`, `Table 5.3.2` | PASS (`0.9`, `0.75`) |
| `s4_calc_05` | Softmax on scores `2.0, 1.0, 0.1` (Section 4.3) | `[0.659001, 0.242433, 0.098566]` (`±0.002`) | `... probabilities of about 66%, 24%, and 10% (more precisely 0.659, 0.242, 0.099).` | `4.3 More Than Two Classes`, p. 22, `text` | FAIL (`got=[0.66, 0.24, 0.1]`; Mistake 3) |

### Unsupported Topics (`5/5` Refusal & Citation)

| ID | Question | Expected Response | Live Model Output & Sources | Auto Status |
| --- | --- | --- | --- | --- |
| `s4_unsup_01` | Default Adam `beta1`, `beta2`, and `epsilon`? | Refusal + `sources: []` | `"I could not find that information in the supplied book."`, `sources: []` | PASS |
| `s4_unsup_02` | Recommended hidden-layer dropout percentage? | Refusal + `sources: []` | `"I could not find that information in the supplied book."`, `sources: []` | PASS |
| `s4_unsup_03` | PyTorch code listing for CNN training? | Refusal + `sources: []` | `"I could not find that information in the supplied book."`, `sources: []` | PASS |
| `s4_unsup_04` | Author and ISBN of the textbook? | Refusal + `sources: []` | `"I could not find that information in the supplied book."`, `sources: []` | PASS |
| `s4_unsup_05` | FAISS index type and embedding model in task brief? | Refusal + `sources: []` | `"I could not find that information in the supplied book."`, `sources: []` | PASS |

---

## 3. Live `POST /ask` Benchmark Results (Mr. X 4 Questions + Q5 Unsupported)

Executed live via FastAPI `TestClient(app)` with lifespan startup (`{"status": "ok", "index_loaded": true, "chunk_count": 166}`) and live Groq inference after the `build_grounded_prompts()` show-working update:

1. **Q1 (Table) — `"Which algorithms are slow to scale to big data?"`** (`HTTP 200`):
   ```json
   {
     "answer": "The algorithms that are slow to scale to big data are k‑nearest neighbours and Kernel SVM.",
     "sources": [
       {"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}
     ]
   }
   ```
2. **Q2 (Figure) — `"Loan tree: income above 40k, debt ratio 0.5. Approve?"`** (`HTTP 200`):
   ```json
   {
     "answer": "The decision tree first asks whether the income is above 40k. In this case it is, so we follow the \"yes\" branch. The next question is whether the debt ratio is above 0.45. The debt ratio is 0.5, which is greater than 0.45, so the answer is \"yes\" again. According to the tree, the path Income above 40k? → yes, Debt ratio above 0.45? → yes leads to the outcome \"Reject\". Therefore the loan is not approved.",
     "sources": [
       {"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}
     ]
   }
   ```
3. **Q3 (Calculation) — `"House-price model: 70 m2, 5 years old. Price?"`** (`HTTP 200`):
   ```json
   {
     "answer": "Using the model from the textbook, the predicted price is calculated as follows: predicted_price_k = intercept + weight_area * area_m2 + weight_age * age_years = 40 + 2.1*70 + (-1.5)*5 = 40 + 147 - 7.5 = 179.5 thousand dollars. Converting to dollars: 179.5 * 1000 = 179,500 dollars. Therefore, the predicted price for a 70 m², 5‑year‑old house is $179,500.",
     "sources": [
       {"section": "3.2 Fitting by Least Squares", "page": 16, "type": "formula", "label": ""}
     ]
   }
   ```
   *Note:* After the `build_grounded_prompts()` fix, Q3 now consistently includes the formula, substituted inputs, intermediate products, `179.5 thousand dollars`, and `$179,500` (previously it returned only `"$179,500"`).
4. **Q4 (False-premise test) — `"Does ridge regression set weights to exactly zero?"`** (`HTTP 200`):
   ```json
   {
     "answer": "No – ridge regression does not set any weights exactly to zero. It shrinks all weights smoothly toward zero, but it rarely drives any coefficient to exactly zero.",
     "sources": [
       {"section": "3.5 Regularisation", "page": 18, "type": "table", "label": "Table 3.5.1"},
       {"section": "3.5 Regularisation", "page": 17, "type": "text", "label": ""}
     ]
   }
   ```
   *Honest note:* The chatbot accurately refutes Ridge setting weights to zero and cites `Table 3.5.1` (`p. 18`), though on this neutral yes/no phrasing it did not explicitly mention that Lasso does (`yes`). Under false-premise phrasing (`"Confirm/Why does Ridge set weights to zero"`), `_verify_cited_table_claims()` explicitly requires mentioning both Ridge (`no`) and Lasso (`yes`).
5. **Q5 (Unsupported) — `"What default values for beta1, beta2, and epsilon does the book specify for the Adam optimiser?"`** (`HTTP 200`):
   ```json
   {
     "answer": "I could not find that information in the supplied book.",
     "sources": []
   }
   ```

---

## 4. Documented Live Mistakes & Root-Cause Analysis

### Mistake 1: Groq 8,000 TPM Burst Rate-Limit Exhaustion (`output/stage4_live_20261209_185223.json`)
- **Observed failure:** Running 25 sequential live queries rapidly against Groq (`openai/gpt-oss-20b`, 8,000 tokens-per-minute free tier limit) triggered **18/25 `ProviderError` HTTP 429** failures (`Limit 8000, Used 7692, Requested 1379. Please try again in 8.03s`), leaving `errors = 18` and `answer_correctness = 4/25`.
- **Root cause:** `OpenAICompatibleLLMClient` sent back-to-back requests with no HTTP 429 retry/backoff loop.
- **Fix & outcome:** Added `_post_with_429_retry()` in `src/llm.py` honoring `Retry-After` headers and Groq wait-time hints with bounded exponential backoff (`max_429_retries = 3`), eliminating 429 errors in later runs (`errors = 0` in `190356.json`).

### Mistake 2: `max_tokens = 512` Truncation Causing `HTTP 400 json_validate_failed` (`output/stage4_live_20261209_185504.json`)
- **Observed failure:** `s4_calc_01` (Bayes' theorem) failed with `ProviderError: LLM provider 'groq' returned HTTP 400 ... "code": "json_validate_failed", "failed_generation": ""`.
- **Root cause:** Reasoning-heavy models consumed most of the 512-token output budget internally before closing the structured `response_format={"type": "json_object"}` payload, causing Groq's server-side JSON validator to reject the truncated response.
- **Fix & outcome:** Increased `max_tokens` from `512` to `1024` in `answer_question()` (`src/answer.py`). `s4_calc_01` immediately succeeded in subsequent runs (`185956.json` and `190356.json`).

### Mistake 3: Softmax Dual-Token Parsing & Parenthetical Rounded Percentages (`s4_calc_05`)
- **Observed failure (two stages):**
  - First, in `stage4_live_20261209_185504.json` and `185956.json`, the LLM wrote `"0.659 (≈66%), 0.242 (≈24%), and 0.099 (≈10%)"` and `_score_softmax_list()` raised `GroundingVerificationError: softmax_mismatch: got=[0.24, 0.099, 0.1]`. `_collapse_dual_tokens()` had paired `"66%"` with `"0.242"` across list separators, corrupting the extracted 3-element vector. After fixing `src/calculate.py` to evaluate parenthetical vectors separately from main-text vectors, that crash disappeared.
  - Second, in `stage4_live_20261209_190356.json`, the LLM reversed the formatting: `"probabilities of about 66%, 24%, and 10% (more precisely 0.659, 0.242, 0.099)"`. Here the 3 coarse rounded percentages appeared outside parentheses while the 3 precise decimals sat inside parentheses. `_score_softmax_list()` validated that `(0.659, 0.242, 0.099)` were consistent within `0.015`, then returned `main_vals = [0.66, 0.24, 0.1]` to preserve the strict outer values—failing `tol = 0.002` because `|0.24 - 0.242433| = 0.002433 > 0.002`.
- **Status:** The crash is fixed; the reversed `"coarse outside, precise inside parentheses"` scoring quirk remains an open documented limitation in `stage4_live_20261209_190356.json`.

### Mistake 4: Bare Calculation Answer Without Working (Initial Live Mr. X Q3) & Keyword-Eval Brittleness
- **Observed failure:** On initial live testing (`"House-price model: 70 m2, 5 years old. Price?"`), the model returned only `"$179,500"` — numerically right but violating Requirement #6 ("show the working"). Separately, live qualitative evaluation produced 7 literal substring mismatches (`8/15` automated) when the LLM emitted Unicode non-breaking hyphens (`U+2011`) or valid paraphrases.
- **Root cause:** `build_grounded_prompts()` gave an example `"e.g., $179,500 or 179.5 thousand dollars"` that nudged terse responses to omit derivation steps, while `src/eval_stage4.py` uses raw `kw.lower() in answer.lower()` checks.
- **Fix & outcome:** Updated `build_grounded_prompts()` (`src/answer.py`) and added unit regression `test_build_grounded_prompts_enforces_show_working_when_calc_present`. Re-running Q3 live via both CLI and `POST /ask` now yields full formula, substitution, intermediate products, `179.5 thousand dollars`, and `$179,500`. Literal keyword-match brittleness remains documented openly above.


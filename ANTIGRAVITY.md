# Project handoff

Act as a Python engineering partner. Explain each change to the candidate in English, with commands and filenames. Code and project documentation should use English. Work in the open NidusLab folder. Preserve the existing extractor and its regression tests. Inspect the task in reference/ and the code before editing. The textbook in data/ is the sole answer source. Do not index the task PDF, test fixtures, AI notes or README.

## Stage 1 verification

Check for a working Python 3.12 environment. Reuse .venv or create it locally and use its Python executable. Follow README.md to install the pinned dependency, regenerate output and run all 14 tests. If something fails, diagnose the problem and report the real result. Keep the original input PDFs intact. Never commit credentials, push code or call paid services as part of these local checks.

## Stage 2 to implement next

1. Add src/chunk.py and tests/test_chunking.py. Read output/records.json. Preserve source record IDs, section, original PDF page, type, label, and associated asset paths. Carry forward any model, paths, equation, columns and rows fields. Use deterministic chunk IDs and UTF-8 JSONL.
2. Treat each table, figure, formula and worked example as an indivisible record even above the size target. Include the section and label in searchable text. Keep the row-to-column relationship for every table. Avoid indexing raw pages again.
3. For ordinary prose, start with a target of about 200 words to group related short paragraphs without crossing a page or section. Use whole sentences where possible and avoid duplicating short paragraphs unnecessarily. Keep a page boundary explicit and store adjacent source IDs for paragraphs that continue onto the next page. Keep exercises separate from explanatory text. Document the choice and revisit it after retrieval tests.
4. Output output/chunks.jsonl using python -m src.chunk. Test that all source IDs remain traceable, chunk IDs are stable across runs and all 15 tables, 18 figures, four numbered equations and ten worked examples survive whole. Verify that the house-price example remains distinct from the graph. Report actual counts and at least one chunk of each type with its source.
5. Run the full test suite, update README and AI_USAGE with actual work, and summarize what is still untested. Do not fabricate a test outcome or personal authorship.

## Roadmap for subsequent work

- Retrieval. Use a local embedding model and a persistent vector index such as FAISS, plus optional BM25. Benchmark retrieval of relevant evidence, including unseen paraphrases, before adding generation.
- Answering. Use only retrieved sources. Compute supported arithmetic in Python using safe, named functions and show work and units. Correct false premises with evidence. When unsupported, state the book does not supply the answer and return an empty sources array. Do not hard-code test answers.
- FastAPI. Implement POST /ask accepting {"question":"..."} and returning {"answer":"...", "sources":[{"section":"7.1 Decision Trees","page":33,"type":"figure","label":"Figure 7.1.1"}]}. Keep label empty for formula and text. Validate blank input and handle file, index and model failures separately from unsupported questions. Use environment variables for keys.
- Evaluation and delivery. Run at least 4 questions each on text, tables, figures, calculations and unsupported topics. Count correct answers, inspect citations, log genuine errors and analyze at least three actual failures, including earlier iterations if clearly marked. Produce the required README.md, ARCHITECTURE.md, TEST_REPORT.md and AI_USAGE.md. Prepare a private GitHub repository and a 3–5 minute video covering a table, a figure and a calculation. The candidate controls publication and submission.


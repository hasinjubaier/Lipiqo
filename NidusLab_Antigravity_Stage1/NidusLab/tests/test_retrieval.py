"""Automated verification and regression tests for Stage 3 embedding and hybrid retrieval."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.benchmark import EVAL_MODES, run_benchmark
from src.index import (
    DEFAULT_MODEL,
    DEFAULT_OUT,
    assess_model_compatibility,
    build_indices,
    load_chunks_jsonl,
    tokenize_lexical,
)
from src.retrieve import HybridRetriever, validate_citation_integrity

ROOT = Path(__file__).resolve().parents[1]


class RetrievalPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks, cls.chunks_sha = load_chunks_jsonl(DEFAULT_OUT / "chunks.jsonl")
        cls.records = json.loads((DEFAULT_OUT / "records.json").read_text(encoding="utf-8"))
        cls.records_by_id = {r["id"]: r for r in cls.records}
        cls.retriever = HybridRetriever(out_dir=DEFAULT_OUT, local_files_only=True)
        cls.index_report = json.loads((DEFAULT_OUT / "index_report.json").read_text(encoding="utf-8"))
        cls.benchmark_report = json.loads((DEFAULT_OUT / "retrieval_benchmark.json").read_text(encoding="utf-8"))

    def test_model_compatibility_and_truncation_detection(self):
        # Confirm persisted index report reflects zero truncation on selected BGE model
        # while catching silent tail truncation on 256-token all-MiniLM-L6-v2.
        tv = self.index_report["token_validation"]
        self.assertEqual(self.index_report["selected_model"], DEFAULT_MODEL)
        self.assertEqual(tv["total_chunks"], 166)
        self.assertEqual(tv["truncated_count"], 0)
        self.assertTrue(tv["zero_truncation"])
        self.assertLessEqual(tv["max_tokens"], tv["max_seq_length"])
        self.assertTrue(self.index_report["truncation_probe"]["tail_preserved_in_embedding"])

        assessment = assess_model_compatibility(self.chunks)
        by_name = {item["model_name"]: item for item in assessment}
        minilm = by_name["sentence-transformers/all-MiniLM-L6-v2"]
        bge = by_name[DEFAULT_MODEL]

        self.assertTrue(minilm["compatible"])
        self.assertEqual(minilm["token_validation"]["truncated_count"], 2)
        self.assertFalse(minilm["truncation_probe"]["tail_preserved_in_embedding"])
        self.assertEqual(minilm["truncation_probe"]["tail_l2_diff"], 0.0)
        self.assertFalse(minilm["recommended"])

        self.assertTrue(bge["compatible"])
        self.assertTrue(bge["all_finite"])
        self.assertAlmostEqual(bge["min_l2_norm"], 1.0, places=5)
        self.assertAlmostEqual(bge["max_l2_norm"], 1.0, places=5)
        self.assertEqual(bge["token_validation"]["truncated_count"], 0)
        self.assertTrue(bge["truncation_probe"]["tail_preserved_in_embedding"])
        self.assertTrue(bge["recommended"])

        # Strict index build rejects truncating models when fail_on_truncation=True.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            shutil.copy2(DEFAULT_OUT / "chunks.jsonl", tdir / "chunks.jsonl")
            with self.assertRaisesRegex(ValueError, "truncates"):
                build_indices(
                    chunks_path=tdir / "chunks.jsonl",
                    out_dir=tdir,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    run_compatibility_assessment=False,
                    fail_on_truncation=True,
                    local_files_only=True,
                )

    def test_persistent_faiss_roundtrip_and_stale_index_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            shutil.copy2(DEFAULT_OUT / "chunks.jsonl", tdir / "chunks.jsonl")
            report = build_indices(
                chunks_path=tdir / "chunks.jsonl",
                out_dir=tdir,
                model_name=DEFAULT_MODEL,
                run_compatibility_assessment=False,
                fail_on_truncation=True,
                local_files_only=True,
            )
            self.assertEqual(report["faiss_persistence"]["ntotal"], 166)
            self.assertEqual(report["faiss_persistence"]["dimension"], 384)
            self.assertTrue(report["faiss_persistence"]["reload_ids_match"])
            self.assertLessEqual(report["faiss_persistence"]["reload_max_score_diff"], 1e-6)

            reloaded = HybridRetriever(out_dir=tdir, local_files_only=True)
            q = "Which algorithms are slow to scale to big data?"
            h1 = self.retriever.search(q, top_k=5, mode="semantic")
            h2 = reloaded.search(q, top_k=5, mode="semantic")
            self.assertEqual([x["chunk_id"] for x in h1], [x["chunk_id"] for x in h2])
            for a, b in zip(h1, h2):
                self.assertAlmostEqual(a["score"], b["score"], places=5)

            # Corrupt/stale chunks SHA detection.
            meta_path = tdir / "index_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["chunks_jsonl_sha256"] = "0" * 64
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Stale index_meta.json"):
                HybridRetriever(out_dir=tdir, local_files_only=True)

        with self.assertRaises(ValueError):
            self.retriever.search("   ")
        with self.assertRaises(ValueError):
            self.retriever.search("valid", mode="unknown_mode")

    def test_lexical_tokenization_preserves_technical_terms(self):
        tokens = tokenize_lexical("In Figure 7.1.1, debt ratio 0.45 and k-NN (k=15, AUC=0.95) give no or yes.")
        for expected in ("figure", "7.1.1", "0.45", "k-nn", "k=15", "15", "0.95", "no", "yes"):
            self.assertIn(expected, tokens)

    def test_rrf_fusion_determinism_and_formula(self):
        q = "Between L1 and L2 regularisation, which sets weights to zero?"
        r1 = self.retriever.search(q, top_k=5, mode="hybrid_rrf")
        r2 = self.retriever.search(q, top_k=5, mode="hybrid_rrf")
        self.assertEqual(r1, r2)

        for hit in r1:
            expected_rrf = 0.0
            if hit["semantic_rank"] is not None:
                expected_rrf += 1.0 / (60 + hit["semantic_rank"])
            if hit["lexical_rank"] is not None:
                expected_rrf += 1.0 / (60 + hit["lexical_rank"])
            self.assertAlmostEqual(hit["score"], expected_rrf, places=6)

    def test_metadata_aware_filtering_and_disambiguation(self):
        # Hard filters isolate exact worked example on page 16 vs Figure 3.2.1.
        we_hits = self.retriever.search(
            "house price prediction model",
            top_k=3,
            mode="hybrid_metadata",
            filters={"page": 16, "subtype": "worked_example"},
        )
        self.assertEqual(len(we_hits), 1)
        self.assertEqual(we_hits[0]["citation"]["type"], "formula")
        self.assertIn("model", we_hits[0]["metadata"])

        # Hard filter for tables only.
        tab_hits = self.retriever.search(
            "bagging versus boosting",
            top_k=3,
            mode="hybrid_metadata",
            filters={"type": "table"},
        )
        self.assertTrue(tab_hits)
        self.assertTrue(all(h["citation"]["type"] == "table" for h in tab_hits))
        self.assertEqual(tab_hits[0]["citation"]["label"], "Table 7.2.1")

        # Non-exercise query downweights Exercises (p19) relative to primary answer (p18/p16).
        ans_hits = self.retriever.search(
            "Explain why lasso can be used for feature selection but ridge cannot",
            top_k=3,
            mode="hybrid_metadata",
        )
        self.assertNotEqual(ans_hits[0]["metadata"]["subtype"], "exercise")
        self.assertIn(ans_hits[0]["citation"]["page"], (18,))

        # Explicit exercise query can still retrieve Exercise 3.1.
        ex_hits = self.retriever.search("Exercise 3.1 house-price model 70 m2", top_k=3, mode="hybrid_metadata")
        self.assertTrue(any(h["metadata"]["subtype"] == "exercise" and h["citation"]["page"] == 19 for h in ex_hits))

    def test_citation_integrity_validation(self):
        hits = self.retriever.search("Loan tree: income above 40k, debt ratio 0.5", top_k=5, mode="hybrid_metadata")
        errs = validate_citation_integrity(
            hits,
            self.retriever.chunks_by_id,
            records_by_id=self.records_by_id,
            assets_root=DEFAULT_OUT,
        )
        self.assertEqual(errs, [])

        # Tampered citations must fail validation.
        bad_page = json.loads(json.dumps(hits))
        bad_page[0]["citation"]["page"] = 29
        self.assertTrue(validate_citation_integrity(bad_page, self.retriever.chunks_by_id))

        bad_label = json.loads(json.dumps(hits))
        bad_label[0]["citation"]["label"] = ""
        self.assertTrue(validate_citation_integrity(bad_label, self.retriever.chunks_by_id))

    def test_retrieval_regression_evidence_items(self):
        cases = [
            ("Which algorithms are slow to scale to big data?", 47, "table", "Table A.1.1"),
            ("Loan tree: income above 40k, debt ratio 0.5. Approve?", 33, "figure", "Figure 7.1.1"),
            ("Does ridge regression set weights to exactly zero?", 18, "table", "Table 3.5.1"),
            ("What is Equation 3.1.1 for a linear model?", 15, "formula", ""),
            ("ROC curve AUC for logistic regression and k-NN", 27, "figure", "Figure 5.3.1"),
            ("Fully connected network layer sizes and 46 parameters", 39, "figure", "Figure 8.1.1"),
        ]
        for query, page, rtype, label in cases:
            with self.subTest(query=query):
                hits = self.retriever.search(query, top_k=3, mode="hybrid_metadata")
                self.assertTrue(
                    any(
                        h["citation"]["page"] == page
                        and h["citation"]["type"] == rtype
                        and h["citation"]["label"] == label
                        for h in hits[:2]
                    ),
                    f"Missing expected ({page}, {rtype}, {label!r}) in top 2 for {query!r}: {hits[:2]}",
                )

        # Page 16 house-price model must appear in top 2 (with model weights intact) and remain distinct from Figure 3.2.1.
        hp_hits = self.retriever.search("House-price model: 70 m², 5 years old. Price?", top_k=3, mode="hybrid_metadata")
        hp_chunk = next(h for h in hp_hits if "model" in h["metadata"])
        self.assertEqual(hp_chunk["citation"]["page"], 16)
        self.assertEqual(hp_chunk["citation"]["type"], "formula")
        m = hp_chunk["metadata"]["model"]
        self.assertAlmostEqual((m["intercept"] + 70 * m["area_m2"] + 5 * m["age_years"]) * 1000, 179500.0)

    def test_benchmark_modes_and_quality_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for fname in ("chunks.jsonl", "faiss.index", "index_meta.json", "bm25_corpus.json", "records.json"):
                shutil.copy2(DEFAULT_OUT / fname, tdir / fname)
            shutil.copytree(DEFAULT_OUT / "assets", tdir / "assets")
            rep = run_benchmark(out_dir=tdir, save_report=True)

        self.assertEqual(rep["question_count"], 28)
        self.assertEqual(rep["modes_compared"], list(EVAL_MODES))
        self.assertTrue(rep["citation_integrity_passed"])
        self.assertEqual(rep["citation_errors"], [])

        # Confirm persisted output/retrieval_benchmark.json matches metrics deterministically.
        for mode in EVAL_MODES:
            self.assertEqual(
                rep["summary_by_mode"][mode]["overall"],
                self.benchmark_report["summary_by_mode"][mode]["overall"],
            )

        hyb = rep["summary_by_mode"]["hybrid_metadata"]["overall"]
        lex = rep["summary_by_mode"]["lexical"]["overall"]
        sem = rep["summary_by_mode"]["semantic"]["overall"]

        self.assertGreaterEqual(hyb["hit@1"], 0.80)
        self.assertEqual(hyb["hit@3"], 1.0)
        self.assertEqual(hyb["hit@5"], 1.0)
        self.assertGreaterEqual(hyb["recall@5"], 0.95)
        self.assertGreaterEqual(hyb["mrr"], 0.90)
        # Hybrid metadata improves MRR over both single-leg baselines.
        self.assertGreater(hyb["mrr"], lex["mrr"])
        self.assertGreater(hyb["mrr"], sem["mrr"])

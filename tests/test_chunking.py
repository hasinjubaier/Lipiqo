"""Automated verification tests for deterministic chunking and validation."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.chunk import (
    ROOT,
    _validate_and_analyze_chunks,
    build_chunks,
    chunk_corpus,
    split_sentences_with_offsets,
)
from src.extract import BOOK, extract


def _make_text_record(
    rid: str,
    page: int,
    section: str,
    text: str,
    y0: float = 100.0,
    reading_order: int | None = None,
    kind: str | None = None,
) -> dict:
    rec: dict = {
        "id": rid,
        "page": page,
        "section": section,
        "type": "text",
        "label": "",
        "text": text,
        "bbox": [50.0, y0, 450.0, y0 + 20.0],
    }
    if reading_order is not None:
        rec["reading_order"] = reading_order
    if kind is not None:
        rec["kind"] = kind
    return rec


class ChunkingPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        extract(BOOK, cls.work)
        cls.records = json.loads((cls.work / "records.json").read_text(encoding="utf-8"))
        cls.chunks, cls.report = chunk_corpus(
            records_path=cls.work / "records.json",
            out_dir=cls.work,
            pages_path=cls.work / "pages.json",
            target_words=200,
        )
        cls.chunk_lines = (cls.work / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        cls.chunks_by_id = {c["chunk_id"]: c for c in cls.chunks}
        cls.named_chunks = {c["label"]: c for c in cls.chunks if c["label"]}

    def test_cli_extract_and_chunk_succeed_from_project_root(self):
        with tempfile.TemporaryDirectory() as cli_tmp:
            cli_dir = Path(cli_tmp)
            proc_ext = subprocess.run(
                [sys.executable, "-m", "src.extract", "--out", str(cli_dir)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ext.returncode, 0, proc_ext.stderr)
            proc_chk = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.chunk",
                    "--records",
                    str(cli_dir / "records.json"),
                    "--pages",
                    str(cli_dir / "pages.json"),
                    "--out",
                    str(cli_dir),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_chk.returncode, 0, proc_chk.stderr)

        proc = subprocess.run(
            [sys.executable, "-m", "src.chunk"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        chunks_path = ROOT / "output" / "chunks.jsonl"
        report_path = ROOT / "output" / "chunking_report.json"
        self.assertTrue(chunks_path.exists())
        self.assertTrue(report_path.exists())
        lines = chunks_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(self.chunks))
        joined = "\n".join(lines)
        self.assertNotIn("Niduslab Learning Series", joined)
        self.assertNotIn("Home Task", joined)

    def test_source_ids_accounted_and_unique_chunk_ids(self):
        source_ids = [r["id"] for r in self.records]
        self.assertEqual(len(source_ids), len(set(source_ids)))
        represented = [rid for c in self.chunks for rid in c["source_record_ids"]]
        self.assertEqual(set(represented), set(source_ids))
        self.assertEqual(len(self.chunks_by_id), len(self.chunks))
        self.assertEqual(self.report["coverage"]["id_coverage"], 1.0)
        self.assertEqual(self.report["validation"]["missing_source_ids"], [])
        self.assertEqual(self.report["validation"]["unknown_source_ids"], [])

    def test_text_reconstruction_and_drop_duplication_detection(self):
        self.assertEqual(self.report["coverage"]["text_coverage"], 1.0)
        self.assertEqual(self.report["coverage"]["reconstructed_exact_records"], len(self.records))

        # Reconstruct every source record directly from chunk text slices via spans.
        rec_by_id = {r["id"]: r for r in self.records}
        slices_by_rec: dict[str, list[tuple[int, int, str]]] = {rid: [] for rid in rec_by_id}
        for chk in self.chunks:
            for sp in chk["metadata"]["spans"]:
                seg = chk["text"][sp["chunk_start"] : sp["chunk_end"]]
                slices_by_rec[sp["record_id"]].append((sp["source_start"], sp["source_end"], seg))

        for rid, rec in rec_by_id.items():
            parts = sorted(slices_by_rec[rid], key=lambda item: item[0])
            rebuilt = ""
            prev_end = 0
            for s_start, s_end, seg in parts:
                if prev_end > 0 and s_start > prev_end:
                    rebuilt += rec["text"][prev_end:s_start]
                rebuilt += seg
                prev_end = s_end
            self.assertEqual(rebuilt, rec["text"], f"Reconstruction mismatch for {rid}")

        # Verify that dropping or duplicating a middle passage in a split paragraph is caught.
        long_text = " ".join(
            f"Sentence number {i} explains model validation with coefficient {i}.25 clearly."
            for i in range(1, 35)
        )
        long_rec = _make_text_record("p01-0001", 1, "1.1 Test", long_text)
        split_chunks = build_chunks([long_rec], target_words=100)
        self.assertGreaterEqual(len(split_chunks), 3)

        # Drop middle chunk's span content by omitting the middle chunk.
        with self.assertRaises(ValueError):
            _validate_and_analyze_chunks([split_chunks[0], split_chunks[-1]], [long_rec])

        # Duplicate a span across two chunks.
        dup_chunks = [json.loads(json.dumps(c)) for c in split_chunks]
        dup_chunks[1]["metadata"]["spans"].append(dup_chunks[0]["metadata"]["spans"][0])
        with self.assertRaises(ValueError):
            _validate_and_analyze_chunks(dup_chunks, [long_rec])

    def test_schema_pages_sections_labels_assets_and_links(self):
        required_keys = {"chunk_id", "source_record_ids", "text", "section", "page", "type", "label", "metadata"}
        for raw_line in self.chunk_lines:
            chk = json.loads(raw_line)
            self.assertEqual(set(chk.keys()), required_keys)
            self.assertIn(chk["type"], ("text", "table", "figure", "formula"))
            self.assertTrue(isinstance(chk["page"], int) and 1 <= chk["page"] <= 48)
            self.assertTrue(chk["section"].strip())
            self.assertTrue(chk["text"].strip())
            self.assertTrue(chk["source_record_ids"])
            if chk["type"] in ("table", "figure"):
                self.assertTrue(chk["label"].strip())
                asset_path = self.work / chk["metadata"]["asset"]
                self.assertTrue(asset_path.exists())
                self.assertTrue(asset_path.read_bytes().startswith(b"\x89PNG"))
            else:
                self.assertEqual(chk["label"], "")

            meta = chk["metadata"]
            for link_key in (
                "prev_chunk_id",
                "next_chunk_id",
                "prev_in_section_chunk_id",
                "next_in_section_chunk_id",
                "continues_from_chunk_id",
                "continues_to_chunk_id",
            ):
                target = meta[link_key]
                if target is not None:
                    self.assertIn(target, self.chunks_by_id)

        self.assertIsNone(self.chunks[0]["metadata"]["prev_chunk_id"])
        self.assertIsNone(self.chunks[-1]["metadata"]["next_chunk_id"])
        for i in range(len(self.chunks) - 1):
            self.assertEqual(self.chunks[i]["metadata"]["next_chunk_id"], self.chunks[i + 1]["chunk_id"])
            self.assertEqual(self.chunks[i + 1]["metadata"]["prev_chunk_id"], self.chunks[i]["chunk_id"])

    def test_protected_tables_figures_equations_and_worked_examples_intact(self):
        tables = [c for c in self.chunks if c["type"] == "table"]
        figures = [c for c in self.chunks if c["type"] == "figure"]
        equations = [c for c in self.chunks if c["metadata"]["subtype"] == "numbered_equation"]
        examples = [c for c in self.chunks if c["metadata"]["subtype"] == "worked_example"]

        self.assertEqual(len(tables), 15)
        self.assertEqual(sum(len(t["metadata"]["rows"]) for t in tables), 71)
        self.assertEqual(len(figures), 18)
        self.assertEqual(len(equations), 4)
        self.assertEqual(len(examples), 10)
        self.assertEqual(self.report["chunks"]["worked_example_subtype_count"], 10)

        # Verify source structured fields match chunks verbatim.
        src_by_id = {r["id"]: r for r in self.records}
        for chk in tables + figures + equations + examples:
            self.assertEqual(len(chk["source_record_ids"]), 1)
            src = src_by_id[chk["source_record_ids"][0]]
            for field in ("caption", "asset", "columns", "rows", "paths", "equation", "model", "unit", "kind"):
                if field in src:
                    self.assertEqual(chk["metadata"][field], src[field])

        # House-price example is a single formula chunk with subtype=worked_example (no duplicate copy).
        house_chunks = [c for c in self.chunks if "model" in c["metadata"]]
        self.assertEqual(len(house_chunks), 1)
        self.assertEqual(house_chunks[0]["type"], "formula")
        self.assertEqual(house_chunks[0]["metadata"]["subtype"], "worked_example")

    def test_page_specific_regression_checks(self):
        # PDF 47, Table A.1.1
        ta11 = self.named_chunks["Table A.1.1"]
        self.assertEqual(ta11["page"], 47)
        self.assertEqual(len(ta11["metadata"]["rows"]), 8)
        self.assertEqual(len(ta11["metadata"]["columns"]), 5)
        scale_col = ta11["metadata"]["columns"].index("Scales to big data")
        need_col = ta11["metadata"]["columns"].index("Needs scaling")
        self.assertNotEqual(scale_col, need_col)
        slow_algos = [r[0] for r in ta11["metadata"]["rows"] if r[scale_col] == "slow"]
        self.assertEqual(slow_algos, ["k-nearest neighbours", "Kernel SVM"])

        # PDF 33, Figure 7.1.1
        f711 = self.named_chunks["Figure 7.1.1"]
        self.assertEqual(f711["page"], 33)
        self.assertEqual(f711["section"], "7.1 Decision Trees")
        path_map = {tuple(s["answer"] for s in p["steps"]): p["outcome"] for p in f711["metadata"]["paths"]}
        self.assertEqual(
            path_map,
            {("yes", "yes"): "Reject", ("yes", "no"): "Approve", ("no", "yes"): "Approve", ("no", "no"): "Reject"},
        )
        self.assertIn("Debt ratio above 0.45?", f711["text"])

        # PDF 16: one-feature plot distinct from house-price worked example + calculations
        f321 = self.named_chunks["Figure 3.2.1"]
        self.assertEqual(f321["page"], 16)
        self.assertIn("y_hat = 1.91x + 3.43", f321["text"])
        self.assertNotIn("model", f321["metadata"])

        house = next(c for c in self.chunks if "model" in c["metadata"])
        self.assertEqual(house["page"], 16)
        m = house["metadata"]["model"]
        self.assertEqual(house["metadata"]["unit"], "thousands of dollars")
        price_70_5 = (m["intercept"] + m["area_m2"] * 70 + m["age_years"] * 5) * 1000
        price_100_20 = (m["intercept"] + m["area_m2"] * 100 + m["age_years"] * 20) * 1000
        self.assertAlmostEqual(price_70_5, 179500.0)
        self.assertAlmostEqual(price_100_20, 220000.0)

        # PDF 18, Table 3.5.1
        t351 = self.named_chunks["Table 3.5.1"]
        self.assertEqual(t351["page"], 18)
        zero_row = next(r for r in t351["metadata"]["rows"] if r[0] == "Sets weights exactly to zero")
        cells = dict(zip(t351["metadata"]["columns"], zero_row))
        self.assertEqual((cells["Ridge"], cells["Lasso"]), ("no", "yes"))

        # PDF 15 Equation 3.1.1 vs PDF 19 Exercise 3.1
        eq311 = next(c for c in self.chunks if c["metadata"].get("equation") == "3.1.1")
        self.assertEqual(eq311["page"], 15)
        self.assertEqual(eq311["section"], "3.1 The Linear Model")
        ex31 = next(c for c in self.chunks if c["page"] == 19 and "3.1 Using the house-price model" in c["text"])
        self.assertEqual(ex31["metadata"]["subtype"], "exercise")
        self.assertTrue(ex31["section"].startswith("Exercises"))

        # PDF 27 Figure 5.3.1 legend & PDF 39 Figure 8.1.1 layer sizes
        roc = self.named_chunks["Figure 5.3.1"]
        self.assertEqual(roc["page"], 27)
        for term in ("Logistic regression", "0.86", "k-NN", "k=15", "0.95", "random guessing"):
            self.assertIn(term.lower(), roc["text"].lower())

        net = self.named_chunks["Figure 8.1.1"]
        self.assertEqual(net["page"], 39)
        for term in ("3 → 4 → 4 → 2", "three inputs", "two hidden layers of four units", "two outputs", "46 parameters"):
            self.assertIn(term, net["text"])

    def test_prose_splitting_protects_decimals_abbreviations_equations_and_oversized_units(self):
        sample = (
            "Dr. Smith tested Fig. 7.1.1 at threshold 0.45. "
            "For example, e.g. G. James reports 1.91x + 3.43 gives 0.95 accuracy in the U.S. context. "
            "Recall Eq. (3.1.1) for y = w x + b. (3.1.1) "
            "Another sentence ends right at 0.50. Final sentence follows cleanly."
        )
        spans = split_sentences_with_offsets(sample)
        pieces = [sample[s:e] for s, e in spans]
        self.assertEqual(len(pieces), 5)
        self.assertIn("Dr. Smith", pieces[0])
        self.assertIn("Fig. 7.1.1", pieces[0])
        self.assertIn("0.45.", pieces[0])
        self.assertIn("e.g. G. James", pieces[1])
        self.assertIn("Eq. (3.1.1)", pieces[2])
        self.assertTrue(pieces[2].endswith("(3.1.1)"))
        self.assertEqual(pieces[3], "Another sentence ends right at 0.50.")
        self.assertEqual(pieces[4], "Final sentence follows cleanly.")

        # Oversized indivisible single sentence in prose (> target_words) is allowed with recorded reason.
        long_single = " ".join(["word"] * 235) + "."
        recs = [
            _make_text_record("p01-0001", 1, "1.1 Intro", "Short lead-in sentence."),
            _make_text_record("p01-0002", 1, "1.1 Intro", long_single),
        ]
        chunks = build_chunks(recs, target_words=200)
        self.assertEqual(len(chunks), 2)
        self.assertFalse(chunks[0]["metadata"]["oversized"])
        self.assertTrue(chunks[1]["metadata"]["oversized"])
        self.assertEqual(chunks[1]["metadata"]["oversized_reason"], "single_sentence_exceeds_target_words")

    def test_repeated_text_and_reading_order_and_boundary_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            records_file = tdir / "records.json"
            # Intentionally place Table 1.2.1 before prose in JSON array even though bbox y0 puts prose first,
            # and include repeated text across two distinct records plus summary and exercise boundaries.
            payload = [
                {
                    "id": "p01-0002",
                    "page": 1,
                    "section": "1.1 Intro",
                    "type": "table",
                    "label": "Table 1.1.1",
                    "caption": "Toy table",
                    "columns": ["A", "B"],
                    "rows": [["1", "2"]],
                    "text": "Toy table\nA = 1 | B = 2",
                    "asset": "assets/table_1.1.1.png",
                    "bbox": [30.0, 200.0, 475.0, 280.0],
                    "reading_order": 2,
                },
                _make_text_record("p01-0001", 1, "1.1 Intro", "Repeated notice for learners.", y0=80.0, reading_order=1),
                _make_text_record("p01-0003", 1, "Chapter Summary — Intro", "• Summary point.", y0=320.0, reading_order=3),
                _make_text_record("p01-0004", 1, "Exercises — Intro", "1.1 Exercise question.", y0=400.0, reading_order=4),
                _make_text_record("p02-0005", 2, "1.2 Next", "Repeated notice for learners.", y0=80.0, reading_order=1),
            ]
            records_file.write_text(json.dumps(payload), encoding="utf-8")
            chunks, report = chunk_corpus(records_file, tdir, pages_path=None, target_words=200)
            self.assertEqual(len(chunks), 5)
            # Visual order respected: p01-0001 precedes Table 1.1.1 despite JSON order.
            self.assertEqual(chunks[0]["source_record_ids"], ["p01-0001"])
            self.assertEqual(chunks[1]["label"], "Table 1.1.1")
            # Summary and exercise remain separate subtypes and chunks.
            self.assertEqual(chunks[2]["metadata"]["subtype"], "chapter_summary")
            self.assertEqual(chunks[3]["metadata"]["subtype"], "exercise")
            # Intentional repeat kept for both distinct citations and reported.
            self.assertEqual(chunks[0]["text"].split("\n", 1)[1], chunks[4]["text"].split("\n", 1)[1])
            self.assertNotEqual(chunks[0]["chunk_id"], chunks[4]["chunk_id"])
            self.assertEqual(report["duplicates"]["intentional_repeated_text_group_count"], 1)
            self.assertEqual(report["duplicates"]["accidental_duplicate_spans"], 0)

        # Verify cross-page continuations in the textbook stay on their original pages and link explicitly.
        cont_pairs = [
            (c["page"], self.chunks_by_id[c["metadata"]["continues_to_chunk_id"]]["page"])
            for c in self.chunks
            if c["metadata"]["continues_to_chunk_id"] is not None
        ]
        self.assertEqual(cont_pairs, [(6, 7), (26, 27), (30, 31), (31, 32), (33, 34), (34, 35), (35, 36), (44, 45)])

    def test_invalid_inputs_fail_and_preserve_existing_outputs(self):
        valid_rec = _make_text_record("p01-0001", 1, "1.1 Intro", "Valid text.")
        bad_cases = [
            ("empty_file", ""),
            ("malformed_json", "{not valid json"),
            ("empty_list", "[]"),
            ("empty_text", json.dumps([{**valid_rec, "text": "   "}])),
            ("bad_page_zero", json.dumps([{**valid_rec, "page": 0}])),
            ("bad_page_49", json.dumps([{**valid_rec, "page": 49}])),
            ("bad_page_bool", json.dumps([{**valid_rec, "page": True}])),
            ("bad_type", json.dumps([{**valid_rec, "type": "audio"}])),
            ("duplicate_id", json.dumps([valid_rec, {**valid_rec, "page": 2}])),
            ("text_with_label", json.dumps([{**valid_rec, "label": "Figure 1.1.1"}])),
            (
                "table_missing_label",
                json.dumps([{
                    "id": "p01-0001",
                    "page": 1,
                    "section": "1.1",
                    "type": "table",
                    "label": "",
                    "caption": "Cap",
                    "columns": ["A"],
                    "rows": [["1"]],
                    "text": "Cap\nA = 1",
                    "asset": "assets/t.png",
                }]),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            good_records = tdir / "records.json"
            good_records.write_text(json.dumps([valid_rec]), encoding="utf-8")
            chunk_corpus(good_records, tdir, pages_path=None)
            good_jsonl_bytes = (tdir / "chunks.jsonl").read_bytes()
            good_report_bytes = (tdir / "chunking_report.json").read_bytes()

            for name, content in bad_cases:
                bad_file = tdir / f"bad_{name}.json"
                bad_file.write_text(content, encoding="utf-8")
                with self.subTest(case=name):
                    with self.assertRaises((ValueError, KeyError)):
                        chunk_corpus(bad_file, tdir, pages_path=None)
                    self.assertEqual((tdir / "chunks.jsonl").read_bytes(), good_jsonl_bytes)
                    self.assertEqual((tdir / "chunking_report.json").read_bytes(), good_report_bytes)

            with self.subTest(case="missing_file"):
                with self.assertRaises(FileNotFoundError):
                    chunk_corpus(tdir / "does_not_exist.json", tdir, pages_path=None)
                self.assertEqual((tdir / "chunks.jsonl").read_bytes(), good_jsonl_bytes)

            with self.subTest(case="invalid_pages_json"):
                bad_pages = tdir / "bad_pages.json"
                bad_pages.write_text("{corrupt", encoding="utf-8")
                with self.assertRaises(ValueError):
                    chunk_corpus(good_records, tdir, pages_path=bad_pages)
                self.assertEqual((tdir / "chunks.jsonl").read_bytes(), good_jsonl_bytes)
                self.assertEqual((tdir / "chunking_report.json").read_bytes(), good_report_bytes)

    def test_reproducibility_two_runs_identical_and_report_fields_complete(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            out1, out2 = Path(tmp1), Path(tmp2)
            chunks1, rep1 = chunk_corpus(self.work / "records.json", out1, pages_path=self.work / "pages.json")
            chunks2, rep2 = chunk_corpus(self.work / "records.json", out2, pages_path=self.work / "pages.json")
            bytes1 = (out1 / "chunks.jsonl").read_bytes()
            bytes2 = (out2 / "chunks.jsonl").read_bytes()
            self.assertEqual(bytes1, bytes2)
            self.assertEqual([c["chunk_id"] for c in chunks1], [c["chunk_id"] for c in chunks2])
            self.assertEqual([c["source_record_ids"] for c in chunks1], [c["source_record_ids"] for c in chunks2])
            self.assertEqual(rep1["reproducibility"]["chunks_jsonl_sha256"], rep2["reproducibility"]["chunks_jsonl_sha256"])
            self.assertTrue(rep1["reproducibility"]["bytes_identical"])
            self.assertIn("processing_time_seconds", rep1["performance"])
            self.assertFalse(rep1["token_counts"]["available"])
            self.assertTrue(rep1["token_counts"]["reason"])
            self.assertEqual(set(rep1["word_counts"]["distribution"].keys()), {"1-50", "51-100", "101-150", "151-200", "201+"})

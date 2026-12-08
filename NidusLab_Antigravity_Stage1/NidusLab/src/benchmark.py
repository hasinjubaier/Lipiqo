"""Evaluate lexical, semantic, RRF, and metadata-aware retrieval on an independent benchmark."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .index import DEFAULT_OUT, _atomic_write_text
from .retrieve import HybridRetriever, validate_citation_integrity

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "tests" / "fixtures" / "retrieval_benchmark.json"
EVAL_MODES = ("lexical", "semantic", "hybrid_rrf", "hybrid_metadata")
EVAL_KS = (1, 3, 5, 10)


def _matches_target(hit: dict[str, Any], target: dict[str, Any]) -> bool:
    cit = hit["citation"]
    if cit["page"] != target["page"] or cit["type"] != target["type"]:
        return False
    if target.get("label", "") != cit["label"]:
        return False
    if target.get("section") and cit["section"] != target["section"]:
        return False
    req_rid = target.get("source_record_id")
    if req_rid and req_rid not in hit["source_record_ids"]:
        return False
    return True


def _score_query_results(
    hits: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    ks: tuple[int, ...] = EVAL_KS,
) -> dict[str, Any]:
    matched_rank_by_target: dict[int, int] = {}
    first_relevant_rank: int | None = None

    for rank_idx, hit in enumerate(hits, 1):
        for t_idx, target in enumerate(targets):
            if _matches_target(hit, target):
                if first_relevant_rank is None:
                    first_relevant_rank = rank_idx
                if t_idx not in matched_rank_by_target:
                    matched_rank_by_target[t_idx] = rank_idx

    metrics: dict[str, Any] = {
        "first_relevant_rank": first_relevant_rank,
        "mrr_at_10": round(1.0 / first_relevant_rank, 6) if (first_relevant_rank is not None and first_relevant_rank <= 10) else 0.0,
    }
    for k in ks:
        matched_within_k = sum(1 for r in matched_rank_by_target.values() if r <= k)
        metrics[f"hit@{k}"] = 1.0 if matched_within_k > 0 else 0.0
        metrics[f"recall@{k}"] = round(matched_within_k / len(targets), 6)
    return metrics


def _aggregate_metrics(rows: list[dict[str, Any]], ks: tuple[int, ...] = EVAL_KS) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    summary: dict[str, Any] = {"count": n}
    for k in ks:
        summary[f"hit@{k}"] = round(sum(r[f"hit@{k}"] for r in rows) / n, 4)
        summary[f"recall@{k}"] = round(sum(r[f"recall@{k}"] for r in rows) / n, 4)
    summary["mrr"] = round(sum(r["mrr_at_10"] for r in rows) / n, 4)
    return summary


def run_benchmark(
    out_dir: Path = DEFAULT_OUT,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    modes: tuple[str, ...] = EVAL_MODES,
    ks: tuple[int, ...] = EVAL_KS,
    save_report: bool = True,
) -> dict[str, Any]:
    """Run all retrieval modes over identical questions and return measured metrics."""
    out_dir = Path(out_dir)
    benchmark_path = Path(benchmark_path)
    fixture = json.loads(benchmark_path.read_text(encoding="utf-8"))
    questions = fixture["questions"]

    records_path = out_dir / "records.json"
    records_by_id = (
        {r["id"]: r for r in json.loads(records_path.read_text(encoding="utf-8"))}
        if records_path.exists()
        else None
    )
    assets_root = out_dir if (out_dir / "assets").exists() else None

    retriever = HybridRetriever(out_dir=out_dir)
    max_k = max(ks)

    mode_reports: dict[str, Any] = {}
    per_question_comparison: list[dict[str, Any]] = [
        {
            "id": q["id"],
            "category": q["category"],
            "style": q["style"],
            "question": q["question"],
            "expected_targets": q["expected_targets"],
            "modes": {},
        }
        for q in questions
    ]

    total_citation_errors: list[str] = []

    for mode in modes:
        t0 = time.perf_counter()
        all_rows: list[dict[str, Any]] = []
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_style: dict[str, list[dict[str, Any]]] = defaultdict(list)
        mode_citation_errors = 0

        for idx, q in enumerate(questions):
            hits = retriever.search(q["question"], top_k=max_k, mode=mode)
            cit_errs = validate_citation_integrity(
                hits,
                retriever.chunks_by_id,
                records_by_id=records_by_id,
                assets_root=assets_root,
            )
            if cit_errs:
                mode_citation_errors += len(cit_errs)
                total_citation_errors.extend(f"[{mode}/{q['id']}] {err}" for err in cit_errs)

            scored = _score_query_results(hits, q["expected_targets"], ks=ks)
            all_rows.append(scored)
            by_category[q["category"]].append(scored)
            by_style[q["style"]].append(scored)

            per_question_comparison[idx]["modes"][mode] = {
                **scored,
                "top_3": [
                    {
                        "rank": h["rank"],
                        "chunk_id": h["chunk_id"],
                        "page": h["citation"]["page"],
                        "type": h["citation"]["type"],
                        "label": h["citation"]["label"],
                        "section": h["citation"]["section"],
                        "subtype": h["metadata"]["subtype"],
                        "score": h["score"],
                    }
                    for h in hits[:3]
                ],
            }

        elapsed_s = time.perf_counter() - t0
        mode_reports[mode] = {
            "overall": _aggregate_metrics(all_rows, ks=ks),
            "by_category": {cat: _aggregate_metrics(rows, ks=ks) for cat, rows in sorted(by_category.items())},
            "by_style": {st: _aggregate_metrics(rows, ks=ks) for st, rows in sorted(by_style.items())},
            "citation_errors_count": mode_citation_errors,
            "latency_seconds": round(elapsed_s, 4),
            "mean_ms_per_query": round((elapsed_s / len(questions)) * 1000.0, 2),
        }

    report = {
        "benchmark_file": str(benchmark_path.relative_to(ROOT)) if benchmark_path.is_relative_to(ROOT) else benchmark_path.name,
        "benchmark_version": fixture.get("benchmark_version", "unknown"),
        "question_count": len(questions),
        "chunks_jsonl_sha256": retriever.meta["chunks_jsonl_sha256"],
        "embedding_model": retriever.meta["embedding_model"],
        "modes_compared": list(modes),
        "citation_integrity_passed": len(total_citation_errors) == 0,
        "citation_errors": total_citation_errors,
        "summary_by_mode": mode_reports,
        "per_question": per_question_comparison,
    }
    if save_report:
        _atomic_write_text(
            out_dir / "retrieval_benchmark.json",
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    args = parser.parse_args()
    try:
        report = run_benchmark(out_dir=args.out, benchmark_path=args.benchmark, save_report=True)
        print(f"Evaluated {report['question_count']} questions across {len(report['modes_compared'])} modes:")
        for mode, mdata in report["summary_by_mode"].items():
            ov = mdata["overall"]
            print(
                f"  {mode:16s} | Hit@1={ov['hit@1']:.3f} Hit@3={ov['hit@3']:.3f} Hit@5={ov['hit@5']:.3f} "
                f"| Recall@1={ov['recall@1']:.3f} Recall@3={ov['recall@3']:.3f} Recall@5={ov['recall@5']:.3f} "
                f"| MRR={ov['mrr']:.3f} | citations_ok={mdata['citation_errors_count'] == 0} "
                f"({mdata['mean_ms_per_query']:.1f} ms/q)"
            )
        print(f"Wrote {args.out / 'retrieval_benchmark.json'}")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()

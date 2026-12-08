"""Stage 4 evaluation runner for evidence selection, Python calculations, and optional live LLM QA."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from src.answer import answer_question, load_retriever, select_evidence, UNSUPPORTED_ANSWER
from src.calculate import plan_and_run_calculation
from src.llm import BaseLLMClient, load_llm_from_env

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FIXTURE = DEFAULT_ROOT / "tests" / "fixtures" / "stage4_eval_set.json"
DEFAULT_OUTPUT_REPORT = DEFAULT_ROOT / "output" / "stage4_eval_report.json"


def _source_key(src: dict[str, Any]) -> tuple[str, int, str, str]:
    return (
        str(src.get("section", "")),
        int(src.get("page", 0)),
        str(src.get("type", "")),
        str(src.get("label", "")),
    )


def evaluate_stage4(
    *,
    eval_path: Path = DEFAULT_EVAL_FIXTURE,
    out_dir: Path | None = None,
    llm: BaseLLMClient | None = None,
    live: bool = False,
) -> dict[str, Any]:
    """Run offline evidence-selection + calculation evaluation, plus optional live LLM QA."""
    fixture = json.loads(eval_path.read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = fixture["questions"]
    retriever = load_retriever(out_dir=out_dir) if out_dir else load_retriever()

    active_llm = llm if llm is not None else (load_llm_from_env() if live else None)

    per_question: list[dict[str, Any]] = []
    answerable_total = 0
    evidence_hit_count = 0
    calc_total = 0
    calc_match_count = 0
    live_supported_ok = 0
    live_citation_ok = 0
    live_content_ok = 0

    for item in questions:
        qid = item["id"]
        category = item["category"]
        supported_expected = bool(item["supported"])
        qtext = item["question"]

        selected, sel_diag = select_evidence(qtext, retriever)
        selected_ids = [c["chunk_id"] for c in selected]
        expected_ids = item.get("expected_chunk_ids", [])

        row: dict[str, Any] = {
            "id": qid,
            "category": category,
            "supported_expected": supported_expected,
            "selected_chunk_ids": selected_ids,
            "expanded_to_top5": sel_diag["expanded_to_top5"],
            "followed_links": sel_diag["followed_links"],
        }

        if supported_expected:
            answerable_total += 1
            hit = all(eid in selected_ids for eid in expected_ids)
            row["evidence_hit"] = hit
            if hit:
                evidence_hit_count += 1
        else:
            row["evidence_hit"] = None

        if category == "calculation":
            calc_total += 1
            calc_res = plan_and_run_calculation(qtext, selected)
            exp_calc = item.get("expected_calculation", {})
            calc_ok = False
            if calc_res is not None and calc_res.function_name == exp_calc.get("function_name"):
                tol = float(exp_calc.get("tolerance", 1e-3))
                if "result" in exp_calc:
                    target = exp_calc["result"]
                    if isinstance(target, list) and isinstance(calc_res.result, list) and len(target) == len(calc_res.result):
                        calc_ok = all(abs(float(a) - float(b)) <= tol for a, b in zip(calc_res.result, target))
                    elif isinstance(target, (int, float)) and isinstance(calc_res.result, (int, float)):
                        calc_ok = abs(float(calc_res.result) - float(target)) <= tol
                elif "precision" in exp_calc and isinstance(calc_res.result, dict):
                    calc_ok = (
                        abs(float(calc_res.result["precision"]) - float(exp_calc["precision"])) <= tol
                        and abs(float(calc_res.result["recall"]) - float(exp_calc["recall"])) <= tol
                    )
            row["calculation_matched"] = calc_ok
            row["calculation_function"] = calc_res.function_name if calc_res else None
            row["calculation_result"] = calc_res.result if calc_res else None
            if calc_ok:
                calc_match_count += 1

        if active_llm is not None:
            ans_diag: dict[str, Any] = {}
            resp = answer_question(qtext, retriever=retriever, llm=active_llm, diagnostics=ans_diag)
            row["live_response"] = resp
            if supported_expected:
                sup_ok = resp["answer"] != UNSUPPORTED_ANSWER and len(resp["sources"]) >= 1
                expected_keys = {_source_key(s) for s in item.get("expected_sources", [])}
                actual_keys = {_source_key(s) for s in resp["sources"]}
                cit_ok = bool(expected_keys & actual_keys)
                ans_low = resp["answer"].lower()
                kw_ok = all(kw.lower() in ans_low for kw in item.get("expected_keywords", []))
            else:
                sup_ok = resp["answer"] == UNSUPPORTED_ANSWER and resp["sources"] == []
                cit_ok = resp["sources"] == []
                kw_ok = resp["answer"] == UNSUPPORTED_ANSWER
            row["live_supported_ok"] = sup_ok
            row["live_citation_ok"] = cit_ok
            row["live_content_ok"] = kw_ok
            if sup_ok:
                live_supported_ok += 1
            if cit_ok:
                live_citation_ok += 1
            if kw_ok:
                live_content_ok += 1

        per_question.append(row)

    summary: dict[str, Any] = {
        "eval_version": fixture.get("eval_version", "stage4_v1"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "question_count": len(questions),
        "evaluation_mode": "live_llm" if active_llm is not None else "offline_evidence_and_calculation_only",
        "live_llm_verified": active_llm is not None,
        "offline_evidence_selection_recall": round(evidence_hit_count / max(1, answerable_total), 4),
        "offline_evidence_hits": f"{evidence_hit_count}/{answerable_total}",
        "offline_calculation_accuracy": round(calc_match_count / max(1, calc_total), 4),
        "offline_calculation_hits": f"{calc_match_count}/{calc_total}",
        "per_question": per_question,
    }
    if active_llm is not None:
        summary["live_supported_accuracy"] = round(live_supported_ok / max(1, len(questions)), 4)
        summary["live_citation_accuracy"] = round(live_citation_ok / max(1, len(questions)), 4)
        summary["live_keyword_accuracy"] = round(live_content_ok / max(1, len(questions)), 4)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Stage 4 grounded answering pipeline.")
    parser.add_argument("--live", action="store_true", help="Invoke configured LLM provider on all eval questions.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_REPORT, help="Output JSON report path.")
    args = parser.parse_args(argv)

    report = evaluate_stage4(live=args.live)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k != "per_question"
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

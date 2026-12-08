"""Stage 4 evaluation runner for evidence selection, Python calculations, and optional live LLM QA."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import requests

from src.answer import answer_question, load_retriever, select_evidence, UNSUPPORTED_ANSWER
from src.calculate import (
    CalculationValidationError,
    plan_and_run_calculation,
    score_calculation_response,
)
from src.llm import (
    AnswerServiceError,
    BaseLLMClient,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
    load_llm_from_env,
)

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FIXTURE = DEFAULT_ROOT / "tests" / "fixtures" / "stage4_eval_set.json"
DEFAULT_OUTPUT_REPORT = DEFAULT_ROOT / "output" / "stage4_eval_report.json"

__all__ = [
    "evaluate_stage4",
    "score_calculation_response",
    "DEFAULT_EVAL_FIXTURE",
    "DEFAULT_OUTPUT_REPORT",
]


def _source_key(src: dict[str, Any]) -> tuple[str, int, str, str]:
    return (
        str(src.get("section", "")),
        int(src.get("page", 0)),
        str(src.get("type", "")),
        str(src.get("label", "")),
    )


def _is_real_provider_client(client: BaseLLMClient | None) -> bool:
    """Return True only for a genuine live provider client using real network transport."""
    if client is None or getattr(client, "is_test_double", False):
        return False
    if not isinstance(client, (OpenAICompatibleLLMClient, GeminiLLMClient)):
        return False
    return getattr(client, "_post", None) is requests.post


def _ratio_metric(hits: int, denominator: int) -> dict[str, Any]:
    return {
        "count": hits,
        "denominator": denominator,
        "ratio": f"{hits}/{denominator}",
        "rate": round(hits / max(1, denominator), 4),
    }


def _build_summary(
    *,
    fixture: dict[str, Any],
    questions: list[dict[str, Any]],
    per_question: list[dict[str, Any]],
    active_llm: BaseLLMClient | None,
    is_live_run: bool,
    answerable_total: int,
    unsupported_total: int,
    evidence_hit_count: int,
    calc_total: int,
    calc_match_count: int,
    live_success_count: int,
    live_error_count: int,
    live_supported_ok: int,
    live_evidence_ok_count: int,
    live_citation_ok: int,
    live_citation_supported_ok: int,
    live_refusal_ok_count: int,
    live_content_ok: int,
    live_calc_ok_count: int,
    live_qual_ok_count: int,
    live_qual_total: int,
    live_unscorable_count: int,
    live_human_review_count: int,
) -> dict[str, Any]:
    if active_llm is None:
        eval_mode = "offline_evidence_and_calculation_only"
        live_verified = False
    elif is_live_run:
        eval_mode = "live_llm"
        live_verified = live_success_count > 0
    else:
        eval_mode = "scripted_test_double"
        live_verified = False

    summary: dict[str, Any] = {
        "eval_version": fixture.get("eval_version", "stage4_v1"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "question_count": len(questions),
        "completed_question_count": len(per_question),
        "evaluation_mode": eval_mode,
        "live_llm_verified": live_verified,
        "offline_evidence_selection_recall": round(evidence_hit_count / max(1, answerable_total), 4),
        "offline_evidence_hits": f"{evidence_hit_count}/{answerable_total}",
        "offline_calculation_accuracy": round(calc_match_count / max(1, calc_total), 4),
        "offline_calculation_hits": f"{calc_match_count}/{calc_total}",
        "per_question": per_question,
    }
    if active_llm is not None:
        summary["live_supported_accuracy"] = round(live_supported_ok / max(1, len(questions)), 4)
        summary["live_citation_accuracy"] = round(live_citation_ok / max(1, len(questions)), 4)
        summary["live_content_accuracy"] = round(live_content_ok / max(1, len(questions)), 4)
        summary["live_metrics"] = {
            "answer_correctness": _ratio_metric(live_content_ok, len(questions)),
            "calculation_correctness": _ratio_metric(live_calc_ok_count, calc_total),
            "qualitative_keyword_match": _ratio_metric(live_qual_ok_count, live_qual_total),
            "evidence_support": _ratio_metric(live_evidence_ok_count, answerable_total),
            "citation_accuracy": _ratio_metric(live_citation_supported_ok, answerable_total),
            "citation_accuracy_all": _ratio_metric(live_citation_ok, len(questions)),
            "appropriate_refusals": _ratio_metric(live_refusal_ok_count, unsupported_total),
            "unscorable_responses": live_unscorable_count,
            "human_review_flagged": live_human_review_count,
            "errors": live_error_count,
        }
    return summary


def evaluate_stage4(
    *,
    eval_path: Path = DEFAULT_EVAL_FIXTURE,
    out_dir: Path | None = None,
    llm: BaseLLMClient | None = None,
    live: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run offline evidence-selection + calculation evaluation, plus optional live LLM QA."""
    fixture = json.loads(eval_path.read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = fixture["questions"]
    retriever = load_retriever(out_dir=out_dir) if out_dir else load_retriever()

    active_llm = llm if llm is not None else (load_llm_from_env() if live else None)
    is_live_run = bool(live and _is_real_provider_client(active_llm))

    per_question: list[dict[str, Any]] = []
    answerable_total = 0
    unsupported_total = 0
    evidence_hit_count = 0
    calc_total = 0
    calc_match_count = 0

    live_success_count = 0
    live_error_count = 0
    live_supported_ok = 0
    live_evidence_ok_count = 0
    live_citation_ok = 0
    live_citation_supported_ok = 0
    live_refusal_ok_count = 0
    live_content_ok = 0
    live_calc_ok_count = 0
    live_qual_ok_count = 0
    live_qual_total = 0
    live_unscorable_count = 0
    live_human_review_count = 0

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
            unsupported_total += 1
            row["evidence_hit"] = None

        if category == "calculation":
            calc_total += 1
            try:
                calc_res = plan_and_run_calculation(qtext, selected)
            except CalculationValidationError:
                calc_res = None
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
            if supported_expected and category != "calculation":
                live_qual_total += 1
            ans_diag: dict[str, Any] = {}
            try:
                resp = answer_question(qtext, retriever=retriever, llm=active_llm, diagnostics=ans_diag)
            except (AnswerServiceError, Exception) as exc:
                live_error_count += 1
                live_human_review_count += 1
                row["live_response"] = None
                row["live_error"] = {"type": type(exc).__name__, "message": str(exc)}
                row["live_cited_chunk_ids"] = []
                row["live_supported_ok"] = False
                row["live_evidence_ok"] = False if supported_expected else None
                row["live_citation_ok"] = False
                row["live_refusal_ok"] = None if supported_expected else False
                row["live_content_ok"] = False
                row["live_unscorable"] = False
                row["needs_human_review"] = True
                row["human_review_reason"] = f"runtime_error:{type(exc).__name__}"
            else:
                live_success_count += 1
                row["live_response"] = resp
                row["live_error"] = None
                row["live_cited_chunk_ids"] = list(ans_diag.get("cited_chunk_ids", []))
                if supported_expected:
                    non_refusal = resp["answer"] != UNSUPPORTED_ANSWER and len(resp["sources"]) >= 1
                    expected_keys = {_source_key(s) for s in item.get("expected_sources", [])}
                    actual_keys = {_source_key(s) for s in resp["sources"]}
                    cit_ok = bool(expected_keys & actual_keys)
                    cited_set = set(row["live_cited_chunk_ids"])
                    ev_ok = non_refusal and (all(eid in cited_set for eid in expected_ids) if expected_ids else cit_ok)
                    sup_ok = non_refusal

                    if category == "calculation":
                        calc_score = score_calculation_response(
                            resp["answer"],
                            item.get("expected_calculation", {}),
                            question_text=qtext,
                        )
                        content_ok = bool(calc_score["ok"])
                        unscorable = bool(calc_score["unscorable"])
                        needs_review = unscorable
                        review_reason = "unscorable_calculation_response" if unscorable else None
                        row["live_calculation_score"] = calc_score
                        if content_ok:
                            live_calc_ok_count += 1
                    else:
                        keywords = item.get("expected_keywords", [])
                        ans_low = resp["answer"].lower()
                        content_ok = non_refusal and bool(keywords) and all(kw.lower() in ans_low for kw in keywords)
                        unscorable = False
                        needs_review = True
                        review_reason = (
                            "qualitative_answer_requires_human_review"
                            if content_ok
                            else "qualitative_keyword_mismatch_requires_human_review"
                        )
                        if content_ok:
                            live_qual_ok_count += 1

                    if ev_ok:
                        live_evidence_ok_count += 1
                    if cit_ok:
                        live_citation_supported_ok += 1
                    row["live_evidence_ok"] = ev_ok
                    row["live_refusal_ok"] = None
                else:
                    refusal_ok = resp["answer"] == UNSUPPORTED_ANSWER and resp["sources"] == []
                    sup_ok = refusal_ok
                    cit_ok = resp["sources"] == []
                    content_ok = resp["answer"] == UNSUPPORTED_ANSWER
                    unscorable = False
                    needs_review = not refusal_ok
                    review_reason = None if refusal_ok else "unsupported_question_not_refused"
                    if refusal_ok:
                        live_refusal_ok_count += 1
                    row["live_evidence_ok"] = None
                    row["live_refusal_ok"] = refusal_ok

                row["live_supported_ok"] = sup_ok
                row["live_citation_ok"] = cit_ok
                row["live_content_ok"] = content_ok
                row["live_unscorable"] = unscorable
                row["needs_human_review"] = needs_review
                row["human_review_reason"] = review_reason

                if sup_ok:
                    live_supported_ok += 1
                if cit_ok:
                    live_citation_ok += 1
                if content_ok:
                    live_content_ok += 1
                if unscorable:
                    live_unscorable_count += 1
                if needs_review:
                    live_human_review_count += 1

        per_question.append(row)
        if output_path is not None and active_llm is not None:
            partial = _build_summary(
                fixture=fixture,
                questions=questions,
                per_question=per_question,
                active_llm=active_llm,
                is_live_run=is_live_run,
                answerable_total=answerable_total,
                unsupported_total=unsupported_total,
                evidence_hit_count=evidence_hit_count,
                calc_total=calc_total,
                calc_match_count=calc_match_count,
                live_success_count=live_success_count,
                live_error_count=live_error_count,
                live_supported_ok=live_supported_ok,
                live_evidence_ok_count=live_evidence_ok_count,
                live_citation_ok=live_citation_ok,
                live_citation_supported_ok=live_citation_supported_ok,
                live_refusal_ok_count=live_refusal_ok_count,
                live_content_ok=live_content_ok,
                live_calc_ok_count=live_calc_ok_count,
                live_qual_ok_count=live_qual_ok_count,
                live_qual_total=live_qual_total,
                live_unscorable_count=live_unscorable_count,
                live_human_review_count=live_human_review_count,
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")

    return _build_summary(
        fixture=fixture,
        questions=questions,
        per_question=per_question,
        active_llm=active_llm,
        is_live_run=is_live_run,
        answerable_total=answerable_total,
        unsupported_total=unsupported_total,
        evidence_hit_count=evidence_hit_count,
        calc_total=calc_total,
        calc_match_count=calc_match_count,
        live_success_count=live_success_count,
        live_error_count=live_error_count,
        live_supported_ok=live_supported_ok,
        live_evidence_ok_count=live_evidence_ok_count,
        live_citation_ok=live_citation_ok,
        live_citation_supported_ok=live_citation_supported_ok,
        live_refusal_ok_count=live_refusal_ok_count,
        live_content_ok=live_content_ok,
        live_calc_ok_count=live_calc_ok_count,
        live_qual_ok_count=live_qual_ok_count,
        live_qual_total=live_qual_total,
        live_unscorable_count=live_unscorable_count,
        live_human_review_count=live_human_review_count,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Stage 4 grounded answering pipeline.")
    parser.add_argument("--live", action="store_true", help="Invoke configured LLM provider on all eval questions.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_REPORT, help="Output JSON report path.")
    args = parser.parse_args(argv)

    report = evaluate_stage4(live=args.live, output_path=args.output)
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

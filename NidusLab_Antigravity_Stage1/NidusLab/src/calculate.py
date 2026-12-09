"""Safe, allowlisted Python calculation helpers tied to textbook evidence.

Every quantitative calculation uses explicit Python functions gated on verified
book evidence metadata or equations. Dynamic code evaluation (`eval`/`exec`)
is never used, and every input and denominator is validated before computing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Callable


class CalculationValidationError(ValueError):
    """Raised when calculation arguments are invalid or hit a zero denominator."""


class MissingCalculationInputError(CalculationValidationError):
    """Raised when a required branch/input value is omitted from a query."""


@dataclass(frozen=True)
class CalculationResult:
    """Structured quantitative derivation produced in Python."""

    function_name: str
    formula: str
    substituted: str
    intermediate_values: dict[str, Any]
    result: float | int | str | dict[str, Any] | list[float]
    unit: str
    summary_text: str
    required_evidence_ids: list[str] = field(default_factory=list)
    expected_numbers: list[float | int] = field(default_factory=list)
    expected_outcome: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise CalculationValidationError(f"{name} must be a real number, got bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise CalculationValidationError(f"{name} must be a valid number: {value!r}") from exc
    if not math.isfinite(num):
        raise CalculationValidationError(f"{name} must be finite, got {value!r}.")
    return num


def _format_num(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    rounded = round(value, 6)
    return f"{rounded:.6f}".rstrip("0").rstrip(".")


def calculate_house_price(
    area_m2: float,
    age_years: float,
    model: dict[str, Any],
    unit: str = "thousands of dollars",
    actual_price_k: float | None = None,
) -> CalculationResult:
    """Predict house price from fitted model weights extracted from PDF 16.

    Args:
        area_m2: Living area in square metres (must be > 0).
        age_years: House age in years (must be >= 0).
        model: Extracted mapping containing `intercept`, `area_m2`, `age_years`.
        unit: Output unit string from extracted metadata.
        actual_price_k: Optional observed selling price in thousands of dollars.
    """
    if not isinstance(model, dict):
        raise CalculationValidationError("Fitted model metadata dictionary is required.")
    for key in ("intercept", "area_m2", "age_years"):
        if key not in model:
            raise CalculationValidationError(f"Model metadata missing required coefficient '{key}'.")

    area = _require_finite_number(area_m2, "area_m2")
    age = _require_finite_number(age_years, "age_years")
    if area <= 0:
        raise CalculationValidationError(f"area_m2 must be positive, got {area}.")
    if age < 0:
        raise CalculationValidationError(f"age_years cannot be negative, got {age}.")

    intercept = _require_finite_number(model["intercept"], "model.intercept")
    w_area = _require_finite_number(model["area_m2"], "model.area_m2")
    w_age = _require_finite_number(model["age_years"], "model.age_years")

    area_term = w_area * area
    age_term = w_age * age
    predicted_k = intercept + area_term + age_term

    is_thousands = "thousand" in unit.lower()
    predicted_dollars = predicted_k * 1000.0 if is_thousands else predicted_k

    intermediates: dict[str, Any] = {
        "intercept_k": round(intercept, 6),
        "area_contribution_k": round(area_term, 6),
        "age_contribution_k": round(age_term, 6),
        "predicted_thousands_of_dollars": round(predicted_k, 6),
        "predicted_dollars": round(predicted_dollars, 2),
    }

    substituted = (
        f"{_format_num(intercept)} + ({_format_num(w_area)} * {_format_num(area)}) "
        f"+ ({_format_num(w_age)} * {_format_num(age)})"
    )
    formula = "predicted_price_k = intercept + weight_area * area_m2 + weight_age * age_years"
    if is_thousands:
        formula += "; predicted_price_dollars = predicted_price_k * 1000"

    lines = [
        f"Formula: {formula}",
        (
            f"Substituted: {substituted} = {_format_num(intercept)} + {_format_num(area_term)} "
            f"+ ({_format_num(age_term)}) = {_format_num(predicted_k)} {unit}"
        ),
    ]
    expected_nums: list[float | int] = [round(predicted_k, 6)]
    if is_thousands:
        dollars_val = int(round(predicted_dollars)) if abs(predicted_dollars - round(predicted_dollars)) < 1e-6 else round(predicted_dollars, 2)
        lines.append(
            f"Unit conversion: {_format_num(predicted_k)} * 1000 = {dollars_val} dollars (${dollars_val:,.2f}".rstrip("0").rstrip(".") + ")"
        )
        expected_nums.append(dollars_val)
        result_value: float | int = dollars_val
        result_unit = "dollars"
    else:
        result_value = round(predicted_k, 6)
        result_unit = unit

    if actual_price_k is not None:
        actual_k = _require_finite_number(actual_price_k, "actual_price_k")
        if actual_k < 0:
            raise CalculationValidationError(f"actual_price_k cannot be negative, got {actual_k}.")
        residual_k = actual_k - predicted_k
        residual_dollars = residual_k * 1000.0 if is_thousands else residual_k
        intermediates["actual_price_k"] = round(actual_k, 6)
        intermediates["residual_k"] = round(residual_k, 6)
        intermediates["residual_dollars"] = round(residual_dollars, 2)
        lines.append(
            f"Residual: actual - predicted = {_format_num(actual_k)} - {_format_num(predicted_k)} = {_format_num(residual_k)} {unit}"
        )
        expected_nums.append(round(residual_k, 6))

    return CalculationResult(
        function_name="calculate_house_price",
        formula=formula,
        substituted=substituted,
        intermediate_values=intermediates,
        result=result_value,
        unit=result_unit,
        summary_text="\n".join(lines),
        expected_numbers=expected_nums,
    )


def _extract_threshold(question_text: str, default: float) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(k)?", question_text, flags=re.IGNORECASE)
    if not match:
        return default
    return float(match.group(1))


def evaluate_decision_tree(
    paths: list[dict[str, Any]],
    income_k: float | None = None,
    debt_ratio: float | None = None,
    has_guarantor: bool | None = None,
    income_above_40k_flag: bool | None = None,
    debt_above_threshold_flag: bool | None = None,
) -> CalculationResult:
    """Evaluate Figure 7.1.1 loan-approval rules from extracted path metadata."""
    if not isinstance(paths, list) or not paths:
        raise CalculationValidationError("Extracted decision-tree 'paths' metadata is required.")

    if income_k is not None:
        income_val = _require_finite_number(income_k, "income_k")
        if income_val < 0:
            raise CalculationValidationError(f"income_k cannot be negative, got {income_val}.")
    elif income_above_40k_flag is None:
        raise MissingCalculationInputError("Income value (in thousands) is required to evaluate the decision tree.")
    else:
        income_val = None

    root_q = str(paths[0]["steps"][0]["question"])
    income_threshold_k = _extract_threshold(root_q, 40.0)

    if income_val is not None:
        income_yes = income_val > income_threshold_k
        income_desc = f"{_format_num(income_val)}k"
    else:
        income_yes = bool(income_above_40k_flag)
        income_desc = f"above {_format_num(income_threshold_k)}k" if income_yes else f"at or below {_format_num(income_threshold_k)}k"

    income_answer = "yes" if income_yes else "no"
    matching_root_paths = [
        p for p in paths
        if isinstance(p, dict)
        and len(p.get("steps", [])) >= 2
        and str(p["steps"][0].get("answer", "")).strip().lower() == income_answer
    ]
    if not matching_root_paths:
        raise CalculationValidationError(f"No extracted tree path matches first branch '{income_answer}'.")

    second_q = str(matching_root_paths[0]["steps"][1]["question"])
    lower_second = second_q.lower()

    if "debt ratio" in lower_second:
        debt_threshold = _extract_threshold(second_q, 0.45)
        if debt_ratio is not None:
            debt_val = _require_finite_number(debt_ratio, "debt_ratio")
            if debt_val < 0:
                raise CalculationValidationError(f"debt_ratio cannot be negative, got {debt_val}.")
            second_yes = debt_val > debt_threshold
            second_answer = "yes" if second_yes else "no"
            second_desc = f"debt_ratio={_format_num(debt_val)} ({'above' if second_yes else 'not above'} {_format_num(debt_threshold)})"
        elif debt_above_threshold_flag is not None:
            second_yes = bool(debt_above_threshold_flag)
            second_answer = "yes" if second_yes else "no"
            second_desc = f"debt_ratio ({'above' if second_yes else 'not above'} {_format_num(debt_threshold)})"
        else:
            raise MissingCalculationInputError(
                f"Income branch is '{income_answer}' ({income_desc}), so debt_ratio is required for '{second_q}'."
            )
    elif "guarantor" in lower_second:
        if has_guarantor is None:
            raise MissingCalculationInputError(
                f"Income branch is '{income_answer}' ({income_desc}), so guarantor status (yes/no) is required for '{second_q}'."
            )
        if not isinstance(has_guarantor, bool):
            raise CalculationValidationError("has_guarantor must be a boolean.")
        second_answer = "yes" if has_guarantor else "no"
        second_desc = f"has_guarantor={second_answer}"
    else:
        raise CalculationValidationError(f"Unsupported extracted branch question: {second_q!r}")

    outcome: str | None = None
    for path in matching_root_paths:
        if str(path["steps"][1].get("answer", "")).strip().lower() == second_answer:
            outcome = str(path["outcome"])
            break
    if outcome is None:
        raise CalculationValidationError(
            f"Extracted tree has no terminal leaf for ({income_answer}, {second_answer})."
        )

    formula = f"{root_q} -> ({second_q})"
    substituted = f"{root_q} [{income_desc}] => {income_answer} -> {second_q} [{second_desc}] => {second_answer} -> {outcome}"
    summary = "\n".join(
        [
            f"Rule path: {formula}",
            f"Evaluation: {substituted}",
            f"Outcome: {outcome}",
        ]
    )
    return CalculationResult(
        function_name="evaluate_decision_tree",
        formula=formula,
        substituted=substituted,
        intermediate_values={
            "income_threshold_k": income_threshold_k,
            "income_branch": income_answer,
            "second_question": second_q,
            "second_branch": second_answer,
            "second_detail": second_desc,
        },
        result=outcome,
        unit="decision",
        summary_text=summary,
        expected_outcome=outcome,
    )


def calculate_linear_model(
    intercept: float,
    weight: float,
    feature: float,
    unit: str = "",
) -> CalculationResult:
    """Evaluate Equation 3.1.1: predicted value = intercept + weight * feature."""
    b0 = _require_finite_number(intercept, "intercept")
    w = _require_finite_number(weight, "weight")
    x = _require_finite_number(feature, "feature")

    weighted_term = w * x
    pred = b0 + weighted_term
    formula = "predicted value = intercept + weight * feature"
    substituted = f"{_format_num(b0)} + ({_format_num(w)} * {_format_num(x)})"
    unit_suffix = f" {unit}" if unit else ""
    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Substituted: {substituted} = {_format_num(b0)} + ({_format_num(weighted_term)}) = {_format_num(pred)}{unit_suffix}",
        ]
    )
    return CalculationResult(
        function_name="calculate_linear_model",
        formula=formula,
        substituted=substituted,
        intermediate_values={"weight_times_feature": round(weighted_term, 6)},
        result=round(pred, 6),
        unit=unit or "units",
        summary_text=summary,
        expected_numbers=[round(pred, 6)],
    )


def calculate_sigmoid(z: float) -> CalculationResult:
    """Evaluate Equation 4.1.1: sigmoid(z) = 1 / (1 + exp(-z))."""
    z_val = _require_finite_number(z, "z")
    if z_val >= 0:
        exp_neg_z = math.exp(-z_val)
        denom = 1.0 + exp_neg_z
        sig = 1.0 / denom
        exp_desc = _format_num(exp_neg_z)
        denom_desc = _format_num(denom)
    else:
        exp_z = math.exp(z_val)
        sig = exp_z / (1.0 + exp_z)
        # Keep exp(-z) informative when within float range.
        exp_neg_z = math.exp(-z_val) if z_val > -709 else math.inf
        exp_desc = _format_num(exp_neg_z) if math.isfinite(exp_neg_z) else "overflow (>1e308)"
        denom_desc = _format_num(1.0 + exp_neg_z) if math.isfinite(exp_neg_z) else "overflow (>1e308)"

    formula = "sigmoid(z) = 1 / (1 + exp(-z))"
    substituted = f"1 / (1 + exp(-({_format_num(z_val)})))"
    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Intermediate: exp(-z) = {exp_desc}, denominator = {denom_desc}",
            f"Substituted: {substituted} = {_format_num(round(sig, 6))}",
        ]
    )
    return CalculationResult(
        function_name="calculate_sigmoid",
        formula=formula,
        substituted=substituted,
        intermediate_values={"z": z_val, "exp_neg_z": exp_desc, "denominator": denom_desc},
        result=round(sig, 6),
        unit="probability",
        summary_text=summary,
        expected_numbers=[round(sig, 6)],
    )


def calculate_gradient_descent_step(
    old_weight: float,
    learning_rate: float,
    gradient: float,
) -> CalculationResult:
    """Evaluate Equation 2.3.1: new weights = old weights - learning rate * gradient."""
    w_old = _require_finite_number(old_weight, "old_weight")
    lr = _require_finite_number(learning_rate, "learning_rate")
    grad = _require_finite_number(gradient, "gradient")
    if lr < 0:
        raise CalculationValidationError(f"learning_rate cannot be negative, got {lr}.")

    step = lr * grad
    w_new = w_old - step
    formula = "new_weight = old_weight - learning_rate * gradient"
    substituted = f"{_format_num(w_old)} - ({_format_num(lr)} * {_format_num(grad)})"
    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Step size: {_format_num(lr)} * {_format_num(grad)} = {_format_num(step)}",
            f"Result: {_format_num(w_old)} - ({_format_num(step)}) = {_format_num(w_new)}",
        ]
    )
    return CalculationResult(
        function_name="calculate_gradient_descent_step",
        formula=formula,
        substituted=substituted,
        intermediate_values={"step": round(step, 6)},
        result=round(w_new, 6),
        unit="weight",
        summary_text=summary,
        expected_numbers=[round(w_new, 6)],
    )


def _validate_prob(val: float, name: str) -> float:
    num = _require_finite_number(val, name)
    if num < 0.0 or num > 1.0:
        raise CalculationValidationError(f"{name} must lie in [0, 1], got {num}.")
    return num


def calculate_bayes_posterior(
    prior: float,
    likelihood_given_h: float,
    false_positive_rate: float | None = None,
    evidence_prob: float | None = None,
    population: int | None = None,
) -> CalculationResult:
    """Evaluate Equation 2.2.1: P(H | E) = P(E | H) * P(H) / P(E)."""
    p_h = _validate_prob(prior, "prior")
    p_e_given_h = _validate_prob(likelihood_given_h, "likelihood_given_h")
    numerator = p_e_given_h * p_h

    if evidence_prob is not None:
        p_e = _validate_prob(evidence_prob, "evidence_prob")
        if p_e == 0.0:
            raise CalculationValidationError("Zero denominator: P(E) must be greater than 0.")
        p_not_h = 1.0 - p_h
        fpr_term = None
    elif false_positive_rate is not None:
        fpr = _validate_prob(false_positive_rate, "false_positive_rate")
        p_not_h = 1.0 - p_h
        fpr_term = fpr * p_not_h
        p_e = numerator + fpr_term
        if p_e == 0.0:
            raise CalculationValidationError(
                "Zero denominator: total evidence probability P(E) is 0."
            )
    else:
        raise MissingCalculationInputError(
            "Either evidence_prob P(E) or false_positive_rate P(E | not H) is required."
        )

    posterior = numerator / p_e
    posterior_pct = posterior * 100.0
    formula = "P(H | E) = P(E | H) * P(H) / P(E)"
    substituted = f"({_format_num(p_e_given_h)} * {_format_num(p_h)}) / {_format_num(p_e)}"
    intermediates: dict[str, Any] = {
        "numerator_p_e_and_h": round(numerator, 6),
        "evidence_prob_p_e": round(p_e, 6),
        "posterior_probability": round(posterior, 6),
        "posterior_percent": round(posterior_pct, 2),
    }
    lines = [
        f"Formula: {formula}",
        f"Numerator P(E|H)*P(H) = {_format_num(numerator)}; Denominator P(E) = {_format_num(p_e)}",
        f"Substituted: {substituted} = {_format_num(round(posterior, 6))} ({_format_num(round(posterior_pct, 2))}%)",
    ]

    if population is not None:
        pop = int(_require_finite_number(population, "population"))
        if pop <= 0:
            raise CalculationValidationError(f"population must be positive, got {pop}.")
        ill = pop * p_h
        tp = ill * p_e_given_h
        healthy = pop - ill
        fp = (pop * fpr_term) if fpr_term is not None else max(0.0, pop * p_e - tp)
        total_pos = tp + fp
        intermediates.update(
            {
                "population": pop,
                "expected_ill": round(ill, 2),
                "true_positives": round(tp, 2),
                "false_positives": round(fp, 2),
                "total_positives": round(total_pos, 2),
            }
        )
        lines.append(
            f"Population {pop}: true positives={_format_num(tp)}, false positives={_format_num(fp)}, total positives={_format_num(total_pos)}"
        )

    return CalculationResult(
        function_name="calculate_bayes_posterior",
        formula=formula,
        substituted=substituted,
        intermediate_values=intermediates,
        result=round(posterior, 6),
        unit="probability",
        summary_text="\n".join(lines),
        expected_numbers=[round(posterior, 6), round(posterior_pct, 2)],
    )


def calculate_confusion_metrics(
    tp: float,
    fp: float,
    fn: float,
    tn: float,
    requested_metric: str = "all",
) -> CalculationResult:
    """Compute Table 5.3.2 confusion-matrix metrics with explicit zero-denominator checks."""
    tp_v = _require_finite_number(tp, "tp")
    fp_v = _require_finite_number(fp, "fp")
    fn_v = _require_finite_number(fn, "fn")
    tn_v = _require_finite_number(tn, "tn")
    for name, val in (("tp", tp_v), ("fp", fp_v), ("fn", fn_v), ("tn", tn_v)):
        if val < 0:
            raise CalculationValidationError(f"{name} cannot be negative, got {val}.")

    all_count = tp_v + fp_v + fn_v + tn_v
    if all_count <= 0:
        raise CalculationValidationError("Zero denominator: TP + FP + FN + TN must be greater than 0.")

    metric_req = requested_metric.strip().lower()
    valid_reqs = {"all", "accuracy", "precision", "recall", "specificity", "f1"}
    if metric_req not in valid_reqs:
        raise CalculationValidationError(f"Unsupported metric request: {requested_metric!r}")

    accuracy = (tp_v + tn_v) / all_count

    prec_denom = tp_v + fp_v
    if prec_denom == 0:
        if metric_req in ("precision", "f1"):
            raise CalculationValidationError("Zero denominator: TP + FP is 0, so precision is undefined.")
        precision: float | None = None
    else:
        precision = tp_v / prec_denom

    rec_denom = tp_v + fn_v
    if rec_denom == 0:
        if metric_req in ("recall", "f1"):
            raise CalculationValidationError("Zero denominator: TP + FN is 0, so recall is undefined.")
        recall: float | None = None
    else:
        recall = tp_v / rec_denom

    spec_denom = tn_v + fp_v
    if spec_denom == 0:
        if metric_req == "specificity":
            raise CalculationValidationError("Zero denominator: TN + FP is 0, so specificity is undefined.")
        specificity: float | None = None
    else:
        specificity = tn_v / spec_denom

    if precision is not None and recall is not None:
        if precision + recall == 0:
            if metric_req == "f1":
                raise CalculationValidationError("Zero denominator: precision + recall is 0, so F1 is undefined.")
            f1: float | None = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = None

    metrics: dict[str, Any] = {
        "total": round(all_count, 6),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "specificity": round(specificity, 6) if specificity is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
    }

    if metric_req == "all":
        result_val: float | dict[str, Any] = {k: v for k, v in metrics.items() if k != "total" and v is not None}
        expected_nums = [round(accuracy, 6), round(accuracy * 100.0, 2)]
        if precision is not None:
            expected_nums.extend([round(precision, 6), round(precision * 100.0, 2)])
        if recall is not None:
            expected_nums.extend([round(recall, 6), round(recall * 100.0, 2)])
        if specificity is not None:
            expected_nums.extend([round(specificity, 6), round(specificity * 100.0, 2)])
        if f1 is not None:
            expected_nums.extend([round(f1, 6), round(f1 * 100.0, 2)])
        formula = "Accuracy=(TP+TN)/all; Precision=TP/(TP+FP); Recall=TP/(TP+FN); Specificity=TN/(TN+FP); F1=2*P*R/(P+R)"
    else:
        chosen = metrics[metric_req]
        assert isinstance(chosen, float)
        result_val = chosen
        expected_nums = [round(chosen, 6), round(chosen * 100.0, 2)]
        formula_map = {
            "accuracy": "(TP + TN) / all",
            "precision": "TP / (TP + FP)",
            "recall": "TP / (TP + FN)",
            "specificity": "TN / (TN + FP)",
            "f1": "2 * Precision * Recall / (Precision + Recall)",
        }
        formula = formula_map[metric_req]

    substituted = f"TP={_format_num(tp_v)}, FP={_format_num(fp_v)}, FN={_format_num(fn_v)}, TN={_format_num(tn_v)}, all={_format_num(all_count)}"
    parts = [f"accuracy={accuracy:.4f} ({accuracy * 100:.2f}%)"]
    if precision is not None:
        parts.append(f"precision={precision:.4f} ({precision * 100:.2f}%)")
    if recall is not None:
        parts.append(f"recall={recall:.4f} ({recall * 100:.2f}%)")
    if specificity is not None:
        parts.append(f"specificity={specificity:.4f} ({specificity * 100:.2f}%)")
    if f1 is not None:
        parts.append(f"f1={f1:.4f} ({f1 * 100:.2f}%)")

    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Counts: {substituted}",
            "Results: " + ", ".join(parts),
        ]
    )
    return CalculationResult(
        function_name="calculate_confusion_metrics",
        formula=formula,
        substituted=substituted,
        intermediate_values=metrics,
        result=result_val,
        unit="proportion",
        summary_text=summary,
        expected_numbers=expected_nums,
    )


def calculate_softmax(scores: list[float]) -> CalculationResult:
    """Convert raw class scores to probabilities summing to 1."""
    if not isinstance(scores, list) or not scores:
        raise CalculationValidationError("scores must be a non-empty list of numbers.")
    clean = [_require_finite_number(s, f"scores[{idx}]") for idx, s in enumerate(scores)]
    max_score = max(clean)
    exps = [math.exp(s - max_score) for s in clean]
    denom = sum(exps)
    if denom <= 0 or not math.isfinite(denom):
        raise CalculationValidationError("Invalid softmax normalization denominator.")
    probs = [round(e / denom, 6) for e in exps]
    pcts = [round(p * 100.0, 2) for p in probs]
    formula = "softmax(s_i) = exp(s_i) / sum_j exp(s_j)"
    substituted = f"scores={[_format_num(s) for s in clean]}"
    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Shifted exp(s - max): {[round(e, 6) for e in exps]}, sum={round(denom, 6)}",
            f"Probabilities: {probs} ({[f'{p}%' for p in pcts]})",
        ]
    )
    return CalculationResult(
        function_name="calculate_softmax",
        formula=formula,
        substituted=substituted,
        intermediate_values={"probabilities": probs, "percents": pcts, "sum_exp_shifted": round(denom, 6)},
        result=probs,
        unit="probability",
        summary_text=summary,
        expected_numbers=[*probs, *pcts],
    )


def calculate_credit_odds_multiplier(weight: float, delta_units: float = 1.0) -> CalculationResult:
    """Compute logistic regression odds multiplier exp(weight * delta_units)."""
    w = _require_finite_number(weight, "weight")
    delta = _require_finite_number(delta_units, "delta_units")
    log_odds = w * delta
    if log_odds > 709:
        raise CalculationValidationError("Exponent overflows float range.")
    mult = math.exp(log_odds)
    formula = "odds_multiplier = exp(weight * delta_units)"
    substituted = f"exp({_format_num(w)} * {_format_num(delta)}) = exp({_format_num(log_odds)})"
    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Substituted: {substituted} = {_format_num(round(mult, 6))}x",
        ]
    )
    return CalculationResult(
        function_name="calculate_credit_odds_multiplier",
        formula=formula,
        substituted=substituted,
        intermediate_values={"log_odds_change": round(log_odds, 6)},
        result=round(mult, 6),
        unit="odds multiplier",
        summary_text=summary,
        expected_numbers=[round(mult, 6)],
    )


def calculate_mlp_parameters(layer_widths: list[int]) -> CalculationResult:
    """Count total connection weights and biases for a fully connected MLP."""
    if not isinstance(layer_widths, list) or len(layer_widths) < 2:
        raise CalculationValidationError("layer_widths must contain at least 2 layer sizes.")
    widths: list[int] = []
    for idx, width in enumerate(layer_widths):
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise CalculationValidationError(f"layer_widths[{idx}] must be a positive integer, got {width!r}.")
        widths.append(width)

    weight_counts = [widths[i] * widths[i + 1] for i in range(len(widths) - 1)]
    bias_counts = widths[1:]
    total_weights = sum(weight_counts)
    total_biases = sum(bias_counts)
    total_params = total_weights + total_biases
    formula = "total_parameters = sum(n_l * n_{l+1}) + sum(n_{l+1} for l >= 0)"
    substituted = f"weights={weight_counts} (sum={total_weights}), biases={bias_counts} (sum={total_biases})"
    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Architecture {' -> '.join(str(w) for w in widths)}: {substituted}",
            f"Total parameters: {total_weights} + {total_biases} = {total_params}",
        ]
    )
    return CalculationResult(
        function_name="calculate_mlp_parameters",
        formula=formula,
        substituted=substituted,
        intermediate_values={
            "weight_counts_per_layer": weight_counts,
            "bias_counts_per_layer": bias_counts,
            "total_weights": total_weights,
            "total_biases": total_biases,
        },
        result=total_params,
        unit="parameters",
        summary_text=summary,
        expected_numbers=[total_weights, total_biases, total_params],
    )


def calculate_prediction_residual(
    predicted: float,
    actual: float,
    unit: str = "dollars",
) -> CalculationResult:
    """Compute signed residual (actual - predicted) and absolute error."""
    pred = _require_finite_number(predicted, "predicted")
    obs = _require_finite_number(actual, "actual")
    residual = obs - pred
    abs_err = abs(residual)
    formula = "residual = actual - predicted; absolute_error = |predicted - actual|"
    substituted = f"{_format_num(obs)} - {_format_num(pred)}"
    summary = "\n".join(
        [
            f"Formula: {formula}",
            f"Residual: {substituted} = {_format_num(residual)} {unit}; absolute error = {_format_num(abs_err)} {unit}",
        ]
    )
    return CalculationResult(
        function_name="calculate_prediction_residual",
        formula=formula,
        substituted=substituted,
        intermediate_values={"absolute_error": round(abs_err, 6)},
        result=round(residual, 6),
        unit=unit,
        summary_text=summary,
        expected_numbers=[round(residual, 6), round(abs_err, 6)],
    )


ALLOWED_CALCULATION_FUNCTIONS: dict[str, Callable[..., CalculationResult]] = {
    "calculate_house_price": calculate_house_price,
    "evaluate_decision_tree": evaluate_decision_tree,
    "calculate_linear_model": calculate_linear_model,
    "calculate_sigmoid": calculate_sigmoid,
    "calculate_gradient_descent_step": calculate_gradient_descent_step,
    "calculate_bayes_posterior": calculate_bayes_posterior,
    "calculate_confusion_metrics": calculate_confusion_metrics,
    "calculate_softmax": calculate_softmax,
    "calculate_credit_odds_multiplier": calculate_credit_odds_multiplier,
    "calculate_mlp_parameters": calculate_mlp_parameters,
    "calculate_prediction_residual": calculate_prediction_residual,
}


def _find_house_price_chunk(selected_chunks: list[dict[str, Any]]) -> dict[str, Any] | None:
    for chunk in selected_chunks:
        meta = chunk.get("metadata", {})
        model = meta.get("model")
        if isinstance(model, dict) and {"intercept", "area_m2", "age_years"} <= set(model.keys()):
            return chunk
    return None


def _parse_house_price_inputs(question: str) -> tuple[float, float, float | None] | None:
    q = question
    area_match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(?:-|\s)*(?:m2\b|m²(?![A-Za-z0-9_])|sq\.?\s*m(?:et(?:re|er)s?)?\b|square[\s-]+met(?:re|er)s?\b)",
        q,
        flags=re.IGNORECASE,
    )
    if not area_match:
        area_match = re.search(
            r"\barea(?:\s+of|\s+is|\s*=|\s*:)?\s*(?:exactly\s+)?(-?\d+(?:\.\d+)?)\b",
            q,
            flags=re.IGNORECASE,
        )

    age_match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(?:-|\s)*(?:years?(?:\s+old)?|yrs?(?:\s+old)?)\b",
        q,
        flags=re.IGNORECASE,
    )
    if not age_match:
        age_match = re.search(
            r"\b(?:age(?:d)?)(?:\s+of|\s+is|\s*=|\s*:)?\s*(?:exactly\s+)?(-?\d+(?:\.\d+)?)\b",
            q,
            flags=re.IGNORECASE,
        )

    if not area_match or not age_match:
        return None

    area_val = float(area_match.group(1))
    age_val = float(age_match.group(1))

    actual_match = re.search(
        r"(?:sold\s+for|actual\s+(?:sale\s+)?price(?:\s+of|\s+is|\s*=)?)\s*\$?(-?\d+(?:[ ,]\d{3})*(?:\.\d+)?)\s*(k|thousand)?",
        q,
        flags=re.IGNORECASE,
    )
    actual_k: float | None = None
    if actual_match:
        raw_num = float(actual_match.group(1).replace(" ", "").replace(",", ""))
        unit_flag = actual_match.group(2)
        if unit_flag or raw_num < 1000:
            actual_k = raw_num
        else:
            actual_k = raw_num / 1000.0
    return area_val, age_val, actual_k


def _find_decision_tree_chunk(selected_chunks: list[dict[str, Any]]) -> dict[str, Any] | None:
    for chunk in selected_chunks:
        meta = chunk.get("metadata", {})
        if isinstance(meta.get("paths"), list) and meta["paths"]:
            return chunk
    return None


def _parse_decision_tree_inputs(question: str) -> dict[str, Any] | None:
    q_low = question.lower()
    if not any(tok in q_low for tok in ("income", "debt", "guarantor", "loan", "approve", "reject")):
        return None

    income_k: float | None = None
    income_above_40k_flag: bool | None = None
    # Distinguish qualitative phrasing ("with income above 40k") vs concrete value ("income of 50k" / "income is exactly 40k").
    if re.search(
        r"\bincome\s+(?:is\s+)?(?:at\s+or\s+below|<=|under|below|not\s+above|at\s+most|no\s+more\s+than)\s*(?:\$?40\s*(?:k|thousand)?\b|\$?40[, ]?000\b)",
        q_low,
    ):
        income_above_40k_flag = False
    elif re.search(
        r"\bincome\s+(?:is\s+)?(?:above|>|over|greater\s+than|more\s+than|exceeds)\s*(?:\$?40\s*(?:k|thousand)?\b|\$?40[, ]?000\b)",
        q_low,
    ):
        income_above_40k_flag = True
    else:
        inc_match = re.search(
            r"\bincome\s*(?:is|of|=|:|at|equals|equal\s+to)?\s*(?:exactly\s+|about\s+|around\s+)?\$?(-?\d+(?:[ ,]\d{3})*(?:\.\d+)?)\s*(k|thousand)?\b",
            q_low,
        )
        if not inc_match:
            inc_match = re.search(
                r"\b\$?(-?\d+(?:[ ,]\d{3})*(?:\.\d+)?)\s*(k|thousand)?\s+income\b",
                q_low,
            )
        if inc_match:
            val = float(inc_match.group(1).replace(" ", "").replace(",", ""))
            has_k = bool(inc_match.group(2))
            income_k = val if (has_k or abs(val) < 1000.0) else val / 1000.0

    debt_ratio: float | None = None
    debt_above_threshold_flag: bool | None = None
    if re.search(
        r"\bdebt(?:\s*-?\s*to\s*-?\s*income)?(?:\s+ratio)?\s+(?:is\s+)?(?:at\s+or\s+below|<=|under|below|not\s+above|at\s+most|no\s+more\s+than)\s*0?\.45\b",
        q_low,
    ):
        debt_above_threshold_flag = False
    elif re.search(
        r"\bdebt(?:\s*-?\s*to\s*-?\s*income)?(?:\s+ratio)?\s+(?:is\s+)?(?:above|>|over|greater\s+than|more\s+than|exceeds)\s*0?\.45\b",
        q_low,
    ):
        debt_above_threshold_flag = True
    else:
        debt_match = re.search(
            r"\bdebt(?:\s*-?\s*to\s*-?\s*income)?(?:\s+ratio)?\s*(?:is|of|=|:|at|equals|equal\s+to)?\s*(?:exactly\s+|about\s+)?(-?\d+(?:\.\d+)?)\s*(%|percent)?\b",
            q_low,
        )
        if debt_match:
            raw_debt = float(debt_match.group(1))
            debt_ratio = raw_debt / 100.0 if debt_match.group(2) else raw_debt

    has_guarantor: bool | None = None
    guarantor_unspecified = bool(
        re.search(
            r"(?:\b(?:unspecified|unknown|not\s+specified|not\s+known|not\s+mentioned|not\s+provided|not\s+given|unclear)\s+(?:a\s+)?guarantor\b|"
            r"\bguarantor(?:\s+status)?\s*(?:is|=|:)?\s*(?:unspecified|unknown|not\s+specified|not\s+known|not\s+mentioned|not\s+provided|not\s+given|unclear)\b)",
            q_low,
        )
    )
    if not guarantor_unspecified:
        if re.search(
            r"(?:\bno\s+guarantor\b|\bwithout\s+(?:a\s+)?guarantor\b|\bdoes\s+not\s+have\s+(?:a\s+)?guarantor\b|"
            r"\bdoesn't\s+have\s+(?:a\s+)?guarantor\b|\bdo\s+not\s+have\s+(?:a\s+)?guarantor\b|\bdon't\s+have\s+(?:a\s+)?guarantor\b|"
            r"\blacks?\s+(?:a\s+)?guarantor\b|\babsent\s+guarantor\b|"
            r"\bguarantor(?:\s+status)?\s*(?:is|=|:)?\s*(?:no|false|absent|none|not\s+present|unavailable)\b)",
            q_low,
        ):
            has_guarantor = False
        elif re.search(
            r"(?:\b(?:has|have|having|with)\s+(?:a\s+)?guarantor\b|\bthere\s+is\s+(?:a\s+)?guarantor\b|"
            r"\b(?:a\s+)?guarantor\s+is\s+(?:present|available|provided)\b|"
            r"\bguarantor(?:\s+status)?\s*(?:is|=|:)?\s*(?:yes|true|present|available|provided)\b|\bpresent\s+guarantor\b)",
            q_low,
        ):
            has_guarantor = True

    if (
        income_k is None
        and income_above_40k_flag is None
        and debt_ratio is None
        and debt_above_threshold_flag is None
        and has_guarantor is None
    ):
        return None
    if income_k is None and income_above_40k_flag is None:
        # Question didn't specify root income state; let LLM/grounding refuse or state the rule.
        return None

    return {
        "income_k": income_k,
        "income_above_40k_flag": income_above_40k_flag,
        "debt_ratio": debt_ratio,
        "debt_above_threshold_flag": debt_above_threshold_flag,
        "has_guarantor": has_guarantor,
    }


def _find_chunk_by_equation(selected_chunks: list[dict[str, Any]], eq_num: str) -> dict[str, Any] | None:
    for chunk in selected_chunks:
        if chunk.get("metadata", {}).get("equation") == eq_num:
            return chunk
    return None


def _find_chunk_by_label_or_text(selected_chunks: list[dict[str, Any]], *, label: str | None = None, needle: str | None = None) -> dict[str, Any] | None:
    for chunk in selected_chunks:
        if label and chunk.get("label") == label:
            return chunk
        if needle and needle.lower() in chunk.get("text", "").lower():
            return chunk
    return None


def _attach_evidence(result: CalculationResult, chunk_ids: list[str]) -> CalculationResult:
    return CalculationResult(
        function_name=result.function_name,
        formula=result.formula,
        substituted=result.substituted,
        intermediate_values=result.intermediate_values,
        result=result.result,
        unit=result.unit,
        summary_text=result.summary_text,
        required_evidence_ids=chunk_ids,
        expected_numbers=result.expected_numbers,
        expected_outcome=result.expected_outcome,
    )


def plan_and_run_calculation(
    question: str,
    selected_chunks: list[dict[str, Any]],
) -> CalculationResult | None:
    """Inspect question and selected evidence; run an allowlisted calculation if applicable.

    Returns None when the question is non-computational or lacks calculation parameters
    in the question, or raises CalculationValidationError on explicit invalid math inputs.
    """
    q_low = question.lower()

    # 1. Fitted house-price model (PDF 16 worked example)
    house_chunk = _find_house_price_chunk(selected_chunks)
    if house_chunk is not None and any(k in q_low for k in ("house", "price", "predict", "residual", "m2", "m²", "square")):
        parsed = _parse_house_price_inputs(question)
        if parsed is not None:
            area_val, age_val, actual_k = parsed
            meta = house_chunk.get("metadata", {})
            res = calculate_house_price(
                area_m2=area_val,
                age_years=age_val,
                model=meta["model"],
                unit=str(meta.get("unit", "thousands of dollars")),
                actual_price_k=actual_k,
            )
            return _attach_evidence(res, [house_chunk["chunk_id"]])

    # 2. Decision tree evaluation (PDF 33 Figure 7.1.1)
    tree_chunk = _find_decision_tree_chunk(selected_chunks)
    if tree_chunk is not None:
        tree_inputs = _parse_decision_tree_inputs(question)
        if tree_inputs is not None:
            res = evaluate_decision_tree(
                paths=tree_chunk["metadata"]["paths"],
                income_k=tree_inputs["income_k"],
                debt_ratio=tree_inputs["debt_ratio"],
                has_guarantor=tree_inputs["has_guarantor"],
                income_above_40k_flag=tree_inputs["income_above_40k_flag"],
                debt_above_threshold_flag=tree_inputs.get("debt_above_threshold_flag"),
            )
            return _attach_evidence(res, [tree_chunk["chunk_id"]])

    # 3. Equation 2.3.1: gradient descent weight update
    gd_chunk = _find_chunk_by_equation(selected_chunks, "2.3.1")
    if gd_chunk is not None and "gradient" in q_low and "learning rate" in q_low:
        w_m = re.search(r"old\s+weights?(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)", q_low)
        lr_m = re.search(r"learning\s+rate(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)", q_low)
        g_m = re.search(r"gradient(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)", q_low)
        if w_m and lr_m and g_m:
            res = calculate_gradient_descent_step(float(w_m.group(1)), float(lr_m.group(1)), float(g_m.group(1)))
            return _attach_evidence(res, [gd_chunk["chunk_id"]])

    # 4. Equation 4.1.1: sigmoid(z)
    sig_chunk = _find_chunk_by_equation(selected_chunks, "4.1.1") or _find_chunk_by_label_or_text(
        selected_chunks, label="Figure 4.1.1", needle="sigmoid(z)"
    )
    if sig_chunk is not None and "sigmoid" in q_low:
        z_match = re.search(r"(?:sigmoid\(\s*(-?\d+(?:\.\d+)?)\s*\)|\bz\s*(?:=|is|equals)\s*(-?\d+(?:\.\d+)?))", q_low)
        if z_match:
            z_str = z_match.group(1) if z_match.group(1) is not None else z_match.group(2)
            res = calculate_sigmoid(float(z_str))
            return _attach_evidence(res, [sig_chunk["chunk_id"]])

    # 5. Equation 3.1.1: 1D linear model (predicted value = intercept + weight * feature)
    lin_chunk = _find_chunk_by_equation(selected_chunks, "3.1.1")
    if lin_chunk is not None and "intercept" in q_low and "weight" in q_low:
        b0_m = re.search(r"intercept(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)", q_low)
        w_m = re.search(r"weight(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)", q_low)
        x_m = re.search(r"(?:feature(?:\s+value)?|x)(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)", q_low)
        if b0_m and w_m and x_m:
            res = calculate_linear_model(float(b0_m.group(1)), float(w_m.group(1)), float(x_m.group(1)))
            return _attach_evidence(res, [lin_chunk["chunk_id"]])

    # 6. Equation 2.2.1 / p11 Bayes worked example
    bayes_chunk = _find_chunk_by_equation(selected_chunks, "2.2.1") or _find_chunk_by_label_or_text(
        selected_chunks, needle="A disease affects 1% of a population"
    )
    if bayes_chunk is not None and any(k in q_low for k in ("bayes", "prior", "prevalence", "disease", "test positive", "p(h | e)", "p(h|e)")):
        prior_m = re.search(
            r"(?:prior(?:\s+probability)?|prevalence|affects)(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)\s*(%)?",
            q_low,
        )
        tpr_m = re.search(
            r"(?:sensitivity|true\s+positive(?:\s+rate)?|detects\s+(?:it\s+in)?|p\(e\s*\|\s*h\))(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)\s*(%)?",
            q_low,
        )
        fpr_m = re.search(
            r"(?:false\s+positive(?:\s+rate)?|wrongly\s+signals(?:\s+it\s+in)?|p\(e\s*\|\s*(?:not\s+h|¬h)\))(?:\s+is|\s+of|\s*=|:)?\s*(-?\d+(?:\.\d+)?)\s*(%)?",
            q_low,
        )
        pe_m = re.search(r"p\(e\)\s*(?:is|of|=|:)?\s*(-?\d+(?:\.\d+)?)\s*(%)?", q_low)
        pop_m = re.search(r"(?:out\s+of|population(?:\s+of)?)\s*(\d+(?:[ ,]\d{3})*)", q_low)
        if prior_m and tpr_m and (fpr_m or pe_m):
            prior_val = float(prior_m.group(1)) / (100.0 if prior_m.group(2) else 1.0)
            tpr_val = float(tpr_m.group(1)) / (100.0 if tpr_m.group(2) else 1.0)
            fpr_val = (float(fpr_m.group(1)) / (100.0 if fpr_m.group(2) else 1.0)) if fpr_m else None
            pe_val = (float(pe_m.group(1)) / (100.0 if pe_m.group(2) else 1.0)) if pe_m else None
            pop_val = int(pop_m.group(1).replace(" ", "").replace(",", "")) if pop_m else None
            res = calculate_bayes_posterior(
                prior=prior_val,
                likelihood_given_h=tpr_val,
                false_positive_rate=fpr_val,
                evidence_prob=pe_val,
                population=pop_val,
            )
            return _attach_evidence(res, [bayes_chunk["chunk_id"]])

    # 7. Table 5.3.2 / p26 confusion metrics
    conf_chunk = _find_chunk_by_label_or_text(selected_chunks, label="Table 5.3.2") or _find_chunk_by_label_or_text(
        selected_chunks, needle="Why accuracy can mislead"
    )
    if conf_chunk is not None:
        tp_m = re.search(r"\btp\s*(?:=|:|is)\s*(-?\d+(?:\.\d+)?)\b", q_low)
        fp_m = re.search(r"\bfp\s*(?:=|:|is)\s*(-?\d+(?:\.\d+)?)\b", q_low)
        fn_m = re.search(r"\bfn\s*(?:=|:|is)\s*(-?\d+(?:\.\d+)?)\b", q_low)
        tn_m = re.search(r"\btn\s*(?:=|:|is)\s*(-?\d+(?:\.\d+)?)\b", q_low)
        if tp_m and fp_m and fn_m and tn_m:
            req = "all"
            for name in ("precision", "recall", "specificity", "accuracy", "f1"):
                if name in q_low:
                    # Only narrow down if a single specific metric name is asked.
                    other_mentions = sum(1 for n in ("precision", "recall", "specificity", "accuracy", "f1") if n in q_low)
                    if other_mentions == 1:
                        req = name
                    break
            res = calculate_confusion_metrics(
                float(tp_m.group(1)),
                float(fp_m.group(1)),
                float(fn_m.group(1)),
                float(tn_m.group(1)),
                requested_metric=req,
            )
            return _attach_evidence(res, [conf_chunk["chunk_id"]])

    # 8. Softmax worked example / Section 4.3
    sm_chunk = _find_chunk_by_label_or_text(
        selected_chunks, needle="From scores to probabilities"
    ) or _find_chunk_by_label_or_text(selected_chunks, needle="softmax function")
    if sm_chunk is not None and "softmax" in q_low:
        scores_m = re.search(
            r"scores?\s*(?:of|=|:)?\s*\[?\s*(-?\d+(?:\.\d+)?(?:\s*(?:,\s*(?:and\s+)?|\band\b\s*)-?\d+(?:\.\d+)?)+)\s*\]?",
            q_low,
        )
        if scores_m:
            raw_nums = re.findall(r"-?\d+(?:\.\d+)?", scores_m.group(1))
            if len(raw_nums) >= 2:
                res = calculate_softmax([float(x) for x in raw_nums])
                return _attach_evidence(res, [sm_chunk["chunk_id"]])

    # 9. Credit log-odds multiplier worked example (p21)
    odds_chunk = _find_chunk_by_label_or_text(selected_chunks, needle="Interpreting a credit model")
    if odds_chunk is not None and "odds" in q_low and "weight" in q_low:
        w_m = re.search(r"weight(?:\s+of|\s+is|\s*=|:)?\s*(-?\d+(?:\.\d+)?)", q_low)
        u_m = re.search(r"(\-?\d+(?:\.\d+)?)\s+units?", q_low)
        if w_m:
            res = calculate_credit_odds_multiplier(
                float(w_m.group(1)),
                float(u_m.group(1)) if u_m else 1.0,
            )
            return _attach_evidence(res, [odds_chunk["chunk_id"]])

    # 10. Figure 8.1.1 MLP parameter count calculator (p39)
    mlp_chunk = _find_chunk_by_label_or_text(selected_chunks, label="Figure 8.1.1")
    if mlp_chunk is not None and any(k in q_low for k in ("parameter", "weight", "bias", "layer")):
        arch_m = re.search(r"\b(\d+(?:\s*(?:->|→|-|,)\s*\d+){1,6})\b", question)
        if arch_m:
            nums = [int(n) for n in re.findall(r"\d+", arch_m.group(1))]
            if len(nums) >= 2 and ("parameter" in q_low or "how many" in q_low):
                res = calculate_mlp_parameters(nums)
                return _attach_evidence(res, [mlp_chunk["chunk_id"]])

    return None


def _extract_numeric_tokens(text: str) -> list[float]:
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    # Remove spaces formatted as thousands separators inside prices like "$250 000" or "$2 100"
    cleaned = re.sub(r"(?<=\d) (?=\d{3}\b)", "", cleaned)
    values: list[float] = []
    for m in re.finditer(r"(?<![A-Za-z0-9_.])(-?\d+(?:\.\d+)?)", cleaned):
        try:
            values.append(float(m.group(1)))
        except ValueError:
            continue
    return values


_DECISION_APPROVE_RE = re.compile(r"\bapprov(?:e|ed|es|ing|al)\b", re.IGNORECASE)
_DECISION_REJECT_RE = re.compile(r"\breject(?:ed|s|ing|ion)?\b|\bden(?:y|ied|ies)\b|\bdeclin(?:e|ed|es)\b", re.IGNORECASE)
_DECISION_BOUNDARY_RE = re.compile(
    r"[,.;:!?()]|\b(?:and|or|but|so|then|because|since|which|while|whereas|if|when)\b|->|→|=>",
    re.IGNORECASE,
)
_DECISION_EXCL_RE = re.compile(r"\b(?:neither|nor|rather\s+than|instead\s+of|unlike)\b", re.IGNORECASE)
_DECISION_NEG_RE = re.compile(
    r"\b(?:not|never|no|none|nothing|without|cannot|can't|won't|wouldn't|shouldn't|"
    r"isn't|aren't|wasn't|weren't|doesn't|don't|didn't|unable\s+to|fail(?:s|ed)?\s+to)\b",
    re.IGNORECASE,
)
_COUNTERFACTUAL_BRANCH_RE = re.compile(
    r"\b(?:whereas|conversely|on\s+the\s+other\s+hand|in\s+contrast|alternatively|otherwise|"
    r"other\s+branch|another\s+branch|opposite\s+branch|different\s+branch)\b|"
    r"\bif\s+[^.;]*\b(?:were|had\s+been)\b|\bhad\s+(?:the\s+)?(?:income|debt|applicant|there)\b|"
    r"\bwere\s+(?:the|it|income|debt)\b",
    re.IGNORECASE,
)


def _split_decision_clauses(answer_text: str) -> list[str]:
    """Split prose into clause units while keeping conditional 'if ..., ...' sentences intact."""
    cleaned = re.sub(
        r"\b(?:to\s+(?:check|determine|see|know)\s+)?whether\b[^.;\n,]*",
        " ",
        answer_text,
        flags=re.IGNORECASE,
    )
    parts = re.split(r"((?<!\d)[.;\n!?](?!\d))", cleaned)
    sentences: list[str] = []
    idx = 0
    while idx < len(parts):
        seg = parts[idx].strip()
        delim = parts[idx + 1] if idx + 1 < len(parts) else ""
        idx += 2
        if not seg:
            continue
        # Interrogative clauses (e.g. "Approve?") ask rather than state a conclusion.
        if delim == "?":
            continue
        sentences.append(seg)

    discourse_re = re.compile(
        r"(?=\b(?:whereas|conversely|while|although|however|but|alternatively|otherwise|"
        r"on\s+the\s+other\s+hand|in\s+contrast)\b)|—|–",
        re.IGNORECASE,
    )
    clauses: list[str] = []
    for sent in sentences:
        # Extract parenthetical clauses separately so "(whereas ...)" does not taint the main clause.
        raw_chunks = re.split(r"(\([^)]*\))", sent)
        for chunk in raw_chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            if chunk.startswith("(") and chunk.endswith(")"):
                chunk = chunk[1:-1].strip()
            for sub in discourse_re.split(chunk):
                sub = sub.strip(" ,:")
                if not sub:
                    continue
                # Split comma-joined outcome clauses ("... leads to Reject, not above 0.45 leads to Approve").
                pieces = [sub]
                while True:
                    last = pieces[-1]
                    comma_split = False
                    for cm in re.finditer(r",", last):
                        left = last[: cm.start()]
                        right = last[cm.end() :].strip()
                        if (
                            (_DECISION_APPROVE_RE.search(left) or _DECISION_REJECT_RE.search(left))
                            and (_DECISION_APPROVE_RE.search(right) or _DECISION_REJECT_RE.search(right))
                        ):
                            pieces[-1] = left.strip()
                            pieces.append(right)
                            comma_split = True
                            break
                    if not comma_split:
                        break
                clauses.extend(p for p in pieces if p)
    return clauses


def _is_alternative_branch_clause(clause: str, intermediate: dict[str, Any]) -> bool:
    c_low = clause.lower()
    if _COUNTERFACTUAL_BRANCH_RE.search(c_low):
        return True

    income_branch = str(intermediate.get("income_branch", "")).lower()
    second_q = str(intermediate.get("second_question", "")).lower()
    second_branch = str(intermediate.get("second_branch", "")).lower()
    if not income_branch:
        return False

    non_selected_patterns: list[str] = []
    if income_branch == "yes":
        non_selected_patterns.extend(
            [
                r"\bincome\s+(?:is\s+|were\s+)?(?:at\s+or\s+below|not\s+above|<=|under|below)\s*40\s*k?\b",
                r"\bguarantor\b",
            ]
        )
        if "debt" in second_q:
            if second_branch == "no":
                non_selected_patterns.append(
                    r"(?<!not\s)(?:\b(?:debt(?:\s+to\s+income)?\s+)?ratio\s+(?:is\s+|of\s+|were\s+)?(?:above|>|over|exceeds|greater\s+than)\s*0?\.45\b|"
                    r"\b(?:debt(?:\s+to\s+income)?\s+)?ratio\s+0?\.45\s+(?:or\s+higher|or\s+more|or\s+above)\b)"
                )
            elif second_branch == "yes":
                non_selected_patterns.append(
                    r"(?:\b(?:debt(?:\s+to\s+income)?\s+)?ratio\s+(?:is\s+|of\s+|were\s+)?(?:not\s+above|at\s+or\s+below|<=|below|under)\s*0?\.45\b|"
                    r"\b(?:debt(?:\s+to\s+income)?\s+)?ratio\s+(?:of\s+)?0?\.45\s+(?:or\s+below|or\s+less|or\s+lower|and\s+below)\b)"
                )
    elif income_branch == "no":
        non_selected_patterns.extend(
            [
                r"(?<!not\s)\bincome\s+(?:is\s+|were\s+)?(?:above|>|over|greater\s+than)\s*40\s*k?\b",
                r"\bdebt\s+ratio\b",
            ]
        )
        if "guarantor" in second_q:
            if second_branch == "yes":
                non_selected_patterns.append(
                    r"\b(?:no\s+guarantor|without\s+(?:a\s+)?guarantor|does\s+not\s+have\s+(?:a\s+)?guarantor|guarantor\s+is\s+(?:no|absent))\b"
                )
            elif second_branch == "no":
                non_selected_patterns.append(
                    r"\b(?:(?:has|have|with)\s+(?:a\s+)?guarantor|guarantor\s+(?:is\s+)?present)\b"
                )

    has_alt_cond = any(re.search(pat, c_low) for pat in non_selected_patterns)
    has_rule_frame = bool(
        re.search(r"\b(?:if|when|had|were|leads?\s+to|results?\s+in|branch|path|would)\b|->|→|=>", c_low)
    )
    return has_alt_cond and has_rule_frame


def _classify_token_polarity(clause: str, token_start: int) -> str:
    prefix = clause[:token_start]
    boundaries = list(_DECISION_BOUNDARY_RE.finditer(prefix))
    local_start = boundaries[-1].end() if boundaries else 0
    local_prefix = prefix[local_start:].strip()
    words = local_prefix.split()
    if len(words) > 6:
        local_prefix = " ".join(words[-6:])
    if _DECISION_EXCL_RE.search(local_prefix):
        return "excluded"
    if _DECISION_NEG_RE.search(local_prefix):
        return "negated"
    return "positive"


def _verify_decision_outcome_text(answer_text: str, calc: CalculationResult) -> list[str]:
    expected = (calc.expected_outcome or "").lower()
    if expected not in ("approve", "reject"):
        return []

    clauses = _split_decision_clauses(answer_text)
    pos_approve = 0
    neg_approve = 0
    pos_reject = 0
    neg_reject = 0

    for clause in clauses:
        if _is_alternative_branch_clause(clause, calc.intermediate_values):
            continue
        for m in _DECISION_APPROVE_RE.finditer(clause):
            pol = _classify_token_polarity(clause, m.start())
            if pol == "positive":
                pos_approve += 1
            elif pol == "negated":
                neg_approve += 1
        for m in _DECISION_REJECT_RE.finditer(clause):
            pol = _classify_token_polarity(clause, m.start())
            if pol == "positive":
                pos_reject += 1
            elif pol == "negated":
                neg_reject += 1

    if expected == "approve":
        if pos_reject > 0:
            return [f"Answer states conflicting outcome 'Reject' instead of '{calc.expected_outcome}'."]
        if neg_approve > 0:
            return [f"Answer negates expected outcome '{calc.expected_outcome}'."]
        if pos_approve == 0:
            return [f"Answer did not state expected decision tree outcome '{calc.expected_outcome}'."]
        return []

    # expected == "reject"
    if pos_approve > 0:
        return [f"Answer states conflicting outcome 'Approve' instead of '{calc.expected_outcome}'."]
    if neg_reject > 0:
        return [f"Answer negates expected outcome '{calc.expected_outcome}'."]
    if pos_reject == 0 and neg_approve == 0:
        return [f"Answer did not state expected decision tree outcome '{calc.expected_outcome}'."]
    return []


_MONEY_RE = re.compile(
    r"(?P<dollar>\$\s*)?"
    r"(?P<num>-?\d+(?:[ ,]\d{3})*(?:\.\d+)?)"
    r"(?:\s*(?P<scale>thousands?\s+of\s+dollars?|thousand(?:\s+dollars?)?|k(?:\s+dollars?)?|"
    r"millions?\s+of\s+dollars?|million(?:\s+dollars?)?))?"
    r"(?:\s*(?P<curr>dollars?))?"
    r"(?![A-Za-z0-9_])",
    flags=re.IGNORECASE,
)


def _extract_monetary_mentions(text: str) -> list[dict[str, Any]]:
    mentions: list[dict[str, Any]] = []
    for m in _MONEY_RE.finditer(text):
        has_dollar = bool(m.group("dollar"))
        scale = (m.group("scale") or "").lower()
        curr = (m.group("curr") or "").lower()
        if not (has_dollar or scale or curr):
            continue
        raw_num = m.group("num").replace(" ", "").replace(",", "")
        try:
            num = float(raw_num)
        except ValueError:
            continue
        if "million" in scale:
            mult = 1_000_000.0
        elif "thousand" in scale or scale.startswith("k"):
            mult = 1_000.0
        else:
            mult = 1.0
        mentions.append(
            {
                "raw": m.group(0).strip(),
                "start": m.start(),
                "end": m.end(),
                "dollars": num * mult,
            }
        )
    return mentions


def _is_explanatory_house_mention(text: str, mention: dict[str, Any], calc: CalculationResult) -> bool:
    """Return True only when a monetary mention clearly labels a weight or intermediate term."""
    val = mention["dollars"]
    iv = calc.intermediate_values
    start, end = mention["start"], mention["end"]
    before = text[max(0, start - 45) : start].lower()
    after = text[end : min(len(text), end + 45)].lower()

    # Never treat a value after 'final price', 'predicted price', or 'price is' as explanatory.
    clause_before = re.split(r"[.;\n]", text[:start])[-1].lower()
    if re.search(r"\b(?:final|predicted)\s+price\b|\bprice\s+(?:is|=)\b", clause_before):
        return False

    # Marginal per-unit explanations (e.g., "+$2,100 per m2", "subtracts $1,500 per year").
    if re.search(r"\b(?:per|each|every|extra|additional|adds?|subtracts?|weight)\b", before + " " + after):
        for coeff_key in ("intercept_k", "area_contribution_k", "age_contribution_k"):
            if coeff_key in iv and abs(abs(val) - abs(float(iv[coeff_key])) * 1000.0) <= 1.0:
                return True
        if abs(abs(val) - 2100.0) <= 1.0 or abs(abs(val) - 1500.0) <= 1.0:
            return True

    # Explicit LHS term in an addition/subtraction expression before '=' (e.g., "$40,000 + $147,000 - $7,500 = $179,500").
    if re.match(r"^\s*[+\-]", after) and "=" in after:
        for coeff_key in ("intercept_k", "area_contribution_k", "age_contribution_k"):
            if coeff_key in iv and abs(abs(val) - abs(float(iv[coeff_key])) * 1000.0) <= 1.0:
                return True
    if "actual_price_k" in iv and abs(val - float(iv["actual_price_k"]) * 1000.0) <= 1.0:
        if re.search(r"\b(?:actual|sold\s+for)\b", before):
            return True
    return False


def _verify_house_price_answer(
    answer_text: str,
    calc: CalculationResult | None = None,
    *,
    expected_dollars: float | None = None,
    tolerance: float = 1.0,
) -> list[str]:
    if calc is not None:
        pred_d = float(calc.intermediate_values["predicted_dollars"])
        resid_d = (
            float(calc.intermediate_values["residual_dollars"])
            if "residual_dollars" in calc.intermediate_values
            else None
        )
    elif expected_dollars is not None:
        pred_d = float(expected_dollars)
        resid_d = None
    else:
        return ["Missing house price reference value."]

    mentions = _extract_monetary_mentions(answer_text)
    if calc is not None:
        claims = [m for m in mentions if not _is_explanatory_house_mention(answer_text, m, calc)]
    else:
        claims = mentions

    # Reject explicit bare-number final/predicted price claims lacking units (e.g., "final price is 17950").
    for bare_m in re.finditer(
        r"\b(?:final|predicted)\s+price\s*(?:is|=|:)\s*(?P<dollar>\$\s*)?"
        r"(?P<num>-?\d+(?:[ ,]\d{3})*(?:\.\d+)?)(?![\d.])"
        r"(?:\s*(?P<unit>thousands?\s+of\s+dollars?|thousand(?:\s+dollars?)?|k(?:\s+dollars?)?|"
        r"millions?\s+of\s+dollars?|million(?:\s+dollars?)?|dollars?))?(?![A-Za-z0-9_])",
        answer_text,
        flags=re.IGNORECASE,
    ):
        if not (bare_m.group("dollar") or bare_m.group("unit")):
            return [
                f"House price final statement '{bare_m.group(0)}' is missing currency/scale units or disagrees with ${pred_d:,.0f}."
            ]

    if not claims:
        return [
            f"House price answer must state a price with explicit units matching ${pred_d:,.0f} (e.g. ${pred_d:,.0f} or {pred_d / 1000.0:g} thousand dollars)."
        ]

    allowed_targets = [pred_d]
    if resid_d is not None:
        allowed_targets.extend([resid_d, abs(resid_d)])

    for m in claims:
        if not any(abs(m["dollars"] - tgt) <= tolerance for tgt in allowed_targets):
            return [
                f"House price stated amount '{m['raw']}' (${m['dollars']:,.2f}) contradicts verified Python result ${pred_d:,.2f}."
            ]

    final_claim = claims[-1]
    if not any(abs(final_claim["dollars"] - tgt) <= tolerance for tgt in allowed_targets):
        return [
            f"Final house price '{final_claim['raw']}' contradicts verified Python result ${pred_d:,.2f}."
        ]
    return []


_CITATION_SPAN_RE = re.compile(
    r"\b(?:Table|Figure|Section|Equation|Eq\.?|Page|p\.?)\s+[A0-9]+(?:\.[0-9]+)*\b",
    re.IGNORECASE,
)
_FUNC_ARG_RE = re.compile(r"\b(?:exp|sigmoid|e\^)\s*\([^)]*\)", re.IGNORECASE)
_UNIT_SUM_RE = re.compile(
    r"\b(?:sums?|add(?:s|\s+up)?|total(?:s|ing)?)\s+(?:to|of)\s+1(?:\.0+)?\b",
    re.IGNORECASE,
)
_INPUT_ASSIGN_RE = re.compile(
    r"\b(?:prior(?:\s+probability)?|prevalence|sensitivity|true\s+positive\s+rate|tpr|"
    r"false\s+positive\s+rate|fpr|population|old\s+weight|learning\s+rate|gradient|"
    r"numerator|denominator|step(?:\s+size)?|"
    r"tp|fp|fn|tn|out\s+of)\s*(?:is|was|of|=|:|at|equals)?\s*"
    r"-?\d+(?:[ ,]\d{3})*(?:\.\d+)?\s*(?:%|percent)?\b",
    re.IGNORECASE,
)
_POP_COUNT_RE = re.compile(
    r"\b\d+(?:[ ,]\d{3})*(?:\.\d+)?\s+(?:people|patients|individuals|cases|examples|"
    r"true\s+positives?|false\s+positives?|positive\s+tests?)\b",
    re.IGNORECASE,
)
_PROB_METRICS = {"precision", "recall", "accuracy", "specificity", "f1"}
_UNIT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(-?\d+(?:[ ,]\d{3})*(?:\.\d+)?)\s*(%|percent)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


def _neutralize_non_result_spans(text: str, *, mask_inputs: bool = True, mask_pop_counts: bool = False) -> str:
    cleaned = _CITATION_SPAN_RE.sub(" ", text)
    cleaned = _FUNC_ARG_RE.sub(" ", cleaned)
    cleaned = _UNIT_SUM_RE.sub(" ", cleaned)
    if mask_inputs:
        cleaned = _INPUT_ASSIGN_RE.sub(" ", cleaned)
    if mask_pop_counts:
        cleaned = _POP_COUNT_RE.sub(" ", cleaned)
    return cleaned


def _extract_unit_numbers(text: str) -> list[dict[str, Any]]:
    norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    norm = re.sub(r"(?<=\d) (?=\d{3}\b)", "", norm)
    tokens: list[dict[str, Any]] = []
    for m in _UNIT_NUM_RE.finditer(norm):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        is_pct = bool(m.group(2))
        tokens.append(
            {
                "raw": m.group(0).strip(),
                "value": val,
                "is_percent": is_pct,
                "start": m.start(),
                "end": m.end(),
            }
        )
    return tokens


_DUAL_TOKEN_SEP_RE = re.compile(
    r"^\s*(?:\(?\s*(?:≈|~|about|approx\.?|approximately|roughly|i\.e\.?|or(?:\s+about)?|/)\s*|\()\s*$",
    re.IGNORECASE,
)


def _collapse_dual_tokens(tokens: list[dict[str, Any]], *, unit_mode: str, norm_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Collapse paired decimal/percentage forms like '0.6590 (65.90%)' or '0.659 (≈66%)' and flag internal contradictions."""
    collapsed: list[dict[str, Any]] = []
    i = 0
    while i < len(tokens):
        cur = tokens[i]
        if i + 1 < len(tokens) and unit_mode == "probability":
            nxt = tokens[i + 1]
            between = norm_text[cur["end"] : nxt["start"]].strip().lower()
            if cur["is_percent"] != nxt["is_percent"] and (not between or _DUAL_TOKEN_SEP_RE.fullmatch(between)):
                p1 = cur["value"] / 100.0 if cur["is_percent"] else cur["value"]
                p2 = nxt["value"] / 100.0 if nxt["is_percent"] else nxt["value"]
                if not (0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0) or abs(p1 - p2) > 0.015:
                    return [], True
                collapsed.append(
                    {
                        "raw": f"{cur['raw']} ({nxt['raw']})",
                        "value": p2 if cur["is_percent"] else p1,
                        "is_percent": False,
                        "start": cur["start"],
                        "end": nxt["end"],
                    }
                )
                i += 2
                continue
        collapsed.append(cur)
        i += 1
    return collapsed, False


def _token_to_target_value(tok: dict[str, Any], unit_mode: str) -> float | None:
    val = tok["value"]
    if unit_mode == "probability":
        if tok["is_percent"]:
            return val / 100.0 if 0.0 <= val <= 100.0 else None
        return val if 0.0 <= val <= 1.0 else None
    if tok["is_percent"]:
        return None
    return val


def _score_labeled_metrics(answer_text: str, targets: dict[str, float], tol: float) -> dict[str, Any]:
    cleaned = _neutralize_non_result_spans(answer_text, mask_inputs=True, mask_pop_counts=True)
    metric_re = re.compile(
        r"\b(precision|recall|accuracy|specificity|f1(?:\s*[-\s]?score)?)\b",
        re.IGNORECASE,
    )
    matches = list(metric_re.finditer(cleaned))
    if not matches:
        return {"ok": False, "unscorable": True, "reason": "no_labeled_metrics_found", "extracted": {}}

    extracted: dict[str, float | None] = {}
    has_invalid_unit = False
    for idx, m in enumerate(matches):
        name = "f1" if m.group(1).lower().startswith("f1") else m.group(1).lower()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        sent_end_m = re.search(r"(?<!\d)[.;\n](?!\d)", cleaned[m.end() : seg_end])
        if sent_end_m:
            seg_end = m.end() + sent_end_m.start()
        segment = cleaned[m.end() : seg_end]

        # Conjoined "Precision and recall are ..." leaves precision segment empty; avoid misassigning recall.
        if re.match(r"^\s*(?:,|and|&)\s*$", segment, flags=re.IGNORECASE):
            continue

        if "=" in segment:
            segment = segment.rsplit("=", 1)[1]

        tokens = _extract_unit_numbers(segment)
        collapsed, contradicted = _collapse_dual_tokens(tokens, unit_mode="probability", norm_text=segment)
        if contradicted:
            return {"ok": False, "unscorable": False, "reason": f"contradictory_dual_value:{name}", "extracted": extracted}
        if not collapsed:
            continue

        last_tok = collapsed[-1]
        val = _token_to_target_value(last_tok, "probability")
        if val is None:
            has_invalid_unit = True
            extracted[name] = None
        else:
            extracted[name] = val

    if not extracted and not has_invalid_unit:
        return {"ok": False, "unscorable": True, "reason": "metrics_without_numeric_values", "extracted": {}}

    for metric_name, target_val in targets.items():
        got = extracted.get(metric_name)
        if got is None:
            return {
                "ok": False,
                "unscorable": False,
                "reason": f"missing_or_invalid_metric:{metric_name}",
                "extracted": extracted,
            }
        if abs(got - target_val) > tol:
            return {
                "ok": False,
                "unscorable": False,
                "reason": f"metric_mismatch:{metric_name} got={got} expected={target_val}",
                "extracted": extracted,
            }
    return {"ok": True, "unscorable": False, "reason": "matched", "extracted": extracted}


def _score_softmax_list(answer_text: str, targets: list[float], tol: float) -> dict[str, Any]:
    cleaned = _neutralize_non_result_spans(answer_text, mask_inputs=False, mask_pop_counts=False)
    # Mask input score lists and per-score arrow prefixes ("scores of 2.0, 1.0, and 0.1", "for score 0.1:").
    cleaned = re.sub(
        r"\b(?:raw\s+)?(?:scores?|logits?|inputs?)\s*(?:of|=|:|are|is)?\s*\[?\s*"
        r"-?\d+(?:\.\d+)?(?:\s*(?:,\s*(?:and\s+)?|\band\b\s*)-?\d+(?:\.\d+)?)+\s*\]?",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:raw\s+)?(?:scores?|logits?|inputs?)\s*(?:of|=|:|is)?\s*-?\d+(?:\.\d+)?\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"(?:^|[\n,;•\-]\s*)(?:for\s+)?-?\d+(?:\.\d+)?\s*(?:->|→|=>|:)\s*",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )

    n = len(targets)
    clauses = [c.strip() for c in re.split(r"(?<!\d)[.;\n](?!\d)", cleaned) if c.strip()]
    clause_probs: list[list[float]] = []
    all_probs: list[float] = []
    for clause in clauses:
        sub = clause.rsplit("=", 1)[1] if "=" in clause else clause
        # Handle trailing/summary parenthetical vector restatements like "0.659, 0.242, and 0.099 (≈66%, 24%, 10%)".
        paren_matches = list(re.finditer(r"\(([^)]*)\)", sub))
        main_text = re.sub(r"\([^)]*\)", " ", sub)
        main_vals = [
            p
            for tok in _extract_unit_numbers(main_text)
            if (p := _token_to_target_value(tok, "probability")) is not None
        ]
        handled_summary_paren = False
        if len(main_vals) >= n and paren_matches:
            for pm in paren_matches:
                p_vals = [
                    p
                    for tok in _extract_unit_numbers(pm.group(1))
                    if (p := _token_to_target_value(tok, "probability")) is not None
                ]
                if len(p_vals) == n:
                    if not all(abs(a - b) <= 0.015 for a, b in zip(main_vals[-n:], p_vals)):
                        return {"ok": False, "unscorable": False, "reason": "contradictory_dual_probability", "extracted": []}
                    handled_summary_paren = True
        if handled_summary_paren:
            vals = main_vals
        else:
            toks = _extract_unit_numbers(sub)
            collapsed, contradicted = _collapse_dual_tokens(toks, unit_mode="probability", norm_text=sub)
            if contradicted:
                return {"ok": False, "unscorable": False, "reason": "contradictory_dual_probability", "extracted": []}
            vals = []
            for tok in collapsed:
                p = _token_to_target_value(tok, "probability")
                if p is not None:
                    vals.append(p)
        if vals:
            clause_probs.append(vals)
            all_probs.extend(vals)

    if not all_probs:
        return {"ok": False, "unscorable": True, "reason": "no_probabilities_found", "extracted": []}

    full_groups = [grp for grp in clause_probs if len(grp) >= n]
    if full_groups:
        candidate = full_groups[-1][-n:]
    elif len(all_probs) >= n:
        candidate = all_probs[-n:]
    else:
        return {
            "ok": False,
            "unscorable": False,
            "reason": f"missing_probability_values: got {len(all_probs)} expected {n}",
            "extracted": all_probs,
        }

    if not all(abs(got - exp) <= tol for got, exp in zip(candidate, targets)):
        return {
            "ok": False,
            "unscorable": False,
            "reason": f"softmax_mismatch: got={candidate} expected={targets}",
            "extracted": candidate,
        }
    return {"ok": True, "unscorable": False, "reason": "matched", "extracted": candidate}


def _score_scalar_result(
    answer_text: str,
    target: float,
    tol: float,
    *,
    unit_mode: str,
) -> dict[str, Any]:
    cleaned = _neutralize_non_result_spans(
        answer_text,
        mask_inputs=True,
        mask_pop_counts=(unit_mode == "probability"),
    )
    clauses = [c.strip() for c in re.split(r"(?<!\d)[.;\n!?](?!\d)", cleaned) if c.strip()]
    clause_candidates: list[float | None] = []
    saw_numeric_attempt = False

    for clause in clauses:
        sub = clause.rsplit("=", 1)[1] if "=" in clause else clause
        toks = _extract_unit_numbers(sub)
        collapsed, contradicted = _collapse_dual_tokens(toks, unit_mode=unit_mode, norm_text=sub)
        if contradicted:
            return {"ok": False, "unscorable": False, "reason": "contradictory_dual_value", "extracted": None}
        if not collapsed:
            continue
        saw_numeric_attempt = True
        val = _token_to_target_value(collapsed[-1], unit_mode)
        clause_candidates.append(val)

    if not saw_numeric_attempt:
        return {"ok": False, "unscorable": True, "reason": "no_numeric_result_found", "extracted": None}

    final_val = clause_candidates[-1]
    if final_val is None:
        return {"ok": False, "unscorable": False, "reason": f"invalid_unit_for_{unit_mode}", "extracted": None}
    if abs(final_val - target) > tol:
        return {
            "ok": False,
            "unscorable": False,
            "reason": f"scalar_mismatch: got={final_val} expected={target}",
            "extracted": final_val,
        }
    return {"ok": True, "unscorable": False, "reason": "matched", "extracted": final_val}


def score_calculation_response(
    answer_text: str,
    expected_calc: dict[str, Any],
    question_text: str = "",
) -> dict[str, Any]:
    """Score a natural-language calculation answer against a structured numerical reference."""
    if not isinstance(answer_text, str) or not answer_text.strip():
        return {"ok": False, "unscorable": True, "reason": "empty_answer", "extracted": None}
    if answer_text.strip() == "I could not find that information in the supplied book.":
        return {"ok": False, "unscorable": False, "reason": "refusal", "extracted": None}

    fn_name = str(expected_calc.get("function_name", ""))
    tol = float(expected_calc.get("tolerance", 1e-3))

    if fn_name == "calculate_house_price":
        errs = _verify_house_price_answer(
            answer_text,
            expected_dollars=float(expected_calc["result"]),
            tolerance=float(expected_calc.get("tolerance", 1.0)),
        )
        return {
            "ok": not errs,
            "unscorable": False,
            "reason": errs[0] if errs else "matched",
            "extracted": [m["raw"] for m in _extract_monetary_mentions(answer_text)],
        }

    if fn_name == "evaluate_decision_tree":
        fake_calc = CalculationResult(
            function_name="evaluate_decision_tree",
            formula="",
            substituted="",
            intermediate_values=expected_calc.get("intermediate_values", {}),
            result=str(expected_calc.get("outcome", expected_calc.get("result", ""))),
            unit="decision",
            summary_text="",
            expected_outcome=str(expected_calc.get("outcome", expected_calc.get("result", ""))),
        )
        errs = _verify_decision_outcome_text(answer_text, fake_calc)
        return {
            "ok": not errs,
            "unscorable": False,
            "reason": errs[0] if errs else "matched",
            "extracted": fake_calc.expected_outcome,
        }

    metric_targets = {
        k: float(v)
        for k, v in expected_calc.items()
        if k in _PROB_METRICS and isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    if not metric_targets and isinstance(expected_calc.get("result"), dict):
        metric_targets = {
            k: float(v)
            for k, v in expected_calc["result"].items()
            if k in _PROB_METRICS and isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    if metric_targets:
        return _score_labeled_metrics(answer_text, metric_targets, tol)

    target = expected_calc.get("result")
    if isinstance(target, list):
        return _score_softmax_list(answer_text, [float(x) for x in target], tol)

    if isinstance(target, (int, float)) and not isinstance(target, bool):
        prob_fns = {"calculate_bayes_posterior", "calculate_sigmoid"}
        unit_mode = (
            "probability"
            if fn_name in prob_fns or str(expected_calc.get("unit", "")).lower() in ("probability", "proportion")
            else "scalar"
        )
        return _score_scalar_result(answer_text, float(target), tol, unit_mode=unit_mode)

    return {"ok": False, "unscorable": True, "reason": "unsupported_reference_schema", "extracted": None}


def verify_answer_against_calculation(answer_text: str, calc: CalculationResult) -> list[str]:
    """Verify that LLM prose does not contradict the Python-computed calculation."""
    if calc.expected_outcome:
        return _verify_decision_outcome_text(answer_text, calc)

    if calc.function_name == "calculate_house_price":
        return _verify_house_price_answer(answer_text, calc, tolerance=1.0)

    if calc.function_name == "calculate_softmax" and isinstance(calc.result, list):
        scored = _score_softmax_list(answer_text, [float(x) for x in calc.result], tol=0.005)
        return [] if scored["ok"] else [scored["reason"]]

    if calc.function_name == "calculate_confusion_metrics" and isinstance(calc.result, dict):
        # Verify any named metrics present in prose, and ensure at least one target metric appears accurately.
        cleaned = _neutralize_non_result_spans(answer_text, mask_inputs=True, mask_pop_counts=True)
        mentioned = {
            m.lower()
            for m in re.findall(r"\b(precision|recall|accuracy|specificity|f1)\b", cleaned, flags=re.IGNORECASE)
            if m.lower() in calc.result
        }
        if mentioned:
            sub_targets = {m: float(calc.result[m]) for m in mentioned}
            scored = _score_labeled_metrics(answer_text, sub_targets, tol=0.015)
            return [] if scored["ok"] else [scored["reason"]]

    if isinstance(calc.result, (int, float)) and not isinstance(calc.result, bool):
        target = float(calc.result)
        unit_mode = "probability" if calc.function_name in {"calculate_bayes_posterior", "calculate_sigmoid"} else "scalar"
        tol = max(0.01 if unit_mode == "scalar" else 0.005, abs(target) * 0.015)
        scored = _score_scalar_result(answer_text, target, tol, unit_mode=unit_mode)
        if scored["ok"]:
            return []
        if scored["unscorable"]:
            return ["Calculated question answered without stating any numeric result."]
        return [scored["reason"]]

    if not calc.expected_numbers:
        return []

    nums_in_answer = _extract_numeric_tokens(answer_text)
    if not nums_in_answer:
        return ["Calculated question answered without stating any numeric result."]

    for target in calc.expected_numbers:
        tol = max(0.5 if isinstance(target, float) and target >= 10 else 0.02, abs(float(target)) * 0.015)
        if any(abs(num - float(target)) <= tol for num in nums_in_answer):
            return []
    return [f"Answer numeric output did not match Python-computed target values {calc.expected_numbers}."]

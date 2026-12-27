"""Statistical Critic Agent combining deterministic checks with Gemini reasoning.

Auditing Flow:
1. Normalize and sanitize experiment payloads (``ExperimentResult``, ``dict``, or JSON
   strings), failing gracefully on missing metrics or malformed outputs.
2. Run deterministic statistical gates via ``run_deterministic_checks``:
   - ``p < 0.05`` significance threshold (``validate_p_value``)
   - Valid, finite 95% confidence interval excluding ``0.0`` (``validate_confidence_interval``)
   - Positive sample size meeting ``n >= 30`` per group (``validate_sample_size``)
   - Effect size advisory check (``|d| >= 0.20``)
3. Request structured peer-review feedback from Gemini and enforce deterministic
   gating via ``enforce_verdict_thresholds`` (auto-rejecting if any gate fails).
4. Serialize strict RFC 8259 JSON audit payloads (``build_structured_audit_payload`` and
   ``format_structured_audit_json``) alongside Markdown reports saved via
   ``save_critic_review``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from agents.experiment_runner import ExperimentResult
from agents.multimodal_analyst import DEFAULT_MODEL, get_gemini_api_key
from pipelines.pdf_parser import sanitize_filename

ALPHA_THRESHOLD = 0.05
MIN_SAMPLE_SIZE = 30
MIN_EFFECT_SIZE = 0.20


@dataclass(frozen=True)
class DeterministicAudit:
    """Deterministic statistical validity checks on an experiment outcome."""

    p_value_significant: bool
    confidence_interval_valid: bool
    confidence_interval_excludes_zero: bool
    sample_size_adequate: bool
    effect_size_meaningful: bool
    passed_all_required: bool
    failure_reasons: list[str]


class CriticReviewSchema(BaseModel):
    """Structured statistical review produced by Gemini."""

    verdict: Literal["APPROVED", "REJECTED"] = Field(
        ...,
        description="Overall statistical and methodological verdict.",
    )
    p_value_audit: str = Field(
        ...,
        description="Assessment of the reported p-value against alpha=0.05 and test choice.",
    )
    confidence_interval_audit: str = Field(
        ...,
        description="Assessment of the 95% confidence interval width, bounds, and zero-exclusion.",
    )
    sample_size_and_rigor_audit: str = Field(
        ...,
        description="Assessment of sample size, effect size, and simulation assumptions.",
    )
    statistical_feedback: list[str] = Field(
        default_factory=list,
        description="Specific strengths or statistical concerns observed in the experiment.",
    )
    revision_recommendations: list[str] = Field(
        default_factory=list,
        description="Actionable statistical or experimental improvements.",
    )
    executive_summary: str = Field(
        ...,
        description="Concise 2-3 sentence summary justifying the verdict.",
    )


@dataclass(frozen=True)
class CriticReviewResult:
    """Final critic verdict, audit details, and rendered Markdown review."""

    arxiv_id: str
    paper_title: str
    verdict: Literal["APPROVED", "REJECTED"]
    deterministic_audit: DeterministicAudit
    review: CriticReviewSchema
    markdown_review: str
    model: str


def _coerce_finite_float(value: Any) -> float | None:
    """Safely convert numeric values to a finite float, rejecting None, bools, and NaN/Inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _coerce_int(value: Any) -> int | None:
    """Safely convert an integer-like value while rejecting booleans and non-integral floats."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except ValueError:
            return None
    return None


def _format_float_or_na(value: Any, fmt: str = ".4f") -> str:
    """Format a numeric metric safely, returning 'N/A' for missing or invalid values."""
    numeric = _coerce_finite_float(value)
    return format(numeric, fmt) if numeric is not None else "N/A"


def validate_p_value(p_value: Any, alpha: float = ALPHA_THRESHOLD) -> bool:
    """Return True if p_value is finite and strictly below alpha (default p < 0.05)."""
    numeric = _coerce_finite_float(p_value)
    return numeric is not None and (0.0 <= numeric < alpha)


def validate_confidence_interval(ci: Any) -> tuple[bool, bool]:
    """Validate a 95% confidence interval and check whether it excludes zero.

    Returns:
        Tuple ``(is_valid, excludes_zero)`` where ``is_valid`` confirms two finite
        ordered bounds ``low < high`` and ``excludes_zero`` confirms ``0.0`` lies
        outside ``[low, high]``.
    """
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return False, False
    low = _coerce_finite_float(ci[0])
    high = _coerce_finite_float(ci[1])
    if low is None or high is None or low >= high:
        return False, False
    excludes_zero = low > 0.0 or high < 0.0
    return True, excludes_zero


def validate_sample_size(
    sample_size: Any, min_samples: int = MIN_SAMPLE_SIZE
) -> bool:
    """Return True if sample_size is positive and meets the minimum threshold (n >= 30)."""
    parsed = _coerce_int(sample_size)
    return parsed is not None and parsed > 0 and parsed >= min_samples


def enforce_verdict_thresholds(
    llm_verdict: Literal["APPROVED", "REJECTED"],
    audit: DeterministicAudit,
) -> Literal["APPROVED", "REJECTED"]:
    """Enforce deterministic p-value, CI, and sample-size gates on the final verdict."""
    return llm_verdict if audit.passed_all_required else "REJECTED"


def normalize_experiment_result(
    experiment: ExperimentResult | dict[str, Any] | str,
    arxiv_id: str = "unknown",
) -> tuple[ExperimentResult | None, list[str]]:
    """Safely normalize an ExperimentResult, dict, or JSON string into ExperimentResult.

    Returns:
        ``(normalized_result, diagnostic_errors)``. If the payload is malformed JSON
        or non-mapping data, ``normalized_result`` is ``None`` with clear diagnostics.
    """
    diagnostics: list[str] = []
    if isinstance(experiment, ExperimentResult):
        return experiment, diagnostics

    raw: Any = experiment
    if isinstance(experiment, str):
        try:
            raw = json.loads(experiment)
        except json.JSONDecodeError as exc:
            return None, [f"Malformed JSON experiment output: {exc.msg} (line {exc.lineno})."]

    if not isinstance(raw, dict):
        return None, [
            f"Malformed experiment output: expected ExperimentResult, dict, or JSON string, got {type(raw).__name__}."
        ]

    p_val = _coerce_finite_float(raw.get("p_value"))
    if p_val is None:
        diagnostics.append(f"Missing or invalid p_value in experiment output: {raw.get('p_value')!r}.")
    effect = _coerce_finite_float(raw.get("effect_size"))
    if effect is None:
        diagnostics.append(f"Missing or invalid effect_size in experiment output: {raw.get('effect_size')!r}.")
    sample_n = _coerce_int(raw.get("sample_size"))
    if sample_n is None:
        diagnostics.append(f"Missing or invalid sample_size in experiment output: {raw.get('sample_size')!r}.")
    base_mean = _coerce_finite_float(raw.get("baseline_mean"))
    prop_mean = _coerce_finite_float(raw.get("proposed_mean"))

    ci_raw = raw.get("confidence_interval_95")
    ci_list = (
        [c for c in ci_raw]
        if isinstance(ci_raw, (list, tuple))
        else []
    )

    normalized = ExperimentResult(
        arxiv_id=str(raw.get("arxiv_id") or arxiv_id),
        script_path=Path(str(raw.get("script_path") or "unavailable_experiment.py")),
        hypothesis_tested=str(raw.get("hypothesis_tested") or "(missing hypothesis)"),
        experiment_design=str(raw.get("experiment_design") or "(missing design)"),
        p_value=p_val if p_val is not None else float("nan"),
        confidence_interval_95=ci_list,
        effect_size=effect if effect is not None else float("nan"),
        sample_size=sample_n if sample_n is not None else 0,
        baseline_mean=base_mean if base_mean is not None else float("nan"),
        proposed_mean=prop_mean if prop_mean is not None else float("nan"),
        execution_logs=str(raw.get("execution_logs") or ""),
        raw_metrics=raw,
    )
    return normalized, diagnostics


def run_deterministic_checks(
    experiment: ExperimentResult | dict[str, Any] | str,
) -> DeterministicAudit:
    """Validate p < 0.05, 95% confidence interval, minimum sample size, and effect size."""
    normalized, parse_diagnostics = normalize_experiment_result(experiment)
    if normalized is None:
        return DeterministicAudit(
            p_value_significant=False,
            confidence_interval_valid=False,
            confidence_interval_excludes_zero=False,
            sample_size_adequate=False,
            effect_size_meaningful=False,
            passed_all_required=False,
            failure_reasons=parse_diagnostics,
        )

    failures: list[str] = []

    p_val = _coerce_finite_float(getattr(normalized, "p_value", None))
    p_significant = validate_p_value(p_val, alpha=ALPHA_THRESHOLD)
    if p_val is None:
        failures.append(
            f"Missing or non-finite p_value ({getattr(normalized, 'p_value', None)!r}); cannot verify p < {ALPHA_THRESHOLD}."
        )
    elif not p_significant:
        failures.append(
            f"p_value={p_val} does not satisfy 0 <= p < {ALPHA_THRESHOLD}."
        )

    ci = getattr(normalized, "confidence_interval_95", None)
    ci_valid, ci_excludes_zero = validate_confidence_interval(ci)
    if not ci_valid:
        failures.append(
            f"Missing or malformed 95% confidence interval: {ci!r} (expected two finite ordered numbers [low, high])."
        )
    elif not ci_excludes_zero:
        failures.append(
            f"95% confidence interval {ci} includes 0.0 (no statistically clear difference)."
        )

    raw_n = getattr(normalized, "sample_size", None)
    parsed_n = _coerce_int(raw_n)
    sample_ok = validate_sample_size(raw_n, min_samples=MIN_SAMPLE_SIZE)
    if parsed_n is None:
        failures.append(f"Missing or non-integer sample_size: {raw_n!r}.")
    elif parsed_n <= 0:
        failures.append(
            f"Non-positive sample_size={parsed_n}; must be positive and >= {MIN_SAMPLE_SIZE}."
        )
    elif not sample_ok:
        failures.append(
            f"sample_size={parsed_n} is below minimum threshold ({MIN_SAMPLE_SIZE})."
        )

    effect_val = _coerce_finite_float(getattr(normalized, "effect_size", None))
    effect_ok = effect_val is not None and abs(effect_val) >= MIN_EFFECT_SIZE
    if effect_val is None:
        failures.append(
            f"Missing or non-finite effect_size ({getattr(normalized, 'effect_size', None)!r})."
        )
    elif not effect_ok:
        failures.append(
            f"|effect_size|={abs(effect_val):.4f} is below {MIN_EFFECT_SIZE}."
        )

    passed_required = p_significant and ci_valid and ci_excludes_zero and sample_ok
    return DeterministicAudit(
        p_value_significant=p_significant,
        confidence_interval_valid=ci_valid,
        confidence_interval_excludes_zero=ci_excludes_zero,
        sample_size_adequate=sample_ok,
        effect_size_meaningful=effect_ok,
        passed_all_required=passed_required,
        failure_reasons=failures,
    )


def build_structured_audit_payload(
    arxiv_id: str,
    paper_title: str,
    verdict: Literal["APPROVED", "REJECTED"],
    experiment: ExperimentResult,
    audit: DeterministicAudit,
    review: CriticReviewSchema,
    model: str,
) -> dict[str, object]:
    """Build a structured JSON-serializable audit dictionary with explicit PASS/FAIL flags."""
    ci_passed = audit.confidence_interval_valid and audit.confidence_interval_excludes_zero
    return {
        "arxiv_id": arxiv_id,
        "paper_title": paper_title,
        "verdict": verdict,
        "model": model,
        "thresholds": {
            "alpha_p_value": ALPHA_THRESHOLD,
            "min_sample_size": MIN_SAMPLE_SIZE,
            "min_effect_size": MIN_EFFECT_SIZE,
        },
        "checks": {
            "p_value": {
                "status": "PASS" if audit.p_value_significant else "FAIL",
                "passed": audit.p_value_significant,
                "observed": experiment.p_value,
                "threshold": f"< {ALPHA_THRESHOLD}",
            },
            "confidence_interval_95": {
                "status": "PASS" if ci_passed else "FAIL",
                "passed": ci_passed,
                "observed": experiment.confidence_interval_95,
                "valid_bounds": audit.confidence_interval_valid,
                "excludes_zero": audit.confidence_interval_excludes_zero,
            },
            "sample_size": {
                "status": "PASS" if audit.sample_size_adequate else "FAIL",
                "passed": audit.sample_size_adequate,
                "observed": experiment.sample_size,
                "threshold": f">= {MIN_SAMPLE_SIZE}",
            },
            "effect_size": {
                "status": "PASS" if audit.effect_size_meaningful else "FAIL",
                "passed": audit.effect_size_meaningful,
                "observed": experiment.effect_size,
                "threshold": f">= {MIN_EFFECT_SIZE}",
            },
        },
        "deterministic_audit": asdict(audit),
        "experiment_metrics": experiment.to_metrics_dict(),
        "review": review.model_dump(),
    }


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats with None for strict JSON output."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    return value


def format_structured_audit_json(payload: dict[str, object]) -> str:
    """Serialize a structured statistical audit payload to strict formatted JSON."""
    return json.dumps(_sanitize_json_value(payload), indent=2, allow_nan=False)


def _format_critic_markdown(
    arxiv_id: str,
    paper_title: str,
    verdict: Literal["APPROVED", "REJECTED"],
    experiment: ExperimentResult,
    audit: DeterministicAudit,
    review: CriticReviewSchema,
    model: str,
) -> str:
    """Format the critic audit and Gemini review as Markdown with JSON payload."""
    feedback_md = (
        "\n".join(f"- {item}" for item in review.statistical_feedback)
        if review.statistical_feedback
        else "- None."
    )
    revisions_md = (
        "\n".join(f"- {item}" for item in review.revision_recommendations)
        if review.revision_recommendations
        else "- None."
    )
    failures_md = (
        "\n".join(f"- {reason}" for reason in audit.failure_reasons)
        if audit.failure_reasons
        else "- None (all deterministic checks passed)."
    )

    payload = build_structured_audit_payload(
        arxiv_id=arxiv_id,
        paper_title=paper_title,
        verdict=verdict,
        experiment=experiment,
        audit=audit,
        review=review,
        model=model,
    )
    formatted_json = format_structured_audit_json(payload)

    return (
        f"# Statistical Critic Review: {paper_title}\n\n"
        f"- **ArXiv ID:** `{arxiv_id}`\n"
        f"- **Verdict:** **{verdict}**\n"
        f"- **Model:** `{model}`\n"
        f"- **Experiment Script:** `{experiment.script_path}`\n"
        f"- **Enforced Gates:** `p < {ALPHA_THRESHOLD}`, 95% CI excludes `0.0`, `sample_size >= {MIN_SAMPLE_SIZE}`\n\n"
        "## Executive Summary\n"
        f"{review.executive_summary}\n\n"
        "## Deterministic Statistical Checks\n"
        "| Check | Value / Threshold | Passed |\n"
        "| :--- | :--- | :---: |\n"
        f"| p-value (< {ALPHA_THRESHOLD}) | `{_format_float_or_na(experiment.p_value, '.6g')}` | {'PASS' if audit.p_value_significant else 'FAIL'} |\n"
        f"| 95% CI valid & excludes 0 | `{experiment.confidence_interval_95}` | {'PASS' if (audit.confidence_interval_valid and audit.confidence_interval_excludes_zero) else 'FAIL'} |\n"
        f"| Sample size (>= {MIN_SAMPLE_SIZE}) | `{experiment.sample_size}` | {'PASS' if audit.sample_size_adequate else 'FAIL'} |\n"
        f"| Effect size (|d| >= {MIN_EFFECT_SIZE}) | `{_format_float_or_na(experiment.effect_size, '.4f')}` | {'PASS' if audit.effect_size_meaningful else 'WARN'} |\n"
        f"| Baseline vs. Proposed Mean | `{_format_float_or_na(experiment.baseline_mean, '.4f')}` vs. `{_format_float_or_na(experiment.proposed_mean, '.4f')}` | - |\n\n"
        "### Deterministic Failure Reasons\n"
        f"{failures_md}\n\n"
        "## Statistical & Methodological Audit\n"
        f"### P-Value Audit\n{review.p_value_audit}\n\n"
        f"### 95% Confidence Interval Audit\n{review.confidence_interval_audit}\n\n"
        f"### Sample Size & Rigor Audit\n{review.sample_size_and_rigor_audit}\n\n"
        "## Statistical Feedback\n"
        f"{feedback_md}\n\n"
        "## Revision Recommendations\n"
        f"{revisions_md}\n\n"
        "## Structured JSON Output\n"
        "```json\n"
        f"{formatted_json}\n"
        "```\n"
    )


def _build_fallback_review(
    audit: DeterministicAudit, diagnostic_reason: str
) -> CriticReviewSchema:
    """Create a deterministic REJECTED review when LLM output or inputs are malformed."""
    combined_feedback = list(audit.failure_reasons) + [diagnostic_reason]
    return CriticReviewSchema(
        verdict="REJECTED",
        p_value_audit="Deterministic gate evaluated; see failure reasons for p-value diagnostics.",
        confidence_interval_audit="Deterministic gate evaluated; see failure reasons for 95% CI diagnostics.",
        sample_size_and_rigor_audit="Deterministic gate evaluated; see failure reasons for sample size diagnostics.",
        statistical_feedback=combined_feedback,
        revision_recommendations=[
            "Verify experiment outputs include finite p_value, valid 95% CI [low, high], and sample_size >= 30.",
            "Re-run the experiment and critic audit once outputs are valid JSON.",
        ],
        executive_summary=f"REJECTED due to diagnostic failure: {diagnostic_reason}",
    )


def evaluate_experiment(
    arxiv_id: str,
    paper_title: str,
    experiment: ExperimentResult | dict[str, Any] | str,
    report_path: str | Path,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> CriticReviewResult:
    """Evaluate an experiment's statistical validity using deterministic rules and Gemini.

    Executes the full critic auditing pipeline: normalizes raw experiment inputs,
    validates ``p < 0.05``, 95% CI zero-exclusion, and ``sample_size >= 30``,
    queries Gemini for structured statistical reasoning (with fallback on
    malformed outputs), enforces deterministic gates on the final ``APPROVED`` /
    ``REJECTED`` verdict, and renders Markdown + strict JSON audit outputs.
    """
    resolved_key = (api_key or "").strip() or get_gemini_api_key()
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY is required for the Statistical Critic Agent.")

    # Step 1: Normalize raw experiment payloads and run deterministic threshold gates.
    normalized_exp, parse_errors = normalize_experiment_result(experiment, arxiv_id=arxiv_id)
    audit = run_deterministic_checks(experiment)
    if normalized_exp is None:
        diagnostic = "; ".join(parse_errors) or "Malformed experiment payload."
        fallback_exp = ExperimentResult(
            arxiv_id=arxiv_id,
            script_path=Path("unavailable_experiment.py"),
            hypothesis_tested="(malformed experiment output)",
            experiment_design="(unavailable)",
            p_value=float("nan"),
            confidence_interval_95=[],
            effect_size=float("nan"),
            sample_size=0,
            baseline_mean=float("nan"),
            proposed_mean=float("nan"),
            execution_logs="",
            raw_metrics={},
        )
        review = _build_fallback_review(audit, diagnostic)
        markdown = _format_critic_markdown(
            arxiv_id=arxiv_id,
            paper_title=paper_title,
            verdict="REJECTED",
            experiment=fallback_exp,
            audit=audit,
            review=review,
            model=model,
        )
        return CriticReviewResult(
            arxiv_id=arxiv_id,
            paper_title=paper_title,
            verdict="REJECTED",
            deterministic_audit=audit,
            review=review,
            markdown_review=markdown,
            model=model,
        )

    # Step 2: Gather available script/report context and solicit Gemini review.
    script_code = (
        normalized_exp.script_path.read_text(encoding="utf-8")
        if normalized_exp.script_path.is_file()
        else "(experiment script file not found on disk)"
    )
    report_file = Path(report_path)
    analysis_excerpt = (
        report_file.read_text(encoding="utf-8")[:6_000]
        if report_file.is_file()
        else "(analysis report file not found on disk)"
    )

    prompt = (
        "You are a rigorous Statistical Critic Agent reviewing a computational experiment.\n\n"
        f"Paper: {paper_title} ({arxiv_id})\n"
        f"Hypothesis Tested: {normalized_exp.hypothesis_tested}\n"
        f"Experiment Design: {normalized_exp.experiment_design}\n\n"
        "Observed Metrics:\n"
        f"- baseline_mean: {normalized_exp.baseline_mean}\n"
        f"- proposed_mean: {normalized_exp.proposed_mean}\n"
        f"- p_value: {normalized_exp.p_value}\n"
        f"- confidence_interval_95: {normalized_exp.confidence_interval_95}\n"
        f"- effect_size: {normalized_exp.effect_size}\n"
        f"- sample_size: {normalized_exp.sample_size}\n\n"
        "Deterministic Audit Results:\n"
        f"- p_value_significant (< {ALPHA_THRESHOLD}): {audit.p_value_significant}\n"
        f"- confidence_interval_valid: {audit.confidence_interval_valid}\n"
        f"- confidence_interval_excludes_zero: {audit.confidence_interval_excludes_zero}\n"
        f"- sample_size_adequate (>= {MIN_SAMPLE_SIZE}): {audit.sample_size_adequate}\n"
        f"- effect_size_meaningful (|d| >= {MIN_EFFECT_SIZE}): {audit.effect_size_meaningful}\n"
        f"- passed_all_required: {audit.passed_all_required}\n"
        f"- failure_reasons: {audit.failure_reasons}\n\n"
        f"Execution Logs:\n{normalized_exp.execution_logs[:2000]}\n\n"
        f"Experiment Script:\n```python\n{script_code[:4000]}\n```\n\n"
        f"Paper Analysis Context (excerpt):\n{analysis_excerpt}\n\n"
        "Audit the statistical significance, confidence interval validity, sample size adequacy, "
        "and methodological rigor (noting that this is a simulation/synthetic test if applicable). "
        "If `passed_all_required` is False, you MUST return verdict='REJECTED'."
    )

    client = genai.Client(api_key=resolved_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are an exacting peer-review statistician. Never approve an experiment "
                "that fails deterministic statistical checks, and always give concrete, "
                "constructive revision recommendations."
            ),
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=CriticReviewSchema,
        ),
    )

    if isinstance(response.parsed, CriticReviewSchema):
        review = response.parsed
    elif response.text:
        try:
            review = CriticReviewSchema.model_validate_json(response.text)
        except (ValidationError, json.JSONDecodeError) as exc:
            review = _build_fallback_review(
                audit, f"Malformed Gemini JSON review response: {exc}"
            )
    else:
        review = _build_fallback_review(
            audit, "Gemini returned an empty response for the critic review."
        )

    # Step 3: Enforce deterministic gates on the final verdict and render Markdown + JSON.
    final_verdict = enforce_verdict_thresholds(review.verdict, audit)
    if final_verdict != review.verdict:
        review = review.model_copy(
            update={
                "verdict": "REJECTED",
                "statistical_feedback": list(review.statistical_feedback)
                + audit.failure_reasons,
            }
        )

    markdown = _format_critic_markdown(
        arxiv_id=arxiv_id,
        paper_title=paper_title,
        verdict=final_verdict,
        experiment=normalized_exp,
        audit=audit,
        review=review,
        model=model,
    )
    return CriticReviewResult(
        arxiv_id=arxiv_id,
        paper_title=paper_title,
        verdict=final_verdict,
        deterministic_audit=audit,
        review=review,
        markdown_review=markdown,
        model=model,
    )


def save_critic_review(
    critic_result: CriticReviewResult,
    reports_dir: str | Path = Path("data") / "reports",
) -> Path:
    """Save the Critic Agent Markdown and embedded structured JSON audit report to disk."""
    target_dir = Path(reports_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_id = sanitize_filename(critic_result.arxiv_id)
    review_path = target_dir / f"{safe_id}_critic_review.md"
    review_path.write_text(critic_result.markdown_review, encoding="utf-8")
    return review_path

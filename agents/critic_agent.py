"""Statistical Critic Agent combining deterministic checks with Gemini reasoning.

Enforces deterministic statistical significance thresholds (`p < 0.05`, valid
95% confidence intervals excluding zero, and minimum sample size `n >= 30`)
before combining results with structured Gemini peer-review reasoning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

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


def validate_p_value(p_value: float, alpha: float = ALPHA_THRESHOLD) -> bool:
    """Return True if p_value is finite and strictly below alpha (default p < 0.05)."""
    return math.isfinite(p_value) and (0.0 <= p_value < alpha)


def validate_confidence_interval(ci: list[float]) -> tuple[bool, bool]:
    """Validate a 95% confidence interval and check whether it excludes zero.

    Returns:
        Tuple ``(is_valid, excludes_zero)`` where ``is_valid`` confirms two finite
        ordered bounds ``low < high`` and ``excludes_zero`` confirms ``0.0`` lies
        outside ``[low, high]``.
    """
    is_valid = (
        isinstance(ci, list)
        and len(ci) == 2
        and all(math.isfinite(v) for v in ci)
        and ci[0] < ci[1]
    )
    excludes_zero = is_valid and (ci[0] > 0.0 or ci[1] < 0.0)
    return is_valid, excludes_zero


def validate_sample_size(
    sample_size: int, min_samples: int = MIN_SAMPLE_SIZE
) -> bool:
    """Return True if sample_size meets the minimum per-group threshold (n >= 30)."""
    return isinstance(sample_size, int) and sample_size >= min_samples


def enforce_verdict_thresholds(
    llm_verdict: Literal["APPROVED", "REJECTED"],
    audit: DeterministicAudit,
) -> Literal["APPROVED", "REJECTED"]:
    """Enforce deterministic p-value, CI, and sample-size gates on the final verdict."""
    return llm_verdict if audit.passed_all_required else "REJECTED"


def run_deterministic_checks(experiment: ExperimentResult) -> DeterministicAudit:
    """Validate p < 0.05, 95% confidence interval, minimum sample size, and effect size."""
    failures: list[str] = []

    p_val = experiment.p_value
    p_significant = validate_p_value(p_val, alpha=ALPHA_THRESHOLD)
    if not p_significant:
        failures.append(
            f"p_value={p_val} does not satisfy 0 <= p < {ALPHA_THRESHOLD}."
        )

    ci = experiment.confidence_interval_95
    ci_valid, ci_excludes_zero = validate_confidence_interval(ci)
    if not ci_valid:
        failures.append(f"Invalid 95% confidence interval: {ci}.")
    elif not ci_excludes_zero:
        failures.append(
            f"95% confidence interval {ci} includes 0.0 (no statistically clear difference)."
        )

    sample_ok = validate_sample_size(experiment.sample_size, min_samples=MIN_SAMPLE_SIZE)
    if not sample_ok:
        failures.append(
            f"sample_size={experiment.sample_size} is below minimum threshold ({MIN_SAMPLE_SIZE})."
        )

    effect_ok = math.isfinite(experiment.effect_size) and (
        abs(experiment.effect_size) >= MIN_EFFECT_SIZE
    )
    if not effect_ok:
        failures.append(
            f"|effect_size|={abs(experiment.effect_size):.4f} is below {MIN_EFFECT_SIZE}."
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


def format_structured_audit_json(payload: dict[str, object]) -> str:
    """Serialize a structured statistical audit payload to formatted JSON."""
    return json.dumps(payload, indent=2)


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
        f"| p-value (< {ALPHA_THRESHOLD}) | `{experiment.p_value:.6g}` | {'PASS' if audit.p_value_significant else 'FAIL'} |\n"
        f"| 95% CI valid & excludes 0 | `{experiment.confidence_interval_95}` | {'PASS' if (audit.confidence_interval_valid and audit.confidence_interval_excludes_zero) else 'FAIL'} |\n"
        f"| Sample size (>= {MIN_SAMPLE_SIZE}) | `{experiment.sample_size}` | {'PASS' if audit.sample_size_adequate else 'FAIL'} |\n"
        f"| Effect size (|d| >= {MIN_EFFECT_SIZE}) | `{experiment.effect_size:.4f}` | {'PASS' if audit.effect_size_meaningful else 'WARN'} |\n"
        f"| Baseline vs. Proposed Mean | `{experiment.baseline_mean:.4f}` vs. `{experiment.proposed_mean:.4f}` | - |\n\n"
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


def evaluate_experiment(
    arxiv_id: str,
    paper_title: str,
    experiment: ExperimentResult,
    report_path: str | Path,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> CriticReviewResult:
    """Evaluate an experiment's statistical validity using deterministic rules and Gemini."""
    resolved_key = (api_key or "").strip() or get_gemini_api_key()
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY is required for the Statistical Critic Agent.")

    audit = run_deterministic_checks(experiment)
    script_code = experiment.script_path.read_text(encoding="utf-8")
    analysis_excerpt = Path(report_path).read_text(encoding="utf-8")[:6_000]

    prompt = (
        "You are a rigorous Statistical Critic Agent reviewing a computational experiment.\n\n"
        f"Paper: {paper_title} ({arxiv_id})\n"
        f"Hypothesis Tested: {experiment.hypothesis_tested}\n"
        f"Experiment Design: {experiment.experiment_design}\n\n"
        "Observed Metrics:\n"
        f"- baseline_mean: {experiment.baseline_mean}\n"
        f"- proposed_mean: {experiment.proposed_mean}\n"
        f"- p_value: {experiment.p_value}\n"
        f"- confidence_interval_95: {experiment.confidence_interval_95}\n"
        f"- effect_size: {experiment.effect_size}\n"
        f"- sample_size: {experiment.sample_size}\n\n"
        "Deterministic Audit Results:\n"
        f"- p_value_significant (< {ALPHA_THRESHOLD}): {audit.p_value_significant}\n"
        f"- confidence_interval_valid: {audit.confidence_interval_valid}\n"
        f"- confidence_interval_excludes_zero: {audit.confidence_interval_excludes_zero}\n"
        f"- sample_size_adequate (>= {MIN_SAMPLE_SIZE}): {audit.sample_size_adequate}\n"
        f"- effect_size_meaningful (|d| >= {MIN_EFFECT_SIZE}): {audit.effect_size_meaningful}\n"
        f"- passed_all_required: {audit.passed_all_required}\n"
        f"- failure_reasons: {audit.failure_reasons}\n\n"
        f"Execution Logs:\n{experiment.execution_logs[:2000]}\n\n"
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
        review = CriticReviewSchema.model_validate_json(response.text)
    else:
        raise RuntimeError("Gemini returned an empty response for the critic review.")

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
        experiment=experiment,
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
    """Save the Critic Agent review Markdown file to disk."""
    target_dir = Path(reports_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_id = sanitize_filename(critic_result.arxiv_id)
    review_path = target_dir / f"{safe_id}_critic_review.md"
    review_path.write_text(critic_result.markdown_review, encoding="utf-8")
    return review_path

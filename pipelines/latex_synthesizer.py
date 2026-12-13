"""Synthesize a LaTeX research draft from structured discovery findings."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping, Sequence


_LATEX_ESCAPES: tuple[tuple[str, str], ...] = (
    ("\\", r"\textbackslash{}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
)

_BACKSLASH_PLACEHOLDER = "__LATEX_ESCAPED_BACKSLASH__"


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters in plain text strings."""
    escaped = text
    for char, replacement in _LATEX_ESCAPES:
        if char == "\\":
            escaped = escaped.replace(char, _BACKSLASH_PLACEHOLDER)
        else:
            escaped = escaped.replace(char, replacement)
    return escaped.replace(_BACKSLASH_PLACEHOLDER, r"\textbackslash{}")


def format_findings_rows(findings: Sequence[Mapping[str, str]]) -> str:
    """Format finding dictionaries into LaTeX tabular rows."""
    if not findings:
        return r"None reported & No verified claims extracted yet. & N/A \\"

    rows: list[str] = []
    for item in findings:
        source = escape_latex(str(item.get("source", "Unknown Source")).strip())
        claim = escape_latex(str(item.get("claim", "")).strip())
        notes = escape_latex(str(item.get("notes", "Pending verification")).strip())
        rows.append(f"{source} & {claim} & {notes} \\\\")
    return "\n".join(rows)


def synthesize_latex_draft(
    template_path: Path,
    output_path: Path,
    *,
    title: str,
    authors: Iterable[str],
    abstract: str,
    introduction: str,
    methodology: str,
    key_findings: str,
    findings_table: Sequence[Mapping[str, str]],
    conclusion: str,
    draft_date: str | None = None,
) -> Path:
    """Populate research_draft.tex placeholders and write the output .tex file."""
    content = template_path.read_text(encoding="utf-8")

    authors_list = [escape_latex(a.strip()) for a in authors if a and a.strip()]
    authors_str = " \\and ".join(authors_list) if authors_list else "Research Team"
    resolved_date = escape_latex(draft_date or date.today().isoformat())

    replacements: dict[str, str] = {
        "<<PAPER_TITLE>>": escape_latex(title.strip() or "Untitled Scientific Draft"),
        "<<AUTHORS>>": authors_str,
        "<<DATE>>": resolved_date,
        "<<ABSTRACT_TEXT>>": escape_latex(abstract.strip()),
        "<<INTRODUCTION_TEXT>>": escape_latex(introduction.strip()),
        "<<METHODOLOGY_TEXT>>": escape_latex(methodology.strip()),
        "<<KEY_FINDINGS_TEXT>>": escape_latex(key_findings.strip()),
        "<<FINDINGS_TABLE_ROWS>>": format_findings_rows(findings_table),
        "<<CONCLUSION_TEXT>>": escape_latex(conclusion.strip()),
    }

    for placeholder, value in replacements.items():
        content = content.replace(placeholder, value)

    unfilled = re.findall(r"<<[A-Z0-9_]+>>", content)
    if unfilled:
        raise ValueError(f"Unreplaced template placeholders remaining: {unfilled}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    sample_output = synthesize_latex_draft(
        template_path=project_root / "templates" / "research_draft.tex",
        output_path=project_root / "data" / "latex" / "sample_research_draft.tex",
        title="Autonomous Multimodal Scientific Discovery: Preliminary Synthesis",
        authors=["Member 1", "Member 2", "Member 3", "Member 4", "Devyani Thakur"],
        abstract="Preliminary automated synthesis of multimodal research artifacts and hypotheses.",
        introduction="Scientific discovery across literature and figures requires structured evidence tracking.",
        methodology="Multi-agent extraction paired with deterministic validation and LaTeX formatting.",
        key_findings="Initial pipeline scaffolding and configuration checks are operational.",
        findings_table=[
            {
                "source": "Config & QA Module",
                "claim": "Environment and data directories validated prior to execution.",
                "notes": "Verified via unittest",
            }
        ],
        conclusion="Ready for full multimodal findings integration once upstream agents connect.",
    )
    print(f"Generated sample LaTeX draft at: {sample_output}")
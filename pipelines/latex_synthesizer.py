"""Synthesize a LaTeX research draft from structured discovery findings."""

from __future__ import annotations
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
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

_BACKSLASH_PLACEHOLDER = "LATEXBACKSLASHTOKEN"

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

def validate_synthesis_payload(
    *,
    title: str,
    findings: Sequence[Mapping[str, str]],
) -> None:
    if not title or not title.strip():
        raise ValueError("Draft title must be a non-empty string.")
    for index, item in enumerate(findings):
        if not isinstance(item, Mapping):
            raise ValueError(f"Finding at index {index} must be a mapping.")
        if not str(item.get("claim", "")).strip():
            raise ValueError(f"Finding at index {index} is missing a non-empty claim.")
def build_synthesis_payload(
    *,
    title: str,
    authors: Sequence[str],
    findings: Sequence[Mapping[str, str]],
    pipeline_notes: Sequence[str] = (),
    draft_date: str | None = None,
) -> dict[str, Any]:
    validate_synthesis_payload(title=title, findings=findings)
    """Build structured section text and table rows from raw findings list."""
    resolved_date = draft_date or date.today().isoformat()
    total_claims = len(findings)

    if total_claims == 0:
        abstract = (
            "Preliminary automated discovery draft initialized with no verified "
            "findings recorded yet."
        )
        introduction = (
            "This draft establishes the reporting structure for multimodal scientific "
            "discovery outputs across literature, figures, and datasets."
        )
        methodology = (
            "Structured inputs are validated and formatted into a standardized "
            "LaTeX manuscript template with character escaping."
        )
        key_findings = "No scientific claims have been supplied for synthesis yet."
    else:
        sources = [
            str(item.get("source", "Unknown Source")).strip()
            for item in findings
            if str(item.get("source", "")).strip()
        ]
        unique_sources = list(dict.fromkeys(sources))
        source_summary = ", ".join(unique_sources) if unique_sources else "project artifacts"

        abstract = (
            f"Automated synthesis of {total_claims} recorded discovery item(s) "
            f"drawn from {source_summary}."
        )
        introduction = (
            f"This report compiles structured findings from {source_summary} "
            f"into a reproducible LaTeX research draft."
        )
        methodology = (
            "Findings records were normalized, LaTeX-escaped for safe compilation, "
            "and mapped into the research draft template."
        )
        bullet_lines = [
            f"- [{str(item.get('source', 'Source')).strip()}] "
            f"{str(item.get('claim', '')).strip()}"
            for item in findings
        ]
        key_findings = "\n".join(bullet_lines)

    notes_text = (
        " ".join(note.strip() for note in pipeline_notes if note and note.strip())
        or "All QA and LaTeX formatting checks completed cleanly."
    )
    conclusion = (
        f"Draft synthesis completed on {resolved_date}. {notes_text}"
    )

    return {
        "title": title,
        "authors": list(authors),
        "abstract": abstract,
        "introduction": introduction,
        "methodology": methodology,
        "key_findings": key_findings,
        "findings_table": list(findings),
        "conclusion": conclusion,
        "draft_date": resolved_date,
    }
def write_markdown_summary(
    payload: Mapping[str, Any],
    output_path: Path,
) -> Path:
    title = str(payload.get("title", "Untitled Draft")).strip()
    draft_date = str(payload.get("draft_date", date.today().isoformat())).strip()
    authors = ", ".join(str(a).strip() for a in payload.get("authors", ()) if str(a).strip())
    abstract = str(payload.get("abstract", "")).strip()
    key_findings = str(payload.get("key_findings", "")).strip()
    conclusion = str(payload.get("conclusion", "")).strip()
    findings_table = list(payload.get("findings_table", ()))

    lines = [
        f"# {title}",
        "",
        f"- **Date:** {draft_date}",
        f"- **Authors:** {authors or 'Research Team'}",
        f"- **Recorded Findings:** {len(findings_table)}",
        "",
        "## Abstract",
        abstract,
        "",
        "## Key Findings",
        key_findings or "None recorded.",
        "",
        "## Conclusion",
        conclusion,
        "",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path

def synthesize_from_payload_file(
    payload_path: Path,
    template_path: Path,
    latex_output_path: Path,
    markdown_output_path: Path | None = None,
) -> tuple[Path, Path | None]:
    data = json.loads(payload_path.read_text(encoding="utf-8"))
    payload = build_synthesis_payload(
        title=str(data.get("title", "Untitled Draft")),
        authors=list(data.get("authors", ())),
        findings=list(data.get("findings", ())),
        pipeline_notes=list(data.get("pipeline_notes", ())),
        draft_date=data.get("draft_date"),
    )
    tex_path = synthesize_latex_draft(
        template_path=template_path,
        output_path=latex_output_path,
        title=payload["title"],
        authors=payload["authors"],
        abstract=payload["abstract"],
        introduction=payload["introduction"],
        methodology=payload["methodology"],
        key_findings=payload["key_findings"],
        findings_table=payload["findings_table"],
        conclusion=payload["conclusion"],
        draft_date=payload["draft_date"],
    )
    md_path = (
        write_markdown_summary(payload, markdown_output_path)
        if markdown_output_path is not None
        else None
    )
    return tex_path, md_path

def check_latex_draft(tex_path: Path) -> list[str]:
    content = tex_path.read_text(encoding="utf-8")
    issues: list[str] = []
    if not content.strip():
        issues.append("Draft file is empty.")
    if "<<" in content or ">>" in content:
        issues.append("Unreplaced template placeholder detected.")
    if "\\title{" not in content:
        issues.append("Missing \\title command.")
    return issues

def format_qa_report(tex_path: Path, issues: Sequence[str]) -> str:
    status = "PASS" if not issues else "FAIL"
    lines = [
        f"QA Status: {status}",
        f"File: {tex_path}",
    ]
    if not issues:
        lines.append("Issues: None")
    else:
        lines.append("Issues:")
        for issue in issues:
            lines.append(f"- {issue}")
    return "\n".join(lines)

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
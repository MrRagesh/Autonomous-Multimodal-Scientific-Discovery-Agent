"""Unit tests for pipelines.latex_synthesizer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pipelines.latex_synthesizer import (
    escape_latex,
    format_findings_rows,
    synthesize_latex_draft,
)


class TestLatexSynthesizer(unittest.TestCase):
    """Test suite for LaTeX escaping, table rows, and draft synthesis."""

    def test_escapes_special_latex_characters(self) -> None:
        raw = r"100% & $5_a #1 {test} ~ \ path^2"
        escaped = escape_latex(raw)

        self.assertIn(r"\%", escaped)
        self.assertIn(r"\&", escaped)
        self.assertIn(r"\$", escaped)
        self.assertIn(r"\_", escaped)
        self.assertIn(r"\#", escaped)
        self.assertIn(r"\{", escaped)
        self.assertIn(r"\}", escaped)
        self.assertIn(r"\textasciitilde{}", escaped)
        self.assertIn(r"\textasciicircum{}", escaped)
        self.assertIn(r"\textbackslash{}", escaped)

    def test_formats_findings_rows_and_empty_fallback(self) -> None:
        empty_row = format_findings_rows([])
        self.assertIn("None reported", empty_row)

        rows = format_findings_rows(
            [
                {
                    "source": "Paper_A & Figure_1",
                    "claim": "Accuracy improved by 12%",
                    "notes": "Baseline #2",
                }
            ]
        )
        self.assertIn(r"Paper\_A \& Figure\_1", rows)
        self.assertIn(r"Accuracy improved by 12\%", rows)
        self.assertIn(r"Baseline \#2", rows)

    def test_synthesizes_complete_draft_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            template_file = root / "research_draft.tex"
            output_file = root / "out" / "draft.tex"

            template_file.write_text(
                (
                    "\\title{<<PAPER_TITLE>>}\n"
                    "\\author{<<AUTHORS>>}\n"
                    "\\date{<<DATE>>}\n"
                    "<<ABSTRACT_TEXT>>\n"
                    "<<INTRODUCTION_TEXT>>\n"
                    "<<METHODOLOGY_TEXT>>\n"
                    "<<KEY_FINDINGS_TEXT>>\n"
                    "<<FINDINGS_TABLE_ROWS>>\n"
                    "<<CONCLUSION_TEXT>>\n"
                ),
                encoding="utf-8",
            )

            result_path = synthesize_latex_draft(
                template_path=template_file,
                output_path=output_file,
                title="Discovery Report",
                authors=["Devyani Thakur"],
                abstract="Abstract text.",
                introduction="Intro text.",
                methodology="Method text.",
                key_findings="Findings text.",
                findings_table=[
                    {"source": "Doc 1", "claim": "Claim 1", "notes": "Note 1"}
                ],
                conclusion="Conclusion text.",
                draft_date="2026-12-14",
            )

            self.assertTrue(result_path.exists())
            rendered = result_path.read_text(encoding="utf-8")
            self.assertIn("Discovery Report", rendered)
            self.assertIn("Devyani Thakur", rendered)
            self.assertIn("2026-12-14", rendered)
            self.assertNotIn("<<", rendered)

    def test_raises_on_unreplaced_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            template_file = root / "broken_template.tex"
            output_file = root / "out" / "broken.tex"

            template_file.write_text(
                "\\title{<<PAPER_TITLE>>}\n<<UNEXPECTED_TAG>>",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                synthesize_latex_draft(
                    template_path=template_file,
                    output_path=output_file,
                    title="Test",
                    authors=["Devyani"],
                    abstract="A",
                    introduction="I",
                    methodology="M",
                    key_findings="K",
                    findings_table=[],
                    conclusion="C",
                )


if __name__ == "__main__":
    unittest.main()
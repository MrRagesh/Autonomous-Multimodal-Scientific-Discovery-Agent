from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path

from pipelines.latex_synthesizer import (
    build_synthesis_payload,
    escape_latex,
    format_findings_rows,
    synthesize_latex_draft,
    write_markdown_summary,
    validate_synthesis_payload,
    check_latex_draft,
    format_qa_report,
)


class TestLatexSynthesizer(unittest.TestCase):
    def test_validates_payload_title_and_claims(self) -> None:
        with self.assertRaises(ValueError):
            validate_synthesis_payload(title="   ", findings=[])

        with self.assertRaises(ValueError):
            validate_synthesis_payload(
                title="Valid Title",
                findings=[{"source": "Doc_1", "claim": ""}],
            )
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

    def test_builds_payload_with_and_without_findings(self) -> None:
        empty_payload = build_synthesis_payload(
            title="Empty Draft",
            authors=["Devyani Thakur"],
            findings=[],
            draft_date="2026-12-15",
        )
        self.assertIn("no verified findings", empty_payload["abstract"])

        populated_payload = build_synthesis_payload(
            title="Findings Draft",
            authors=["Devyani Thakur"],
            findings=[
                {
                    "source": "Experiment_1",
                    "claim": "Signal-to-noise ratio rose by 18%",
                    "notes": "Verified",
                }
            ],
            pipeline_notes=["Ready for review."],
            draft_date="2026-12-15",
        )
        self.assertIn("1 recorded discovery item(s)", populated_payload["abstract"])
        self.assertIn("Experiment_1", populated_payload["key_findings"])
        self.assertIn("Ready for review.", populated_payload["conclusion"])

    def test_writes_markdown_summary_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            md_path = Path(tmp_dir) / "summary.md"
            payload = build_synthesis_payload(
                title="QA Summary",
                authors=["Devyani Thakur"],
                findings=[
                    {
                        "source": "Module_A",
                        "claim": "Output verified",
                        "notes": "Pass",
                    }
                ],
                draft_date="2026-12-16",
            )
            written = write_markdown_summary(payload, md_path)
            content = written.read_text(encoding="utf-8")

            self.assertTrue(written.exists())
            self.assertIn("# QA Summary", content)
            self.assertIn("2026-12-16", content)
            self.assertIn("Module_A", content)

def test_synthesizes_from_payload_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            template_file = root / "research_draft.tex"
            payload_file = root / "payload.json"
            tex_out = root / "out" / "draft.tex"
            md_out = root / "out" / "summary.md"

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
            payload_file.write_text(
                json.dumps(
                    {
                        "title": "JSON Draft",
                        "authors": ["Devyani Thakur"],
                        "findings": [
                            {
                                "source": "Paper_X",
                                "claim": "Latency dropped 20%",
                                "notes": "Checked",
                            }
                        ],
                        "pipeline_notes": ["Integration ready."],
                        "draft_date": "2026-12-18",
                    }
                ),
                encoding="utf-8",
            )

            tex_path, md_path = synthesize_from_payload_file(
                payload_path=payload_file,
                template_path=template_file,
                latex_output_path=tex_out,
                markdown_output_path=md_out,
            )

            self.assertTrue(tex_path.exists())
            self.assertIsNotNone(md_path)
            assert md_path is not None
            self.assertTrue(md_path.exists())
            self.assertIn("JSON Draft", tex_path.read_text(encoding="utf-8"))
            self.assertIn("# JSON Draft", md_path.read_text(encoding="utf-8"))

def test_checks_latex_draft_issues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            good_draft = root / "good.tex"
            good_draft.write_text("\\title{Ok}\nBody text.", encoding="utf-8")
            self.assertEqual(check_latex_draft(good_draft), [])

            bad_draft = root / "bad.tex"
            bad_draft.write_text("<<MISSING_TITLE>>", encoding="utf-8")
            issues = check_latex_draft(bad_draft)
            self.assertIn("Unreplaced template placeholder detected.", issues)
            self.assertIn("Missing \\title command.", issues)


def test_formats_qa_report(self) -> None:
        path = Path("draft.tex")
        passed = format_qa_report(path, [])
        self.assertIn("QA Status: PASS", passed)
        self.assertIn("Issues: None", passed)

        failed = format_qa_report(path, ["Missing \\title command."])
        self.assertIn("QA Status: FAIL", failed)
        self.assertIn("- Missing \\title command.", failed)
        
                    
if __name__ == "__main__":
    unittest.main()
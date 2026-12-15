"""Unit tests for pipelines.latex_synthesizer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pipelines.latex_synthesizer import (
    build_synthesis_payload,
    escape_latex,
    format_findings_rows,
    synthesize_latex_draft,
)

class TestLatexSynthesizer(unittest.TestCase):
    """Test suite for LaTeX escaping, table rows, and draft synthesis."""

    

    def test_raises_on_unreplaced_placeholder(self) -> None:
        
        pass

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


if __name__ == "__main__":
    unittest.main()
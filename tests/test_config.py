"""Unit tests for utils.config_validator."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.config_validator import validate_environment


class TestConfigValidator(unittest.TestCase):
    """Test suite for environment and runtime directory validation."""

    def test_creates_runtime_data_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
                status = validate_environment(project_root=root)

            self.assertTrue(status["data_dirs_ready"])
            self.assertFalse(status["env_file_exists"])
            self.assertFalse(status["gemini_key_configured"])

            for sub in ("pdfs", "images", "reports", "latex"):
                self.assertTrue((root / "data" / sub).is_dir())

    def test_detects_valid_gemini_key_and_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / ".env").write_text("GEMINI_API_KEY=test_real_key_123\n", encoding="utf-8")

            with patch.dict(os.environ, {"GEMINI_API_KEY": "test_real_key_123"}, clear=False):
                status = validate_environment(project_root=root)

            self.assertTrue(status["env_file_exists"])
            self.assertTrue(status["gemini_key_configured"])
            self.assertTrue(status["data_dirs_ready"])

    def test_rejects_placeholder_gemini_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "your_api_key_here"}, clear=False):
                status = validate_environment(project_root=root)

            self.assertFalse(status["gemini_key_configured"])


if __name__ == "__main__":
    unittest.main()
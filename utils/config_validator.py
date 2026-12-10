"""Environment and directory validation utilities for the discovery pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv


def validate_environment(project_root: Path | None = None) -> dict[str, bool]:
    """Verify .env configuration and ensure runtime data directories exist."""
    root = project_root or Path(__file__).resolve().parent.parent
    load_dotenv(dotenv_path=root / ".env")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_valid_key = bool(api_key) and api_key != "your_api_key_here"

    data_dir = root / "data"
    for sub in ("pdfs", "images", "reports", "latex"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    return {
        "env_file_exists": (root / ".env").exists(),
        "gemini_key_configured": has_valid_key,
        "data_dirs_ready": data_dir.exists(),
    }


if __name__ == "__main__":
    status = validate_environment()
    for check, passed in status.items():
        print(f"[{'OK' if passed else 'MISSING'}] {check}")
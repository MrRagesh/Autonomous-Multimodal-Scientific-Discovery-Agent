# QA, LaTeX Synthesis, and Documentation Guide

Branch: `feature/devyani-qa-latex-docs`

## Directory Structure

- `utils/config_validator.py`: Validates runtime directories and `GEMINI_API_KEY` in `.env`.
- `templates/research_draft.tex`: Base LaTeX research paper template using `<<PLACEHOLDER>>` tags.
- `pipelines/latex_synthesizer.py`: Escapes LaTeX characters, formats findings table rows, fills the template, builds synthesis payloads, and writes Markdown summaries.
- `tests/test_config.py`: Unit tests for directory creation and API key validation.
- `tests/test_latex_synthesizer.py`: Unit tests for escaping, table formatting, draft synthesis, missing placeholder errors, payload building, and Markdown summary generation.

## Running Tests

From the project root with `.venv` active:

```powershell
python -m unittest discover -s tests -v
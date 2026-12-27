"""Persistent, token-budgeted research memory manager for multi-paper runs.

State & Memory Lifecycle:
- **JSON State Persistence (`load` / `save`)**: Serializes structured paper
  records, experiment metrics, critic verdicts, and validated hypotheses to
  `data/memory/research_memory.json` with graceful fallback on missing or
  corrupted state files.
- **History Pruning (`prune_history`, `_enforce_rolling_limit`)**: Bounds
  long-running discovery sessions by retaining the highest-priority and most
  recent records up to `max_papers`.
- **Context-Window Summarization (`get_compressed_context`)**: Compresses stored
  insights into a character-budgeted summary prioritizing `APPROVED` and
  high-confidence entries for downstream prompts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


DEFAULT_MEMORY_PATH = Path("data") / "memory" / "research_memory.json"
DEFAULT_MAX_CONTEXT_CHARS = 6000
DEFAULT_MAX_PAPERS = 50


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class MemoryPaperRecord:
    """Rolling structured summary for a single analyzed paper and its experiment."""

    arxiv_id: str
    title: str
    published_date: str
    core_hypothesis: str
    methodology_summary: str
    key_figure_findings: list[dict[str, str]] = field(default_factory=list)
    research_gaps: list[str] = field(default_factory=list)
    next_step_experiments: list[dict[str, str]] = field(default_factory=list)
    experiment_metrics: dict[str, Any] | None = None
    critic_verdict: str | None = None
    critic_summary: str | None = None
    confidence: float = 0.5
    updated_at: str = field(default_factory=_utc_now_iso)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryPaperRecord:
        """Construct a MemoryPaperRecord safely from a persisted JSON dictionary."""
        return cls(
            arxiv_id=str(data.get("arxiv_id", "")),
            title=str(data.get("title", "")),
            published_date=str(data.get("published_date", "unknown")),
            core_hypothesis=str(data.get("core_hypothesis", "")),
            methodology_summary=str(data.get("methodology_summary", "")),
            key_figure_findings=list(data.get("key_figure_findings") or []),
            research_gaps=list(data.get("research_gaps") or []),
            next_step_experiments=list(data.get("next_step_experiments") or []),
            experiment_metrics=data.get("experiment_metrics"),
            critic_verdict=data.get("critic_verdict"),
            critic_summary=data.get("critic_summary"),
            confidence=float(data.get("confidence", 0.5)),
            updated_at=str(data.get("updated_at") or _utc_now_iso()),
        )


class ResearchMemoryManager:
    """Manages persistent structured research memory across pipeline runs."""

    def __init__(
        self,
        memory_path: str | Path = DEFAULT_MEMORY_PATH,
        max_papers: int = DEFAULT_MAX_PAPERS,
    ) -> None:
        """Initialize memory manager and load existing JSON state if available."""
        if max_papers <= 0:
            raise ValueError("max_papers must be greater than zero.")
        self.memory_path = Path(memory_path)
        self.max_papers = max_papers
        self._records: dict[str, MemoryPaperRecord] = {}
        self._validated_hypotheses: list[dict[str, Any]] = []
        self.load()

    # ------------------------------------------------------------------
    # JSON State Persistence (load / save)
    # ------------------------------------------------------------------
    def load(self) -> None:
        """Load persisted memory from disk, resetting cleanly if missing or malformed."""
        if not self.memory_path.is_file():
            self._records = {}
            self._validated_hypotheses = []
            return

        # Recover cleanly from unreadable or corrupted JSON state files.
        try:
            raw = json.loads(self.memory_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._records = {}
            self._validated_hypotheses = []
            return

        if not isinstance(raw, dict):
            self._records = {}
            self._validated_hypotheses = []
            return

        records_raw = raw.get("papers", {})
        if not isinstance(records_raw, dict):
            records_raw = {}
        self._records = {
            arxiv_id: MemoryPaperRecord.from_dict(record_dict)
            for arxiv_id, record_dict in records_raw.items()
            if isinstance(record_dict, dict)
        }
        validated_raw = raw.get("validated_hypotheses", [])
        self._validated_hypotheses = (
            list(validated_raw) if isinstance(validated_raw, list) else []
        )

    def save(self) -> Path:
        """Persist current memory state to JSON on disk."""
        # Ensure parent directory exists before writing serialized JSON state.
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": _utc_now_iso(),
            "paper_count": len(self._records),
            "papers": {
                arxiv_id: asdict(record)
                for arxiv_id, record in self._records.items()
            },
            "validated_hypotheses": self._validated_hypotheses,
        }
        self.memory_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return self.memory_path

    def record_paper_analysis(
        self,
        arxiv_id: str,
        title: str,
        published_date: str,
        core_hypothesis: str,
        methodology_summary: str,
        key_figure_findings: list[dict[str, str]],
        research_gaps: list[str],
        next_step_experiments: list[dict[str, str]],
        confidence: float = 0.65,
    ) -> MemoryPaperRecord:
        """Upsert Stage 2 multimodal analysis results for a paper."""
        existing = self._records.get(arxiv_id)
        record = MemoryPaperRecord(
            arxiv_id=arxiv_id,
            title=title,
            published_date=published_date,
            core_hypothesis=core_hypothesis,
            methodology_summary=methodology_summary,
            key_figure_findings=key_figure_findings,
            research_gaps=research_gaps,
            next_step_experiments=next_step_experiments,
            experiment_metrics=existing.experiment_metrics if existing else None,
            critic_verdict=existing.critic_verdict if existing else None,
            critic_summary=existing.critic_summary if existing else None,
            confidence=max(0.0, min(1.0, float(confidence))),
            updated_at=_utc_now_iso(),
        )
        self._records[arxiv_id] = record
        self._enforce_rolling_limit()
        self.save()
        return record

    def record_experiment_outcome(
        self,
        arxiv_id: str,
        experiment_metrics: dict[str, Any],
        critic_verdict: str,
        critic_summary: str,
    ) -> MemoryPaperRecord | None:
        """Update a paper's memory record with experiment metrics and critic verdict."""
        record = self._records.get(arxiv_id)
        if record is None:
            return None

        record.experiment_metrics = experiment_metrics
        record.critic_verdict = critic_verdict
        record.critic_summary = critic_summary
        record.updated_at = _utc_now_iso()

        if critic_verdict == "APPROVED":
            record.confidence = max(record.confidence, 0.9)
            self._upsert_validated_hypothesis(
                arxiv_id=arxiv_id,
                title=record.title,
                hypothesis=record.core_hypothesis,
                p_value=experiment_metrics.get("p_value"),
                effect_size=experiment_metrics.get("effect_size"),
                verified_at=record.updated_at,
            )
        else:
            record.confidence = min(record.confidence, 0.45)

        self.save()
        return record

    def _upsert_validated_hypothesis(
        self,
        arxiv_id: str,
        title: str,
        hypothesis: str,
        p_value: Any,
        effect_size: Any,
        verified_at: str,
    ) -> None:
        self._validated_hypotheses = [
            item
            for item in self._validated_hypotheses
            if item.get("arxiv_id") != arxiv_id
        ]
        self._validated_hypotheses.append(
            {
                "arxiv_id": arxiv_id,
                "title": title,
                "hypothesis": hypothesis,
                "p_value": p_value,
                "effect_size": effect_size,
                "verified_at": verified_at,
            }
        )
        self._validated_hypotheses = self._validated_hypotheses[-self.max_papers :]

    # ------------------------------------------------------------------
    # History Pruning & Priority Ranking
    # ------------------------------------------------------------------
    def prune_history(self, max_papers: int | None = None) -> int:
        """Prune older/lower-priority paper records beyond the rolling cap.

        Prevents unbounded state growth across long-running discovery loops by
        sorting records with ``_priority_key`` (``APPROVED`` status, confidence
        score, and recency) and dropping entries past ``limit`` along with any
        orphaned ``validated_hypotheses`` entries.

        Returns:
            Number of paper records removed from memory.
        """
        limit = self.max_papers if max_papers is None else max_papers
        if limit <= 0:
            raise ValueError("max_papers must be greater than zero.")
        if len(self._records) <= limit:
            return 0

        # Keep APPROVED/high-confidence and most recently updated records first.
        ordered = sorted(
            self._records.items(),
            key=lambda item: self._priority_key(item[1]),
            reverse=True,
        )
        retained = dict(ordered[:limit])
        pruned_count = len(self._records) - len(retained)
        self._records = retained
        # Also remove validated hypothesis entries whose parent paper was pruned.
        self._validated_hypotheses = [
            item
            for item in self._validated_hypotheses
            if item.get("arxiv_id") in retained
        ][-limit:]
        return pruned_count

    def _enforce_rolling_limit(self) -> None:
        """Enforce the configured rolling paper limit before persisting state."""
        self.prune_history(self.max_papers)

    def _priority_key(self, record: MemoryPaperRecord) -> tuple[int, float, str]:
        """Rank records by critic approval status, confidence score, and recency."""
        verdict_boost = 2 if record.critic_verdict == "APPROVED" else 1
        if record.critic_verdict == "REJECTED":
            verdict_boost = 0
        return (verdict_boost, record.confidence, record.updated_at)

    # ------------------------------------------------------------------
    # Context-Window Summarization
    # ------------------------------------------------------------------
    @staticmethod
    def _format_record_block(record: MemoryPaperRecord) -> str:
        """Format a fixed-budget summary block per paper (bounding long prose fields)."""
        lines = [
            f"### [{record.arxiv_id}] {record.title}",
            f"- Confidence: {record.confidence:.2f} | Verdict: {record.critic_verdict or 'PENDING'} | Updated: {record.updated_at}",
            f"- Core Hypothesis: {record.core_hypothesis}",
            f"- Methodology: {record.methodology_summary[:350]}",
        ]
        if record.key_figure_findings:
            top_fig = record.key_figure_findings[0]
            lines.append(
                f"- Top Figure Finding ({top_fig.get('figure_file', 'unknown')}): "
                f"{top_fig.get('significance', top_fig.get('visual_observation', ''))[:240]}"
            )
        if record.research_gaps:
            lines.append(f"- Key Gap: {record.research_gaps[0][:220]}")
        if record.experiment_metrics:
            m = record.experiment_metrics
            lines.append(
                "- Experiment Metrics: "
                f"p={m.get('p_value')}, d={m.get('effect_size')}, "
                f"CI95={m.get('confidence_interval_95')}, n={m.get('sample_size')}"
            )
        if record.critic_summary:
            lines.append(f"- Critic Feedback: {record.critic_summary[:220]}")
        return "\n".join(lines)

    def get_compressed_context(
        self,
        max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        exclude_arxiv_id: str | None = None,
    ) -> str:
        """Return a token-budgeted summary prioritizing recent, high-confidence insights.

        Keeps prompt context within token limits via three layers:
        1. Priority sorting (``APPROVED`` verdict, confidence score, recency).
        2. Per-record field truncation in ``_format_record_block``.
        3. Greedy packing up to ``max_chars`` (~4 chars/token) with ellipsis
           truncation if even the header + top entry approaches the cap.
        """
        if max_chars <= 0:
            return ""

        candidates = [
            record
            for arxiv_id, record in self._records.items()
            if arxiv_id != exclude_arxiv_id
        ]
        if not candidates:
            return "No prior research memory recorded yet."

        prioritized = sorted(candidates, key=self._priority_key, reverse=True)

        # Anchor the compressed prompt with counts and the 3 most recent validated findings.
        header_lines = [
            f"Prior Research Memory ({len(prioritized)} paper(s), prioritized by confidence & recency):"
        ]
        if self._validated_hypotheses:
            recent_validated = self._validated_hypotheses[-3:]
            validated_str = "; ".join(
                f"{item['arxiv_id']} (p={item.get('p_value')})"
                for item in recent_validated
            )
            header_lines.append(f"Validated Hypotheses: {validated_str}")

        sections: list[str] = ["\n".join(header_lines)]
        used_chars = len(sections[0])

        # Greedily pack prioritized paper blocks until the character budget is reached.
        for record in prioritized:
            block = self._format_record_block(record)
            separator = "\n\n"
            projected = used_chars + len(separator) + len(block)
            if projected <= max_chars:
                sections.append(block)
                used_chars = projected
            elif len(sections) == 1:
                remaining = max_chars - used_chars - len(separator)
                if remaining > 40:
                    sections.append(block[: remaining - 3].rstrip() + "...")
                break
            else:
                break

        # Final hard-cap guard ensuring output never exceeds max_chars.
        result = "\n\n".join(sections)
        if len(result) > max_chars:
            return result[: max_chars - 3].rstrip() + "..."
        return result

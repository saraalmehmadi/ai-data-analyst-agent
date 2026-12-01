"""Lightweight, per-session conversation memory.

Stores a few recent question/answer pairs (text only) and the last successful
analysis (tool + arguments), so follow-up questions such as "now as a pie chart"
or "and for the South region?" can be understood. Numbers are never stored for
reuse: every answer is recalculated with the tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_TURNS = 6
MAX_ANSWER_CHARS = 1500


@dataclass
class ConversationMemory:
    dataset_id: str | None = None
    turns: list[tuple[str, str]] = field(default_factory=list)
    last_analysis: dict | None = None
    last_chart: dict | None = None

    def ensure_dataset(self, dataset_id: str) -> None:
        """Forget everything if the dataset changed."""
        if self.dataset_id != dataset_id:
            self.reset()
            self.dataset_id = dataset_id

    def reset(self) -> None:
        self.turns.clear()
        self.last_analysis = None
        self.last_chart = None

    def add_turn(self, question: str, answer: str) -> None:
        self.turns.append((question, answer[:MAX_ANSWER_CHARS]))
        del self.turns[:-MAX_TURNS]

    def record(self, contexts: list[dict]) -> None:
        """Update the analysis context from this turn's successful tool calls.

        A turn without any analysis (e.g. a clarifying question) keeps the old context.
        """
        if not contexts:
            return
        charts = [c for c in contexts if c["tool"] == "create_chart"]
        others = [c for c in contexts if c["tool"] != "create_chart"]
        self.last_analysis = (others or charts)[-1]
        self.last_chart = charts[-1] if charts else None

    def to_dict(self) -> dict:
        """JSON-safe snapshot for saving a conversation (no dataset content)."""
        return {"turns": [list(t) for t in self.turns],
                "last_analysis": self.last_analysis, "last_chart": self.last_chart}

    @classmethod
    def from_dict(cls, data: dict | None, dataset_id: str) -> "ConversationMemory":
        """Restore a saved snapshot. Only call this for the matching dataset."""
        data = data or {}
        memory = cls(dataset_id=dataset_id)
        memory.turns = [tuple(t) for t in data.get("turns", [])][-MAX_TURNS:]
        memory.last_analysis = data.get("last_analysis")
        memory.last_chart = data.get("last_chart")
        return memory

    def context_payload(self) -> dict:
        return {
            "last_analysis": self.last_analysis,
            "last_chart": self.last_chart,
        }

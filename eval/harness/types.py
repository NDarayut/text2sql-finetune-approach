"""Shared types for the eval harness, independent of any specific benchmark."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Question:
    qid: str
    db_id: str
    question: str
    gold_sql: str
    evidence: str | None = None       # BIRD-only; None for Spider 1.0 / Spider 2.0-Snow
    difficulty: str | None = None     # e.g. "simple"/"moderate"/"challenging" (BIRD), "easy"/.../"extra" (Spider)
    benchmark: str = ""               # "bird" | "spider1" | "spider2-snow"


@dataclass
class PredictionRecord:
    qid: str
    db_id: str
    question: str
    gold_sql: str
    predicted_sql: str
    ex_correct: bool
    execution_error: str | None
    latency_seconds: float
    num_llm_calls: int = 0
    num_exploration_rounds: int = 0
    stage_trace: list[str] | None = None  # which pipeline stages ran / what changed the answer

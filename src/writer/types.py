from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WriterResult:
    sql: str
    confirmed: bool  # True if the CONFIRM stage judged the result to answer the question
    num_llm_calls: int = 0
    num_exploration_rounds: int = 0  # number of EXPLORE/REFINE/SQL/CONFIRM rounds actually run
    stage_trace: list[str] = field(default_factory=list)

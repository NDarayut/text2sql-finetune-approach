from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WriterResult:
    sql: str
    confirmed: bool  # True if the CONFIRM stage judged the result to answer the question
    num_llm_calls: int = 0
    num_exploration_rounds: int = 0  # number of EXPLORE/REFINE/SQL/CONFIRM rounds actually run
    stage_trace: list[str] = field(default_factory=list)
    # every distinct SQL any round produced, in order. Scored individually by
    # the harness to get the loop's *oracle* accuracy -- how often the right
    # query was generated at all, versus how often it was the one returned.
    # The gap between the two is accuracy the framework is discarding through
    # its selection logic rather than failing to produce.
    candidate_sqls: list[str] = field(default_factory=list)
    # The query that led the vote *before* merge revision ran, when it ran at
    # all. Without this, "revision changed the answer on 496 questions" cannot
    # be split into fixes and regressions -- the final SQL alone says a change
    # happened, not whether it helped. That split is the whole point of
    # comparing a trained reviser against an untrained one.
    pre_revision_sql: str | None = None

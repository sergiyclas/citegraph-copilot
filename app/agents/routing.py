"""Conditional edges.

Pure functions of the state, so every branch is testable without a model, a
database or a running agent. Keeping them separate from the nodes is what makes
the control flow reviewable at a glance.
"""

from app.agents.state import ResearchState
from config import COVERAGE_THRESHOLD, MAX_INGEST_ROUNDS, MAX_REVISIONS


def route_after_coverage(state: ResearchState) -> str:
    """Answer now, or ask a human whether to widen the corpus first.

    The budget check comes before the coverage check on purpose: once the ingest
    rounds are spent, more retrieval will not help and the honest move is to
    answer with what we have and say so.
    """
    coverage = state.get("coverage", 0.0)

    if coverage >= COVERAGE_THRESHOLD:
        return "synthesize"
    if state.get("ingest_rounds", 0) >= MAX_INGEST_ROUNDS:
        return "synthesize"
    return "propose_expansion"


def route_after_review(state: ResearchState) -> str:
    """Ingest what the human approved, or answer with the corpus as it stands."""
    approved = state.get("approved_ids")
    if approved:
        return "ingest"
    return "synthesize"


def route_after_verify(state: ResearchState) -> str:
    """Rewrite once when the critic found unsupported claims, then stop.

    One revision, not a loop: a second pass on the same evidence tends to reword
    the claim rather than drop it, and an endless critic-author exchange is worse
    than an answer that carries a visible warning.
    """
    critique = state.get("critique") or {}
    unsupported = critique.get("unsupported_count", 0)

    if unsupported and state.get("revisions", 0) < MAX_REVISIONS:
        return "synthesize"
    return "__end__"

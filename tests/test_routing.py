"""Conditional edges, exercised as the pure functions they are.

Every branch of the control flow is decided here, so these tests are the cheapest
place to pin the behaviour that costs money: whether to ask a human, and whether
to pay for a rewrite.
"""

import pytest

from app.agents.routing import (
    route_after_coverage,
    route_after_review,
    route_after_verify,
)
from config import COVERAGE_THRESHOLD, MAX_INGEST_ROUNDS


def state(**overrides):
    base = {"coverage": 0.0, "ingest_rounds": 0, "revisions": 0, "critique": {}, "approved_ids": None}
    return {**base, **overrides}


@pytest.mark.parametrize("coverage", [COVERAGE_THRESHOLD, COVERAGE_THRESHOLD + 0.2, 1.0])
def test_sufficient_coverage_answers_immediately(coverage):
    assert route_after_coverage(state(coverage=coverage)) == "synthesize"


@pytest.mark.parametrize("coverage", [0.0, 0.3, COVERAGE_THRESHOLD - 0.01])
def test_thin_coverage_asks_the_scout(coverage):
    assert route_after_coverage(state(coverage=coverage)) == "propose_expansion"


def test_exhausted_ingest_budget_answers_rather_than_looping():
    """Once the rounds are spent, more retrieval will not help."""
    assert route_after_coverage(state(coverage=0.1, ingest_rounds=MAX_INGEST_ROUNDS)) == "synthesize"


def test_budget_check_beats_coverage_check():
    thin_and_spent = state(coverage=0.0, ingest_rounds=MAX_INGEST_ROUNDS + 5)
    assert route_after_coverage(thin_and_spent) == "synthesize"


def test_approval_leads_to_ingest():
    assert route_after_review(state(approved_ids=["2205.14135"])) == "ingest"


@pytest.mark.parametrize("approved", [None, []])
def test_rejection_skips_ingest_entirely(approved):
    """A rejected proposal must never reach the only skill that writes."""
    assert route_after_review(state(approved_ids=approved)) == "synthesize"


def test_unsupported_claims_trigger_one_rewrite():
    result = route_after_verify(state(critique={"unsupported_count": 2}, revisions=0))
    assert result == "synthesize"


def test_rewrite_happens_at_most_once():
    """A second pass rewords rather than removes, so the loop stops after one."""
    result = route_after_verify(state(critique={"unsupported_count": 2}, revisions=1))
    assert result == "__end__"


def test_clean_critique_ends_the_run():
    assert route_after_verify(state(critique={"unsupported_count": 0})) == "__end__"


def test_missing_critique_ends_the_run():
    """A critic that was unavailable must not hold the answer hostage."""
    assert route_after_verify(state(critique={})) == "__end__"

"""State reducers.

The subgraph reducer earns its place because retrieval runs twice: once before
ingest and once after. Without deduplication the canvas draws the same paper
twice, stacked, which looks like a rendering bug rather than a state bug.
"""

import operator

from app.agents.state import (
    ResearchState,
    merge_evidence,
    merge_subgraph,
    new_state,
    trace_event,
)


def node(arxiv_id, **extra):
    return {"arxiv_id": arxiv_id, **extra}


def edge(source, target):
    return {"source": source, "target": target}


def test_nodes_are_deduplicated_by_id():
    merged = merge_subgraph(
        {"nodes": [node("a"), node("b")], "edges": []},
        {"nodes": [node("b"), node("c")], "edges": []},
    )
    assert [n["arxiv_id"] for n in merged["nodes"]] == ["a", "b", "c"]


def test_later_fields_upgrade_an_earlier_node():
    """A paper re-fetched with more detail should keep the detail."""
    merged = merge_subgraph(
        {"nodes": [node("a")], "edges": []},
        {"nodes": [node("a", title="FlashAttention", year=2022)], "edges": []},
    )
    assert merged["nodes"][0]["title"] == "FlashAttention"


def test_edges_are_deduplicated_by_endpoints():
    merged = merge_subgraph(
        {"nodes": [], "edges": [edge("a", "b")]},
        {"nodes": [], "edges": [edge("a", "b"), edge("b", "c")]},
    )
    assert len(merged["edges"]) == 2


def test_direction_matters_for_edges():
    """a cites b is not b cites a; collapsing them would corrupt the lineage."""
    merged = merge_subgraph(
        {"nodes": [], "edges": [edge("a", "b")]},
        {"nodes": [], "edges": [edge("b", "a")]},
    )
    assert len(merged["edges"]) == 2


def test_merge_is_stable_in_order():
    once = merge_subgraph({"nodes": [node("c"), node("a")], "edges": []}, {"nodes": [node("b")], "edges": []})
    twice = merge_subgraph({"nodes": [node("b")], "edges": []}, {"nodes": [node("a"), node("c")], "edges": []})
    assert [n["arxiv_id"] for n in once["nodes"]] == [n["arxiv_id"] for n in twice["nodes"]]


def test_nodes_without_an_id_are_dropped():
    merged = merge_subgraph({"nodes": [{"title": "orphan"}], "edges": []}, None)
    assert merged["nodes"] == []


def test_empty_sides_are_handled():
    assert merge_subgraph(None, None) == {"nodes": [], "edges": []}


def test_evidence_keeps_the_first_mention():
    merged = merge_evidence(
        [{"arxiv_id": "a", "hops_from_seed": 0}],
        [{"arxiv_id": "a", "hops_from_seed": 2}, {"arxiv_id": "b"}],
    )
    assert len(merged) == 2
    assert merged[0]["hops_from_seed"] == 0


def test_trace_accumulates_rather_than_replacing():
    """The timeline is the record of what happened; a replace would erase it."""
    reducer = ResearchState.__annotations__["trace"].__metadata__[0]
    assert reducer is operator.add

    combined = reducer([trace_event("plan", "a")], [trace_event("retrieve", "b")])
    assert [e["step"] for e in combined] == ["plan", "retrieve"]


def test_new_state_has_every_field_the_nodes_read():
    state = new_state("why?")
    for field in ("question", "plan", "seeds", "subgraph", "evidence", "coverage",
                  "ingest_rounds", "draft", "revisions", "trace"):
        assert field in state
    assert state["question"] == "why?"

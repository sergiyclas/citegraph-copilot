"""The human-in-the-loop gate.

Driven with stub nodes so no model, database or agent is involved: what is under
test is that the graph really suspends and really resumes, not that retrieval
works.

This is the difference between a pause and a spinner. A rejected proposal must
also never reach ingest, since that is the only path that writes to a graph every
later question will read.
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agents.routing import route_after_review
from app.agents.state import ResearchState

PROPOSAL = [
    {"arxiv_id": "2307.08691", "title": "FlashAttention-2", "year": 2023, "relevance": 0.9},
    {"arxiv_id": "2310.01889", "title": "Ring Attention", "year": 2023, "relevance": 0.7},
]


def build_stub_graph(recorder: list):
    """The real review and routing nodes, with everything else stubbed out."""
    from app.agents.nodes import human_review

    def propose(state: ResearchState) -> dict:
        return {"expansion_proposal": PROPOSAL}

    def ingest(state: ResearchState) -> dict:
        recorder.append(("ingest", tuple(state.get("approved_ids") or [])))
        return {"ingest_rounds": state.get("ingest_rounds", 0) + 1}

    def synthesize(state: ResearchState) -> dict:
        recorder.append(("synthesize", None))
        return {"answer": "done"}

    builder = StateGraph(ResearchState)
    builder.add_node("propose_expansion", propose)
    builder.add_node("human_review", human_review)
    builder.add_node("ingest", ingest)
    builder.add_node("synthesize", synthesize)

    builder.add_edge(START, "propose_expansion")
    builder.add_edge("propose_expansion", "human_review")
    builder.add_conditional_edges(
        "human_review", route_after_review, {"ingest": "ingest", "synthesize": "synthesize"}
    )
    builder.add_edge("ingest", END)
    builder.add_edge("synthesize", END)

    return builder.compile(checkpointer=InMemorySaver())


@pytest.fixture
def run():
    recorder: list = []
    graph = build_stub_graph(recorder)
    config = {"configurable": {"thread_id": "t-1"}}
    return graph, config, recorder


def test_graph_suspends_before_touching_the_graph(run):
    graph, config, recorder = run

    result = graph.invoke({"question": "why?"}, config)

    assert "__interrupt__" in result
    assert recorder == [], "nothing should run before the human answers"


def test_interrupt_payload_carries_what_a_person_needs_to_decide(run):
    graph, config, _ = run

    result = graph.invoke({"question": "why?"}, config)
    payload = result["__interrupt__"][0].value

    assert payload["kind"] == "approve_ingest"
    assert len(payload["papers"]) == len(PROPOSAL)
    assert payload["estimated_tokens"] > 0
    for paper in payload["papers"]:
        assert paper["title"] and paper["arxiv_id"]


def test_approval_resumes_the_thread_and_ingests(run):
    graph, config, recorder = run
    graph.invoke({"question": "why?"}, config)

    result = graph.invoke(Command(resume={"decision": "approve"}), config)

    assert ("ingest", ("2307.08691", "2310.01889")) in recorder
    assert result["ingest_rounds"] == 1


def test_a_person_can_approve_a_subset(run):
    """Unchecking an irrelevant paper is the point of showing the list."""
    graph, config, recorder = run
    graph.invoke({"question": "why?"}, config)

    graph.invoke(Command(resume={"decision": "approve", "approved_ids": ["2307.08691"]}), config)

    assert ("ingest", ("2307.08691",)) in recorder


def test_rejection_never_reaches_ingest(run):
    graph, config, recorder = run
    graph.invoke({"question": "why?"}, config)

    result = graph.invoke(Command(resume={"decision": "reject"}), config)

    assert not any(step == "ingest" for step, _ in recorder)
    assert result["answer"] == "done"


def test_resume_is_scoped_to_its_thread(run):
    """Two people reviewing at once must not resume each other's proposal."""
    graph, config, recorder = run
    other = {"configurable": {"thread_id": "t-2"}}

    graph.invoke({"question": "first"}, config)
    graph.invoke({"question": "second"}, other)

    graph.invoke(Command(resume={"decision": "approve", "approved_ids": ["2307.08691"]}), config)

    assert recorder == [("ingest", ("2307.08691",))]

    graph.invoke(Command(resume={"decision": "reject"}), other)
    assert [step for step, _ in recorder] == ["ingest", "synthesize"]


def test_an_empty_proposal_does_not_stop_to_ask(run):
    """Interrupting with nothing to show would just be an annoying dialog."""
    from app.agents.nodes import human_review

    result = human_review({"question": "why?", "expansion_proposal": []})

    assert result["approved_ids"] == []


def test_thread_state_survives_a_new_graph_instance():
    """A restart mid-interrupt has to find the paused thread again.

    Uses one saver across two compiled graphs, which is what a container restart
    looks like when the checkpointer is backed by SQLite.
    """
    from app.agents.nodes import human_review

    saver = InMemorySaver()
    recorder: list = []

    def make():
        builder = StateGraph(ResearchState)
        builder.add_node("propose_expansion", lambda s: {"expansion_proposal": PROPOSAL})
        builder.add_node("human_review", human_review)
        builder.add_node("ingest", lambda s: recorder.append(("ingest", None)) or {"ingest_rounds": 1})
        builder.add_node("synthesize", lambda s: {"answer": "done"})
        builder.add_edge(START, "propose_expansion")
        builder.add_edge("propose_expansion", "human_review")
        builder.add_conditional_edges(
            "human_review", route_after_review, {"ingest": "ingest", "synthesize": "synthesize"}
        )
        builder.add_edge("ingest", END)
        builder.add_edge("synthesize", END)
        return builder.compile(checkpointer=saver)

    config = {"configurable": {"thread_id": "restart"}}

    first = make()
    assert "__interrupt__" in first.invoke({"question": "why?"}, config)

    # The process "restarts": a brand new graph object, same checkpointer.
    second = make()
    pending = second.get_state(config)
    assert pending.next, "the thread should still be waiting at the interrupt"

    second.invoke(Command(resume={"decision": "approve"}), config)
    assert ("ingest", None) in recorder

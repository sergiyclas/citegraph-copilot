"""Wiring of the research graph.

Built by hand as a StateGraph rather than with a supervisor helper. The topology
is not a supervisor loop: there is a sufficiency gate, an interrupt that waits on
a person, and a cycle back into retrieval after ingest. Writing it out keeps the
control flow visible, and avoids depending on a 0.0.x helper package for the
centrepiece of the project.
"""

import logging

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents import nodes
from app.agents.routing import (
    route_after_coverage,
    route_after_review,
    route_after_verify,
)
from app.agents.state import ResearchState
from config import CHECKPOINT_BACKEND, CHECKPOINT_PATH

logger = logging.getLogger(__name__)


def build_graph(checkpointer=None):
    """Assemble the graph. Pass a checkpointer to override the configured one."""
    builder = StateGraph(ResearchState)

    builder.add_node("plan", nodes.plan)
    builder.add_node("retrieve_graph", nodes.retrieve_graph)
    builder.add_node("assess_coverage", nodes.assess_coverage)
    builder.add_node("propose_expansion", nodes.propose_expansion)
    builder.add_node("human_review", nodes.human_review)
    builder.add_node("ingest", nodes.ingest)
    builder.add_node("synthesize", nodes.synthesize)
    builder.add_node("verify", nodes.verify)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "retrieve_graph")
    builder.add_edge("retrieve_graph", "assess_coverage")

    builder.add_conditional_edges(
        "assess_coverage",
        route_after_coverage,
        {"synthesize": "synthesize", "propose_expansion": "propose_expansion"},
    )
    builder.add_edge("propose_expansion", "human_review")
    builder.add_conditional_edges(
        "human_review",
        route_after_review,
        {"ingest": "ingest", "synthesize": "synthesize"},
    )
    # Back into retrieval: the newly ingested papers should take part in the
    # answer, which is the whole point of approving them.
    builder.add_edge("ingest", "retrieve_graph")

    builder.add_edge("synthesize", "verify")
    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {"synthesize": "synthesize", "__end__": END},
    )

    return builder.compile(checkpointer=checkpointer or default_checkpointer())


def default_checkpointer():
    """In-memory by default; SQLite when a thread has to survive a restart.

    The interrupt is what makes this matter. With SQLite the container can be
    restarted while a proposal is awaiting approval and the thread resumes,
    which is the difference between a real pause and a spinner in the browser.

    The async saver, not the synchronous one: the API drives the graph through
    ainvoke, and SqliteSaver raises on every async call.
    """
    if CHECKPOINT_BACKEND == "sqlite":
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = aiosqlite.connect(CHECKPOINT_PATH)
        logger.info("Checkpointing to %s", CHECKPOINT_PATH)
        return AsyncSqliteSaver(connection)

    logger.info("Checkpointing in memory; a restart loses paused threads")
    return InMemorySaver()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph

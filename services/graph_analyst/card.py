"""Agent Card for the graph analyst.

Owns the Neo4j credentials and is the only agent allowed to write to the graph.
Qualifies as its own service because it holds a credential no one else has, could
plausibly be replaced by someone else's graph agent, and carries a tool set and
system prompt that would otherwise pollute a single shared context.
"""

from a2a.types import AgentCard

from config import GRAPH_ANALYST_URL
from services.common.card import build_card, skill

NAME = "graph-analyst"
DESCRIPTION = (
    "Answers structural questions about a citation graph of arXiv papers: how an "
    "idea descends from earlier work, how two papers connect, and which papers use "
    "one method but not another."
)


def card() -> AgentCard:
    return build_card(
        name=NAME,
        description=DESCRIPTION,
        url=GRAPH_ANALYST_URL,
        skills=[
            skill(
                "evidence_subgraph",
                "Evidence subgraph",
                "Given a question, find the papers that answer it together with the "
                "citation edges connecting them.",
                tags=["graph", "retrieval", "rag"],
                examples=[
                    (
                        "What are the main follow-ups to FlashAttention that target "
                        "long-context inference?"
                    )
                ],
            ),
            skill(
                "citation_lineage",
                "Citation lineage",
                "Trace an idea backwards to its origin or forwards to the work that "
                "developed it, ordered by publication date.",
                tags=["graph", "lineage"],
                examples=["Where did rotary position embeddings come from?"],
            ),
            skill(
                "compare_methods",
                "Compare methods",
                "Papers that use both of two methods, and papers that use only one. "
                "The second half is a set difference, which similarity search cannot express.",
                tags=["graph", "comparison"],
                examples=["Which papers use LoRA but not quantisation?"],
            ),
            skill(
                "ask_graph",
                "Ask the graph",
                "Answer a free-form question by querying the graph directly. Read-only.",
                tags=["graph", "cypher"],
            ),
            skill(
                "ingest_papers",
                "Ingest papers",
                "Add approved papers to the shared graph. The only skill that writes, "
                "and it runs only after a human approves the proposal.",
                tags=["graph", "write", "human-in-the-loop"],
            ),
        ],
    )

"""Agent Card for the literature scout.

Reaches out to arXiv and Semantic Scholar, so it owns credentials and rate limits
nobody else has and fails in its own way: slow third-party HTTP, retries and
timeouts that should not take the orchestrator down with them.

expand_coverage is a genuine multi-step task rather than a single call - search,
filter by relevance, pull references, deduplicate against the existing graph,
then wait for a human. That lifecycle, including input-required, is exactly what
A2A models and what MCP deliberately does not.
"""

from a2a.types import AgentCard

from config import LITERATURE_SCOUT_URL
from services.common.card import build_card, skill

NAME = "literature-scout"
DESCRIPTION = (
    "Finds papers outside the current graph. Searches arXiv and Semantic Scholar, "
    "filters candidates for relevance, and proposes a batch for a human to approve "
    "before anything is added."
)


def card() -> AgentCard:
    return build_card(
        name=NAME,
        description=DESCRIPTION,
        url=LITERATURE_SCOUT_URL,
        skills=[
            skill(
                "expand_coverage",
                "Expand coverage",
                "Look for papers that would fill a gap in the graph and return them as "
                "a proposal, with a relevance score and a token estimate. Long-running: "
                "the task pauses in input-required until a human approves.",
                tags=["search", "arxiv", "long-running", "human-in-the-loop"],
                examples=["Find recent work on long-context inference we are missing."],
            ),
            skill(
                "fetch_paper",
                "Fetch paper",
                "Retrieve the metadata and abstract of a single arXiv paper.",
                tags=["arxiv", "metadata"],
                examples=["Fetch 2205.14135"],
            ),
        ],
    )

"""MCP server exposing the citation graph as tools.

Why a protocol rather than plain functions: these tools have three independent
consumers. The graph-analyst agent reaches them over the network, the API uses
them to draw the subgraph, and an external client such as Claude Code can attach
to the same endpoint and query the graph with no extra code on our side. Writing
a bespoke HTTP tool API with hand-rolled JSON schemas and discovery would be
reinventing MCP, worse.

The boundary with A2A is deliberate:
  MCP  = agent-to-tool.  One call, stateless, synchronous, schema-described.
  A2A  = agent-to-agent. A task with a lifecycle, state, and input-required.

That is why ingest_papers is not here. Mutating the shared graph is a task with a
lifecycle and a human approval step, so it belongs to an A2A skill.
"""

import logging

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.mcp.guards import CypherNotAllowed
from app.mcp.repository import Neo4jRepository, Repository
from config import MCP_PORT

logger = logging.getLogger(__name__)

mcp = FastMCP("citegraph")


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    """Liveness for compose.

    Reports unhealthy when the graph is unreachable rather than only when the
    process is dead: a tool server that cannot read the graph answers every call
    with an error, which is not a healthy state to hand downstream agents.
    """
    try:
        counts = _repository.stats()
    except Exception as exc:  # noqa: BLE001 - any driver failure means not ready
        logger.warning("Health check failed: %s", exc)
        return JSONResponse({"status": "unhealthy", "error": str(exc)}, status_code=503)

    return JSONResponse({"status": "ok", "papers": counts.get("papers", 0)})

_repository: Repository = Neo4jRepository()


def set_repository(repository: Repository) -> None:
    """Swap the backing store. Used by tests to run tools without a database."""
    global _repository
    _repository = repository


@mcp.tool
def search_papers(
    query: str,
    top_k: int = 5,
    year_from: int | None = None,
    category: str | None = None,
) -> list[dict]:
    """Find papers by keyword.

    Args:
        query: words to look for in titles and abstracts.
        top_k: how many papers to return.
        year_from: only papers published in this year or later.
        category: arXiv primary category, for example "cs.CL".
    """
    return _repository.search(query, min(top_k, 25), year_from, category)


@mcp.tool
def get_paper(arxiv_id: str) -> dict:
    """Full record for one paper: abstract, authors, methods and citation count.

    Args:
        arxiv_id: arXiv identifier, for example "2205.14135".
    """
    paper = _repository.paper(arxiv_id)
    if paper is None:
        return {"error": f"No paper {arxiv_id} in this graph."}
    return paper


@mcp.tool
def citation_neighborhood(
    arxiv_id: str,
    hops: int = 1,
    direction: str = "both",
    limit: int = 25,
) -> dict:
    """Papers citing or cited by a paper, as a subgraph of nodes and edges.

    Args:
        arxiv_id: the paper at the centre.
        hops: how many citation steps to follow, 1 to 3.
        direction: "cites", "cited_by" or "both".
        limit: maximum number of surrounding papers.
    """
    try:
        return _repository.neighborhood(arxiv_id, hops, direction, min(limit, 60))
    except ValueError as exc:
        return {"error": str(exc)}


@mcp.tool
def shortest_citation_path(from_id: str, to_id: str, max_hops: int = 4) -> dict:
    """How two papers are connected through citations.

    Args:
        from_id: arXiv id to start from.
        to_id: arXiv id to reach.
        max_hops: longest chain to consider, 1 to 6.
    """
    try:
        path = _repository.shortest_path(from_id, to_id, max_hops)
    except ValueError as exc:
        return {"error": str(exc)}
    if path is None:
        return {"chain": [], "hops": None,
                "error": f"No citation path between {from_id} and {to_id} within {max_hops} hops."}
    return path


@mcp.tool
def compare_methods(method_a: str, method_b: str) -> dict:
    """Papers using both methods, and papers using only one.

    The "only one" half is a set difference, which similarity search cannot
    express: there is no negation in embedding space.

    Args:
        method_a: method name, for example "LoRA".
        method_b: method name to compare against.
    """
    result = _repository.methods(method_a, method_b)
    if result is None:
        return {"error": f"One of {method_a!r} or {method_b!r} is not in the graph."}
    return result


@mcp.tool
def run_cypher(query: str, params: dict | None = None) -> list[dict]:
    """Run a read-only Cypher query against the citation graph.

    Writes are rejected and results are capped. Use this for questions the other
    tools do not cover.

    Args:
        query: a read-only Cypher query. MATCH, WHERE, RETURN, ORDER BY, LIMIT.
        params: query parameters, referenced as $name in the query.
    """
    try:
        return _repository.raw_cypher(query, params)
    except CypherNotAllowed as exc:
        return [{"error": str(exc)}]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("MCP server on :%d (streamable HTTP)", MCP_PORT)
    # Streamable HTTP rather than SSE, which is deprecated.
    mcp.run(transport="http", host="0.0.0.0", port=MCP_PORT)


if __name__ == "__main__":
    main()

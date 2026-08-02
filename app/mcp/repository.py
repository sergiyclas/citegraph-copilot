"""Graph access for the MCP tools.

A thin seam over Cypher so the tools can be tested against an in-memory fake
without a database. The tools hold a Repository; the server wires in the Neo4j
one, the tests wire in a fake.
"""

from typing import Protocol

from app.graph import queries
from app.graph.driver import run_read
from app.mcp.guards import assert_read_only, enforce_limit

MAX_ROWS = 100


class Repository(Protocol):
    def paper(self, arxiv_id: str) -> dict | None: ...
    def search(self, query: str, top_k: int, year_from: int | None, category: str | None) -> list[dict]: ...
    def neighborhood(self, arxiv_id: str, hops: int, direction: str, limit: int) -> dict: ...
    def shortest_path(self, from_id: str, to_id: str, max_hops: int) -> dict | None: ...
    def methods(self, method_a: str, method_b: str) -> dict | None: ...
    def raw_cypher(self, query: str, params: dict | None) -> list[dict]: ...
    def stats(self) -> dict: ...


class Neo4jRepository:
    """Reads through the read-only Neo4j account."""

    def paper(self, arxiv_id: str) -> dict | None:
        query, params = queries.paper_by_id(arxiv_id)
        rows = run_read(query, params, read_only=True)
        return rows[0] if rows else None

    def search(self, query: str, top_k: int, year_from: int | None, category: str | None) -> list[dict]:
        """Keyword search.

        Semantic search lives in the graph-analyst agent, which has an embedding
        model; the MCP tools stay usable with no API key at all.
        """
        cypher, params = queries.search_papers_fulltext(query, top_k, year_from, category)
        return run_read(cypher, params, read_only=True)

    def neighborhood(self, arxiv_id: str, hops: int, direction: str, limit: int) -> dict:
        cypher, params = queries.citation_neighborhood(arxiv_id, hops, direction, limit)
        rows = run_read(cypher, params, read_only=True)
        if not rows or not rows[0].get("seed"):
            return {"seed": None, "nodes": [], "edges": []}
        return rows[0]

    def shortest_path(self, from_id: str, to_id: str, max_hops: int) -> dict | None:
        cypher, params = queries.shortest_citation_path(from_id, to_id, max_hops)
        rows = run_read(cypher, params, read_only=True)
        return rows[0] if rows else None

    def methods(self, method_a: str, method_b: str) -> dict | None:
        cypher, params = queries.compare_methods(method_a, method_b)
        rows = run_read(cypher, params, read_only=True)
        return rows[0] if rows else None

    def raw_cypher(self, query: str, params: dict | None) -> list[dict]:
        assert_read_only(query)
        return run_read(enforce_limit(query, MAX_ROWS), params or {}, read_only=True)

    def stats(self) -> dict:
        cypher, params = queries.graph_stats()
        rows = run_read(cypher, params, read_only=True)
        return rows[0] if rows else {}

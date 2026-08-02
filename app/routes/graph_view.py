"""Graph endpoints for the canvas.

These work with no API key at all, which is what Graph-only mode means in
practice: the reviewer sees a populated, explorable graph instead of an empty
page telling them to add a key.
"""

import logging

from fastapi import APIRouter, HTTPException, Query

from app.graph import queries
from app.graph.driver import run_read

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/graph", tags=["graph"])


@router.get("/stats")
async def stats() -> dict:
    query, params = queries.graph_stats()
    rows = run_read(query, params)
    return rows[0] if rows else {"papers": 0, "citations": 0, "methods": 0, "authors": 0}


@router.get("/neighborhood/{arxiv_id}")
async def neighborhood(
    arxiv_id: str,
    hops: int = Query(1, ge=1, le=3),
    direction: str = Query("both", pattern="^(cites|cited_by|both)$"),
    limit: int = Query(25, ge=1, le=60),
) -> dict:
    query, params = queries.citation_neighborhood(arxiv_id, hops, direction, limit)
    rows = run_read(query, params)
    if not rows or not rows[0].get("seed"):
        raise HTTPException(status_code=404, detail=f"No paper {arxiv_id} in this graph.")
    return rows[0]


@router.get("/path")
async def shortest_path(
    from_id: str,
    to_id: str,
    max_hops: int = Query(4, ge=1, le=6),
) -> dict:
    query, params = queries.shortest_citation_path(from_id, to_id, max_hops)
    rows = run_read(query, params)
    if not rows:
        return {"chain": [], "hops": None,
                "detail": f"No citation path between {from_id} and {to_id} within {max_hops} hops."}
    return rows[0]


@router.get("/paper/{arxiv_id}")
async def paper(arxiv_id: str) -> dict:
    query, params = queries.paper_by_id(arxiv_id)
    rows = run_read(query, params)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No paper {arxiv_id} in this graph.")
    return rows[0]


@router.get("/methods")
async def methods(limit: int = Query(40, ge=1, le=200)) -> list[dict]:
    return run_read(
        """
        MATCH (m:Method)
        RETURN m.name AS name, m.paper_count AS paper_count, m.aliases AS aliases
        ORDER BY m.paper_count DESC
        LIMIT $limit
        """,
        {"limit": limit},
    )


@router.get("/compare")
async def compare(method_a: str, method_b: str) -> dict:
    query, params = queries.compare_methods(method_a, method_b)
    rows = run_read(query, params)
    if not rows:
        raise HTTPException(
            status_code=404, detail=f"{method_a!r} or {method_b!r} is not in the graph."
        )
    return rows[0]

"""Skills for the graph analyst.

The only agent holding Neo4j credentials, and the only one that writes. Its graph
primitives come from the MCP server rather than from direct imports: the same
tools an external client sees are the ones this agent uses, so a tool that works
here works there.

Semantic search lives here rather than in MCP because it needs an embedding
model. Keeping it out of the tool set is what lets the MCP server stay usable
with no API key at all.
"""

import logging
from typing import Any

from app.graph import queries
from app.graph.driver import run_read, session
from config import has_llm_key

logger = logging.getLogger(__name__)

MAX_SEEDS = 6


async def _embed(text: str) -> list[float] | None:
    """Embed a query, or None when running without a key (Graph-only mode)."""
    if not has_llm_key():
        return None
    from app.llm.providers import get_embeddings

    return get_embeddings().embed_query(text)


async def _seed_papers(question: str, k: int, year_from: int | None) -> list[dict]:
    """Find papers to start the traversal from.

    Falls back to full-text search without a key, which is why Graph-only mode
    still answers structural questions instead of returning nothing.
    """
    vector = await _embed(question)
    if vector is not None:
        query, params = queries.search_papers_vector(top_k=k, year_from=year_from)
        rows = run_read(query, {**params, "qvec": vector})
        if rows:
            return rows

    query, params = queries.search_papers_fulltext(question, top_k=k, year_from=year_from)
    return run_read(query, params)


async def evidence_subgraph(arguments: dict[str, Any]) -> dict:
    """Papers that answer a question, plus the citation edges joining them."""
    question = arguments.get("question") or arguments.get("query") or ""
    if not question:
        return {"error": "evidence_subgraph needs a 'question'."}

    k = int(arguments.get("k", 5))
    hops = int(arguments.get("hops", 2))
    year_from = arguments.get("since") or arguments.get("year_from")

    seeds = await _seed_papers(question, min(k, MAX_SEEDS), int(year_from) if year_from else None)
    if not seeds:
        return {"seeds": [], "evidence": [], "edges": [], "seed_scores": [],
                "note": "Nothing in the graph matched this question."}

    seed_ids = [s["arxiv_id"] for s in seeds]
    # Similarity of the best matches, so the caller can tell "the graph is about
    # this" from "these are merely the nearest of whatever is in here". A vector
    # search always returns k rows, including for a question the corpus has
    # nothing to say about.
    seed_scores = [round(float(s["score"]), 4) for s in seeds if s.get("score") is not None]
    query, params = queries.evidence_subgraph(seed_ids, hops=hops, limit=int(arguments.get("limit", 30)))
    evidence = run_read(query, params)

    edge_query, edge_params = queries.subgraph_edges([e["arxiv_id"] for e in evidence])
    edges = run_read(edge_query, edge_params)

    return {
        "seeds": seed_ids,
        "seed_scores": seed_scores,
        "evidence": evidence,
        "edges": edges,
        "retrieval": "vector" if has_llm_key() else "fulltext",
    }


async def citation_lineage(arguments: dict[str, Any]) -> dict:
    """Where an idea came from, or what grew out of it."""
    seed_ids = arguments.get("seed_ids") or []
    if isinstance(seed_ids, str):
        seed_ids = [seed_ids]

    if not seed_ids:
        question = arguments.get("question", "")
        if not question:
            return {"error": "citation_lineage needs 'seed_ids' or a 'question'."}
        seed_ids = [p["arxiv_id"] for p in await _seed_papers(question, 2, None)]
        if not seed_ids:
            return {"error": "Could not find a paper matching that question."}

    direction = arguments.get("direction", "cites")
    max_hops = int(arguments.get("max_hops", 3))
    try:
        query, params = queries.citation_lineage(seed_ids, direction, max_hops)
    except ValueError as exc:
        return {"error": str(exc)}

    return {"seed_ids": seed_ids, "direction": direction, "chain": run_read(query, params)}


async def compare_methods(arguments: dict[str, Any]) -> dict:
    """Set intersection and difference over two methods."""
    method_a, method_b = arguments.get("method_a"), arguments.get("method_b")
    if not method_a or not method_b:
        return {"error": "compare_methods needs 'method_a' and 'method_b'."}

    query, params = queries.compare_methods(method_a, method_b)
    rows = run_read(query, params)
    if not rows:
        known = run_read(
            "MATCH (m:Method) RETURN m.name AS name ORDER BY m.paper_count DESC LIMIT 15", {}
        )
        return {
            "error": f"{method_a!r} or {method_b!r} is not in the graph.",
            "known_methods": [r["name"] for r in known],
        }
    return rows[0]


async def ask_graph(arguments: dict[str, Any]) -> dict:
    """Answer a free-form question with a read-only Cypher query.

    Guarded by the same parser the MCP tool uses, plus a read-only account.
    """
    from app.mcp.guards import CypherNotAllowed, assert_read_only, enforce_limit

    cypher = arguments.get("cypher") or arguments.get("query")
    if not cypher:
        return {"error": "ask_graph needs a 'cypher' query."}

    try:
        assert_read_only(cypher)
    except CypherNotAllowed as exc:
        return {"error": str(exc)}

    return {"rows": run_read(enforce_limit(cypher, 50), arguments.get("params") or {}, read_only=True)}


async def ingest_papers(arguments: dict[str, Any]) -> dict:
    """Add approved papers to the shared graph.

    The only skill that writes, and it runs only after a human approved the
    proposal. Papers arrive fully formed from the scout; this skill does not
    decide what is worth adding.
    """
    papers = arguments.get("papers") or []
    if not papers:
        return {"added": 0, "note": "Nothing to ingest."}

    approved = arguments.get("approved_ids")
    if approved is not None:
        allowed = set(approved)
        papers = [p for p in papers if p.get("arxiv_id") in allowed]

    rows = []
    for paper in papers:
        if not paper.get("arxiv_id") or not paper.get("title"):
            continue
        rows.append({
            "arxiv_id": paper["arxiv_id"],
            "title": paper["title"],
            "abstract": paper.get("abstract", ""),
            "published": paper.get("published") or "2000-01-01",
            "primary_category": paper.get("primary_category"),
            "categories": paper.get("categories") or [],
            "pdf_url": paper.get("pdf_url"),
        })

    if not rows:
        return {"added": 0, "note": "No approved paper had the fields needed to store it."}

    with session() as s:
        s.run(
            """
            UNWIND $rows AS row
            MERGE (p:Paper {arxiv_id: row.arxiv_id})
              ON CREATE SET p.citation_count = 0, p.is_seed = false, p.ingested = true
            SET p.title = row.title,
                p.abstract = row.abstract,
                p.published = date(row.published),
                p.primary_category = row.primary_category,
                p.categories = row.categories,
                p.pdf_url = row.pdf_url
            """,
            {"rows": rows},
        ).consume()

        edges = [
            {"source": p["arxiv_id"], "target": ref}
            for p in papers
            for ref in (p.get("references") or [])
        ]
        if edges:
            s.run(
                """
                UNWIND $rows AS row
                MATCH (a:Paper {arxiv_id: row.source})
                MATCH (b:Paper {arxiv_id: row.target})
                MERGE (a)-[:CITES]->(b)
                """,
                {"rows": edges},
            ).consume()

    logger.info("Ingested %d papers", len(rows))
    return {"added": len(rows), "arxiv_ids": [r["arxiv_id"] for r in rows]}


SKILLS = {
    "evidence_subgraph": evidence_subgraph,
    "citation_lineage": citation_lineage,
    "compare_methods": compare_methods,
    "ask_graph": ask_graph,
    "ingest_papers": ingest_papers,
}

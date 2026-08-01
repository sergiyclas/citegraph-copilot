"""Cypher primitives.

One function per graph question. Every function returns ``(query, params)`` and
never interpolates a user value into the query text, so the pair can be asserted
in tests without a database.

These are the operations that make the graph worth having: an ordered citation
chain, a shortest path between two ideas, set difference over methods. None of
them can be expressed as a top-k similarity search.
"""

from typing import Any

Query = tuple[str, dict[str, Any]]

# Fields returned for a node that the UI will draw. Kept in one place so the
# canvas renderer and the MCP tools agree on the shape.
_PAPER_FIELDS = """
    p.arxiv_id        AS arxiv_id,
    p.title           AS title,
    p.published.year  AS year,
    p.citation_count  AS citation_count,
    p.primary_category AS category
"""


def paper_by_id(arxiv_id: str) -> Query:
    return (
        f"""
        MATCH (p:Paper {{arxiv_id: $arxiv_id}})
        OPTIONAL MATCH (a:Author)-[r:AUTHORED]->(p)
        OPTIONAL MATCH (p)-[:USES|INTRODUCES]->(m:Method)
        RETURN {_PAPER_FIELDS},
               p.abstract AS abstract,
               p.pdf_url  AS pdf_url,
               collect(DISTINCT a.name)[..12] AS authors,
               collect(DISTINCT m.name)       AS methods
        """,
        {"arxiv_id": arxiv_id},
    )


def search_papers_fulltext(query: str, top_k: int = 5, year_from: int | None = None,
                           category: str | None = None) -> Query:
    """Keyword search. Available in Graph-only mode, where no embeddings exist."""
    filters = ""
    if year_from is not None:
        filters += " AND p.published.year >= $year_from"
    if category is not None:
        filters += " AND p.primary_category = $category"

    return (
        f"""
        CALL db.index.fulltext.queryNodes('paper_text', $query) YIELD node AS p, score
        WITH p, score
        WHERE p:Paper{filters}
        RETURN {_PAPER_FIELDS}, score
        ORDER BY score DESC
        LIMIT $top_k
        """,
        {"query": query, "top_k": top_k, "year_from": year_from, "category": category},
    )


def search_papers_vector(top_k: int = 5, year_from: int | None = None,
                         category: str | None = None) -> Query:
    """Semantic search over the paper embedding index.

    The caller supplies ``$qvec``. Uses the SEARCH clause rather than the
    deprecated ``db.index.vector.queryNodes`` procedure, which lets the filters
    run inside the index traversal: a narrow filter still returns top_k rows
    instead of whatever survived an unfiltered top-k.
    """
    filters = []
    if year_from is not None:
        filters.append("p.published >= date($year_from)")
    if category is not None:
        filters.append("p.primary_category = $category")
    where = f" WHERE {' AND '.join(filters)}" if filters else ""

    return (
        f"""
        MATCH (p:Paper)
          SEARCH p IN (
            VECTOR INDEX paper_embedding FOR $qvec{where}
            LIMIT $top_k
          ) SCORE AS score
        RETURN {_PAPER_FIELDS}, score
        ORDER BY score DESC
        """,
        {
            "top_k": top_k,
            "year_from": f"{year_from}-01-01" if year_from is not None else None,
            "category": category,
        },
    )


def citation_neighborhood(arxiv_id: str, hops: int = 1, direction: str = "both",
                          limit: int = 25) -> Query:
    """Subgraph around one paper. This is what the canvas draws."""
    if direction not in {"cites", "cited_by", "both"}:
        raise ValueError(f"Unsupported direction: {direction!r}. Expected cites, cited_by or both.")
    if not 1 <= hops <= 3:
        raise ValueError(f"hops must be between 1 and 3, got {hops}.")

    pattern = {
        "cites": f"(p)-[:CITES*1..{hops}]->(n:Paper)",
        "cited_by": f"(p)<-[:CITES*1..{hops}]-(n:Paper)",
        "both": f"(p)-[:CITES*1..{hops}]-(n:Paper)",
    }[direction]

    return (
        f"""
        MATCH (p:Paper {{arxiv_id: $arxiv_id}})
        MATCH path = {pattern}
        WITH p, n, path
        ORDER BY n.citation_count DESC
        LIMIT $limit
        UNWIND relationships(path) AS rel
        RETURN collect(DISTINCT {{
                   arxiv_id: n.arxiv_id, title: n.title, year: n.published.year,
                   citation_count: n.citation_count
               }}) AS nodes,
               collect(DISTINCT {{
                   source: startNode(rel).arxiv_id, target: endNode(rel).arxiv_id
               }}) AS edges,
               {{arxiv_id: p.arxiv_id, title: p.title, year: p.published.year,
                 citation_count: p.citation_count}} AS seed
        """,
        {"arxiv_id": arxiv_id, "limit": limit},
    )


def citation_lineage(seed_ids: list[str], direction: str = "cites", max_hops: int = 3) -> Query:
    """Ordered ancestry or descent of an idea.

    A flat retriever cannot produce this: the result is a chain ordered by
    publication date, not a set of textually similar papers.
    """
    if direction not in {"cites", "cited_by"}:
        raise ValueError(f"Unsupported direction: {direction!r}. Expected cites or cited_by.")
    if not 1 <= max_hops <= 4:
        raise ValueError(f"max_hops must be between 1 and 4, got {max_hops}.")

    arrow = f"-[:CITES*1..{max_hops}]->" if direction == "cites" else f"<-[:CITES*1..{max_hops}]-"

    return (
        f"""
        MATCH (s:Paper) WHERE s.arxiv_id IN $seed_ids
        MATCH path = (s){arrow}(n:Paper)
        WITH n, min(length(path)) AS hops
        RETURN n.arxiv_id AS arxiv_id, n.title AS title, n.published.year AS year,
               n.citation_count AS citation_count, hops
        ORDER BY year ASC, citation_count DESC
        LIMIT $limit
        """,
        {"seed_ids": seed_ids, "limit": 40},
    )


def shortest_citation_path(from_id: str, to_id: str, max_hops: int = 4) -> Query:
    """How two ideas are connected. The single clearest argument for the graph."""
    if not 1 <= max_hops <= 6:
        raise ValueError(f"max_hops must be between 1 and 6, got {max_hops}.")

    return (
        f"""
        MATCH (a:Paper {{arxiv_id: $from_id}}), (b:Paper {{arxiv_id: $to_id}})
        MATCH path = shortestPath((a)-[:CITES*1..{max_hops}]-(b))
        RETURN [n IN nodes(path) | {{
                   arxiv_id: n.arxiv_id, title: n.title, year: n.published.year
               }}] AS chain,
               length(path) AS hops
        """,
        {"from_id": from_id, "to_id": to_id},
    )


def compare_methods(method_a: str, method_b: str) -> Query:
    """Set intersection and difference over two methods.

    The "papers that use A but not B" half has no embedding equivalent: vector
    space has no negation.
    """
    return (
        """
        MATCH (ma:Method {name: $method_a})
        MATCH (mb:Method {name: $method_b})
        OPTIONAL MATCH (p:Paper)-[:USES|INTRODUCES]->(ma)
        WITH ma, mb, collect(DISTINCT p) AS papers_a
        OPTIONAL MATCH (q:Paper)-[:USES|INTRODUCES]->(mb)
        WITH ma, mb, papers_a, collect(DISTINCT q) AS papers_b
        RETURN
            [p IN papers_a WHERE p IN papers_b     | {arxiv_id: p.arxiv_id, title: p.title}][..15] AS both,
            [p IN papers_a WHERE NOT p IN papers_b | {arxiv_id: p.arxiv_id, title: p.title}][..15] AS only_a,
            [p IN papers_b WHERE NOT p IN papers_a | {arxiv_id: p.arxiv_id, title: p.title}][..15] AS only_b,
            ma.name AS method_a, mb.name AS method_b
        """,
        {"method_a": method_a, "method_b": method_b},
    )


def evidence_subgraph(seed_ids: list[str], hops: int = 2, limit: int = 30) -> Query:
    """Everything reachable from the seeds, with the snippets used as evidence."""
    if not 1 <= hops <= 3:
        raise ValueError(f"hops must be between 1 and 3, got {hops}.")

    return (
        f"""
        MATCH (s:Paper) WHERE s.arxiv_id IN $seed_ids
        MATCH path = (s)-[:CITES*0..{hops}]-(n:Paper)
        WITH DISTINCT n, min(length(path)) AS hops_from_seed
        ORDER BY hops_from_seed ASC, n.citation_count DESC
        LIMIT $limit
        OPTIONAL MATCH (n)-[:USES|INTRODUCES]->(m:Method)
        RETURN n.arxiv_id AS arxiv_id, n.title AS title, n.abstract AS abstract,
               n.published.year AS year, n.citation_count AS citation_count,
               hops_from_seed, collect(DISTINCT m.name) AS methods
        """,
        {"seed_ids": seed_ids, "limit": limit},
    )


def subgraph_edges(arxiv_ids: list[str]) -> Query:
    """Citation edges among an already selected set of papers."""
    return (
        """
        MATCH (a:Paper)-[:CITES]->(b:Paper)
        WHERE a.arxiv_id IN $arxiv_ids AND b.arxiv_id IN $arxiv_ids
        RETURN a.arxiv_id AS source, b.arxiv_id AS target
        """,
        {"arxiv_ids": arxiv_ids},
    )


def graph_stats() -> Query:
    """Counts for the UI header. Works without any LLM key."""
    return (
        """
        MATCH (p:Paper) WITH count(p) AS papers
        MATCH ()-[c:CITES]->() WITH papers, count(c) AS citations
        MATCH (m:Method) WITH papers, citations, count(m) AS methods
        MATCH (a:Author) RETURN papers, citations, methods, count(a) AS authors
        """,
        {},
    )

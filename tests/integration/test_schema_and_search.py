"""Schema and vector search against a live Neo4j.

Excluded from the default run (`addopts = -m "not integration"`). To run it:

    docker run -d --name neo4j-test -p 7687:7687 \
        -e NEO4J_AUTH=neo4j/citegraph neo4j:2026.06-community
    NEO4J_TEST_URI=bolt://localhost:7687 pytest -m integration

These assertions exist because three plausible-looking choices turned out to be
wrong against a real server, and only a live database catches that:
  - the native VECTOR type needs the block store format, unavailable in Community
  - db.index.vector.queryNodes is deprecated in favour of the SEARCH clause
  - filters belong inside SEARCH, otherwise they run after top-k
"""

import os
from pathlib import Path

import pytest

neo4j = pytest.importorskip("neo4j")

pytestmark = pytest.mark.integration

URI = os.getenv("NEO4J_TEST_URI", "bolt://localhost:7687")
AUTH = (os.getenv("NEO4J_TEST_USER", "neo4j"), os.getenv("NEO4J_TEST_PASSWORD", "citegraph"))
SCHEMA = Path(__file__).resolve().parents[2] / "app" / "graph" / "schema.cypher"
DIM = 3

PAPERS = [
    ("old1", "FlashAttention", "2022-05-27", "cs.LG", 900, [0.10, 0.20, 0.30]),
    ("new1", "Ring Attention", "2025-03-01", "cs.LG", 120, [0.11, 0.19, 0.31]),
    ("cl1", "A retrieval paper", "2025-06-01", "cs.CL", 50, [0.09, 0.21, 0.29]),
]


@pytest.fixture(scope="module")
def session():
    driver = neo4j.GraphDatabase.driver(URI, auth=AUTH)
    try:
        driver.verify_connectivity()
    except Exception as exc:  # noqa: BLE001 - any failure means no server to test against
        driver.close()
        pytest.skip(f"No Neo4j at {URI}: {exc}")

    with driver.session() as s:
        s.run("MATCH (n) DETACH DELETE n")
        for statement in _statements(SCHEMA.read_text(encoding="utf-8").replace("$dim", str(DIM))):
            s.run(statement)
        for arxiv_id, title, published, category, citations, embedding in PAPERS:
            s.run(
                """
                CREATE (p:Paper {arxiv_id: $arxiv_id, title: $title,
                                 published: date($published), primary_category: $category,
                                 citation_count: $citations, embedding: $embedding})
                """,
                arxiv_id=arxiv_id, title=title, published=published,
                category=category, citations=citations, embedding=embedding,
            )
        s.run(
            "MATCH (a:Paper {arxiv_id:'new1'}), (b:Paper {arxiv_id:'old1'}) CREATE (a)-[:CITES]->(b)"
        )
        yield s

    driver.close()


def _statements(script: str) -> list[str]:
    lines = [ln for ln in script.splitlines() if not ln.strip().startswith("//")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def test_schema_applies_cleanly(session):
    names = {r["name"] for r in session.run("SHOW INDEXES YIELD name RETURN name")}
    assert {"paper_id", "paper_embedding", "method_embedding", "paper_text"} <= names


def test_vector_index_carries_filterable_properties(session):
    """Without these the year filter would degrade to post-filtering."""
    row = session.run(
        "SHOW INDEXES YIELD name, properties WHERE name = 'paper_embedding' RETURN properties"
    ).single()
    assert set(row["properties"]) == {"embedding", "published", "primary_category"}


def test_search_clause_returns_scored_rows(session):
    from app.graph.queries import search_papers_vector

    query, params = search_papers_vector(top_k=3)
    rows = session.run(query, qvec=[0.1, 0.2, 0.3], **params).data()

    assert len(rows) == 3
    assert rows[0]["score"] > 0
    assert rows == sorted(rows, key=lambda r: r["score"], reverse=True)


def test_filter_runs_inside_the_index_scan(session):
    """A filtered search must still fill top_k, not return whatever survived."""
    from app.graph.queries import search_papers_vector

    query, params = search_papers_vector(top_k=2, year_from=2025)
    rows = session.run(query, qvec=[0.1, 0.2, 0.3], **params).data()

    assert {r["arxiv_id"] for r in rows} == {"new1", "cl1"}
    assert all(r["year"] >= 2025 for r in rows)


def test_category_filter(session):
    from app.graph.queries import search_papers_vector

    query, params = search_papers_vector(top_k=5, category="cs.CL")
    rows = session.run(query, qvec=[0.1, 0.2, 0.3], **params).data()

    assert [r["arxiv_id"] for r in rows] == ["cl1"]


def test_shortest_citation_path(session):
    from app.graph.queries import shortest_citation_path

    query, params = shortest_citation_path("new1", "old1")
    row = session.run(query, **params).single()

    assert row["hops"] == 1
    assert [n["arxiv_id"] for n in row["chain"]] == ["new1", "old1"]

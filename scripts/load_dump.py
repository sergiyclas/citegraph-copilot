"""Load the committed dump into Neo4j.

Runs as a one-shot container before the agents start, so the first question after
`docker compose up` hits a populated graph instead of an empty one.

Needs no API key: the dump already contains the vectors. That is what makes
Graph-only mode a real mode rather than an apology.

    python scripts/load_dump.py [--drop]
"""

import argparse
import csv
import gzip
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.graph.driver import close_drivers, session
from app.llm.providers import active_embedding_model
from config import GRAPH_DUMP_DIR, LLM_PROVIDER

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("load_dump")

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "app" / "graph" / "schema.cypher"
BATCH = 500


def wait_for_neo4j(timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            with session() as s:
                s.run("RETURN 1").consume()
            return
        except Exception as exc:  # noqa: BLE001 - retry on any connection failure
            last_error = exc
            time.sleep(3)
    raise SystemExit(f"Neo4j did not become available within {timeout:.0f}s: {last_error}")


def check_manifest(manifest: dict) -> int:
    """Refuse to load when the dump and the configuration disagree.

    A 1536-dimension dump searched with a 768-dimension model does not fail
    loudly, it just returns nonsense. Better to stop here with the exact fix.
    """
    dump_model = manifest.get("embedding_model")
    dump_dim = manifest.get("embedding_dim")

    if not dump_model or not dump_dim:
        logger.warning(
            "Dump has no embeddings yet. Loading in Graph-only mode: structural queries "
            "will work, semantic search will not. Run scripts/embed_dump.py to add vectors."
        )
        return 0

    configured = active_embedding_model()
    if configured and configured != dump_model:
        raise SystemExit(
            f"Embedding model mismatch.\n"
            f"  dump was built with : {dump_model} ({dump_dim} dimensions)\n"
            f"  configured now      : {configured} (LLM_PROVIDER={LLM_PROVIDER})\n\n"
            f"Searching a vector space built by a different model returns plausible "
            f"nonsense rather than an error. Fix by either:\n"
            f"  - setting EMBEDDING_MODEL={dump_model} in .env, or\n"
            f"  - regenerating the vectors: python scripts/embed_dump.py"
        )
    return int(dump_dim)


def apply_schema(dim: int) -> None:
    script = SCHEMA_PATH.read_text(encoding="utf-8").replace("$dim", str(dim or 1536))
    lines = [ln for ln in script.splitlines() if not ln.strip().startswith("//")]
    statements = [s.strip() for s in "\n".join(lines).split(";") if s.strip()]

    with session() as s:
        for statement in statements:
            s.run(statement).consume()
    logger.info("Applied %d schema statements", len(statements))


def load_papers(papers: list[dict], vectors: np.ndarray | None) -> None:
    rows = []
    for i, paper in enumerate(papers):
        row = {
            "arxiv_id": paper["arxiv_id"],
            "title": paper["title"],
            "abstract": paper["abstract"],
            "published": paper["published"],
            "primary_category": paper.get("primary_category"),
            "categories": paper.get("categories") or [],
            "pdf_url": paper.get("pdf_url"),
            "is_seed": bool(paper.get("is_seed")),
            "authors": paper.get("authors") or [],
            "embedding": vectors[i].tolist() if vectors is not None else None,
        }
        rows.append(row)

    query = """
    UNWIND $rows AS row
    MERGE (p:Paper {arxiv_id: row.arxiv_id})
    SET p.title = row.title,
        p.abstract = row.abstract,
        p.published = date(row.published),
        p.primary_category = row.primary_category,
        p.categories = row.categories,
        p.pdf_url = row.pdf_url,
        p.is_seed = row.is_seed,
        p.citation_count = coalesce(p.citation_count, 0)
    FOREACH (_ IN CASE WHEN row.embedding IS NULL THEN [] ELSE [1] END |
        SET p.embedding = row.embedding)
    WITH p, row
    UNWIND range(0, size(row.authors) - 1) AS idx
    WITH p, row.authors[idx] AS author_name, idx
    MERGE (a:Author {author_key: toLower(author_name)})
      ON CREATE SET a.name = author_name
    MERGE (a)-[r:AUTHORED]->(p)
      ON CREATE SET r.position = idx
    """
    _run_batched(query, rows, "papers")

    category_query = """
    UNWIND $rows AS row
    MATCH (p:Paper {arxiv_id: row.arxiv_id})
    UNWIND row.categories AS code
    MERGE (c:Category {code: code})
    MERGE (p)-[r:IN_CATEGORY]->(c)
      ON CREATE SET r.is_primary = (code = row.primary_category)
    """
    _run_batched(category_query, [r for r in rows if r["categories"]], "categories")


def load_edges(edges: list[dict]) -> None:
    query = """
    UNWIND $rows AS row
    MATCH (a:Paper {arxiv_id: row.source})
    MATCH (b:Paper {arxiv_id: row.target})
    MERGE (a)-[:CITES]->(b)
    """
    _run_batched(query, edges, "citation edges")

    # citation_count is the in-degree inside this corpus, not the global count:
    # node size in the UI should reflect the graph the user is actually looking at.
    with session() as s:
        s.run(
            """
            MATCH (p:Paper)
            OPTIONAL MATCH (p)<-[c:CITES]-()
            WITH p, count(c) AS in_degree
            SET p.citation_count = in_degree
            """
        ).consume()
    logger.info("Recomputed citation_count from in-corpus in-degree")


def load_methods(payload: dict) -> None:
    methods = payload.get("methods") or []
    links = payload.get("links") or []
    if not methods:
        logger.info("No methods in dump; skipping")
        return

    _run_batched(
        """
        UNWIND $rows AS row
        MERGE (m:Method {name: row.name})
        SET m.aliases = row.aliases, m.paper_count = row.paper_count
        """,
        methods,
        "methods",
    )
    _run_batched(
        """
        UNWIND $rows AS row
        MATCH (p:Paper {arxiv_id: row.arxiv_id})
        MATCH (m:Method {name: row.method})
        FOREACH (_ IN CASE WHEN row.type = 'INTRODUCES' THEN [1] ELSE [] END |
            MERGE (p)-[:INTRODUCES]->(m))
        FOREACH (_ IN CASE WHEN row.type = 'USES' THEN [1] ELSE [] END |
            MERGE (p)-[:USES]->(m))
        """,
        links,
        "method links",
    )

    # EXTENDS is derived, not extracted: if a paper using method B cites the paper
    # that introduced A, B builds on A.
    with session() as s:
        result = s.run(
            """
            MATCH (introducer:Paper)-[:INTRODUCES]->(a:Method)
            MATCH (later:Paper)-[:INTRODUCES]->(b:Method)
            WHERE (later)-[:CITES]->(introducer) AND a <> b
            MERGE (b)-[:EXTENDS]->(a)
            RETURN count(*) AS created
            """
        ).single()
    logger.info("Derived %s EXTENDS relationships", result["created"] if result else 0)


def _run_batched(query: str, rows: list[dict], label: str) -> None:
    if not rows:
        logger.info("No %s to load", label)
        return
    with session() as s:
        for start in range(0, len(rows), BATCH):
            s.run(query, rows=rows[start:start + BATCH]).consume()
    logger.info("Loaded %d %s", len(rows), label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, default=GRAPH_DUMP_DIR)
    parser.add_argument("--drop", action="store_true", help="delete existing nodes first")
    args = parser.parse_args()

    papers_path = args.dump / "papers.jsonl.gz"
    if not papers_path.exists():
        raise SystemExit(
            f"{papers_path} not found.\n"
            f"The dump is committed to the repository; if it is missing, rebuild it with "
            f"scripts/build_dump.py."
        )

    manifest = json.loads((args.dump / "manifest.json").read_text(encoding="utf-8"))
    dim = check_manifest(manifest)

    with gzip.open(papers_path, "rt", encoding="utf-8") as fh:
        papers = [json.loads(line) for line in fh]

    vectors = None
    vectors_path = args.dump / "embeddings.f32.npy"
    if vectors_path.exists() and dim:
        vectors = np.load(vectors_path)
        if len(vectors) != len(papers):
            raise SystemExit(
                f"embeddings.f32.npy has {len(vectors)} rows but papers.jsonl.gz has "
                f"{len(papers)}. Regenerate with scripts/embed_dump.py."
            )
        if manifest.get("embedding_first_id") not in (None, papers[0]["arxiv_id"]):
            raise SystemExit(
                "Vector row order does not match the paper file; regenerate with "
                "scripts/embed_dump.py."
            )

    edges_path = args.dump / "edges.csv.gz"
    with gzip.open(edges_path, "rt", encoding="utf-8") as fh:
        edges = list(csv.DictReader(fh))

    methods_path = args.dump / "methods.json"
    methods = json.loads(methods_path.read_text(encoding="utf-8")) if methods_path.exists() else {}

    wait_for_neo4j()

    if args.drop:
        with session() as s:
            s.run("MATCH (n) DETACH DELETE n").consume()
        logger.info("Dropped existing graph")

    apply_schema(dim)
    load_papers(papers, vectors)
    load_edges(edges)
    load_methods(methods)

    with session() as s:
        counts = s.run(
            """
            MATCH (p:Paper) WITH count(p) AS papers
            MATCH ()-[c:CITES]->() WITH papers, count(c) AS citations
            OPTIONAL MATCH (m:Method) WITH papers, citations, count(m) AS methods
            OPTIONAL MATCH (a:Author) RETURN papers, citations, methods, count(a) AS authors
            """
        ).single()
    logger.info(
        "Graph ready: %s papers, %s citations, %s methods, %s authors",
        counts["papers"], counts["citations"], counts["methods"], counts["authors"],
    )
    close_drivers()


if __name__ == "__main__":
    main()

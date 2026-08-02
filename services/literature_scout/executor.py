"""Skills for the literature scout.

Owns the outside world: arXiv and Semantic Scholar, their rate limits, their
timeouts and their occasional absence. That is a different failure profile from
the rest of the stack, and it is why the scout is a separate service - a slow
third-party API should degrade on its own rather than stall the orchestrator.

expand_coverage is genuinely multi-step: search, filter for relevance,
deduplicate against the graph we already have, then stop and wait for a person.
It ends in input-required rather than completed, which is the part of the task
lifecycle that a stateless tool call cannot represent.
"""

import logging
from typing import Any

from app.graph.driver import run_read
from config import CACHE_DIR, SEMANTIC_SCHOLAR_API_KEY
from scripts.sources import ArxivMetadata, Cache, SemanticScholar

logger = logging.getLogger(__name__)

MAX_PROPOSAL = 12
# Rough cost signal for the approval card: embedding plus method extraction.
TOKENS_PER_PAPER = 280

_cache = Cache(CACHE_DIR)
_arxiv: ArxivMetadata | None = None
_s2: SemanticScholar | None = None


def _arxiv_client() -> ArxivMetadata:
    global _arxiv
    if _arxiv is None:
        _arxiv = ArxivMetadata(_cache)
    return _arxiv


def _s2_client() -> SemanticScholar:
    global _s2
    if _s2 is None:
        _s2 = SemanticScholar(_cache, SEMANTIC_SCHOLAR_API_KEY)
    return _s2


def _known_ids() -> set[str]:
    return {r["arxiv_id"] for r in run_read("MATCH (p:Paper) RETURN p.arxiv_id AS arxiv_id", {})}


async def fetch_paper(arguments: dict[str, Any]) -> dict:
    """Metadata and abstract for one arXiv paper."""
    arxiv_id = arguments.get("arxiv_id")
    if not arxiv_id:
        return {"error": "fetch_paper needs an 'arxiv_id'."}

    records = _arxiv_client().fetch([arxiv_id])
    if arxiv_id not in records:
        return {"error": f"arXiv has no record for {arxiv_id}."}
    return records[arxiv_id]


async def expand_coverage(arguments: dict[str, Any]) -> dict:
    """Propose papers that would fill a gap, and wait for approval.

    Returns ``_requires_input``, which parks the task in input-required. Nothing
    is written here: the proposal goes back to the orchestrator, a human edits
    and approves it, and only then does the graph analyst ingest.
    """
    seed_ids = arguments.get("seed_ids") or []
    if isinstance(seed_ids, str):
        seed_ids = [seed_ids]
    topic = arguments.get("topic") or arguments.get("question") or ""
    budget = min(int(arguments.get("budget_papers", 12)), MAX_PROPOSAL)

    if not seed_ids and not topic:
        return {"error": "expand_coverage needs 'seed_ids' or a 'topic'."}

    known = _known_ids()
    s2 = _s2_client()

    # Candidates are papers cited by, or citing, what we already hold. Following
    # existing edges keeps the graph connected; a keyword search would bolt on
    # islands that no traversal can reach.
    candidates: dict[str, int] = {}
    for seed in seed_ids[:5]:
        try:
            neighbours = s2.references(seed, limit=60) + s2.citations(seed, limit=60)
        except Exception as exc:  # noqa: BLE001 - a third-party outage is not our failure
            logger.warning("Semantic Scholar unavailable for %s: %s", seed, exc)
            continue
        for other in neighbours:
            if other not in known:
                candidates[other] = candidates.get(other, 0) + 1

    if not candidates:
        return {
            "proposal": [],
            "note": "No new papers found. Either the neighbourhood is already in the "
                    "graph, or Semantic Scholar did not respond.",
        }

    ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)[:budget]
    records = _arxiv_client().fetch([arxiv_id for arxiv_id, _ in ranked])

    proposal = []
    for arxiv_id, links in ranked:
        record = records.get(arxiv_id)
        if not record:
            continue
        proposal.append({
            "arxiv_id": arxiv_id,
            "title": record["title"],
            "year": int(record["published"][:4]),
            "abstract": record["abstract"],
            "published": record["published"],
            "primary_category": record.get("primary_category"),
            "categories": record.get("categories") or [],
            "pdf_url": record.get("pdf_url"),
            # How many papers already in the graph point at this one. A higher
            # number means it sits closer to what the question is about.
            "cited_by_seed": links,
            "relevance": round(min(1.0, links / 4), 2),
        })

    if not proposal:
        return {"proposal": [], "note": "Candidates found, but none had arXiv metadata."}

    payload = {
        "kind": "approve_ingest",
        "topic": topic,
        "papers": proposal,
        "estimated_tokens": len(proposal) * TOKENS_PER_PAPER,
    }
    logger.info("Proposing %d papers for approval", len(proposal))
    return {"proposal": proposal, "estimated_tokens": payload["estimated_tokens"],
            "_requires_input": payload}


SKILLS = {
    "expand_coverage": expand_coverage,
    "fetch_paper": fetch_paper,
}

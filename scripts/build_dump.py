"""Build the committed citation dump.

Needs network access but no LLM key: this stage is pure crawling, so it can be
re-run at any time regardless of which provider key is available. Embeddings are
a separate stage (scripts/embed_dump.py) so vectors can be regenerated with a
different provider without crawling arXiv again.

Selection strategy: seeded topic-cluster crawl. Random arXiv samples produce a
graph with almost no edges, so candidates are kept only when they connect to the
seed set at least twice. The run aborts if the resulting graph is too sparse to
be worth visualising - discovering that during a demo recording is worse than
failing here.

    python scripts/build_dump.py [--target 800] [--dry-run]
"""

import argparse
import csv
import gzip
import json
import logging
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    CACHE_DIR,
    GRAPH_DUMP_DIR,
    SEMANTIC_SCHOLAR_API_KEY,
    TARGET_PAPER_COUNT,
)
from scripts import seeds
from scripts.sources import ArxivMetadata, Cache, SemanticScholar

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_dump")

MIN_LINKS_TO_SEEDS = 2
MIN_MEAN_DEGREE = 4.0
MIN_LCC_FRACTION = 0.70


def resolve_seeds(arxiv: ArxivMetadata) -> dict[str, str]:
    """Title -> arXiv id. Fails loudly when a seed no longer resolves."""
    resolved: dict[str, str] = {}
    missing: list[str] = []

    for title in seeds.all_titles():
        match = arxiv.find_by_title(title)
        if match:
            resolved[match["arxiv_id"]] = title
            logger.info("seed %-12s %s", match["arxiv_id"], title[:60])
        else:
            missing.append(title)

    if missing:
        logger.warning("%d seed titles did not resolve to an arXiv id:", len(missing))
        for title in missing:
            logger.warning("   %s", title)
    if len(resolved) < 10:
        raise SystemExit(f"Only {len(resolved)} seeds resolved; the crawl needs a denser starting set.")

    return resolved


def crawl(s2: SemanticScholar, seed_ids: set[str], target: int) -> tuple[set[str], set[tuple[str, str]]]:
    """Expand from the seeds and keep well-connected candidates."""
    edges: set[tuple[str, str]] = set()
    links_to_seeds: Counter[str] = Counter()

    logger.info("Hop 1: references and citations of %d seeds", len(seed_ids))
    for i, seed in enumerate(sorted(seed_ids), 1):
        for cited in s2.references(seed):
            edges.add((seed, cited))
            if cited not in seed_ids:
                links_to_seeds[cited] += 1
        for citing in s2.citations(seed):
            edges.add((citing, seed))
            if citing not in seed_ids:
                links_to_seeds[citing] += 1
        logger.info("  [%d/%d] %s -> %d edges so far", i, len(seed_ids), seed, len(edges))

    keep = {paper for paper, links in links_to_seeds.items() if links >= MIN_LINKS_TO_SEEDS}
    logger.info("Hop 1 kept %d candidates with >=%d links to seeds", len(keep), MIN_LINKS_TO_SEEDS)

    selected = set(seed_ids) | keep
    if len(selected) > target:
        ranked = sorted(keep, key=lambda p: links_to_seeds[p], reverse=True)
        selected = set(seed_ids) | set(ranked[: target - len(seed_ids)])
        logger.info("Trimmed to %d papers by link count", len(selected))
    else:
        # Hop 2 over the best-connected candidates, to thicken the graph.
        budget = target - len(selected)
        frontier = sorted(keep, key=lambda p: links_to_seeds[p], reverse=True)[:40]
        logger.info("Hop 2: expanding %d best-connected papers, budget %d", len(frontier), budget)
        second: Counter[str] = Counter()
        for paper in frontier:
            for cited in s2.references(paper, limit=100):
                edges.add((paper, cited))
                if cited not in selected:
                    second[cited] += 1
        for paper, _ in second.most_common(budget):
            if second[paper] >= MIN_LINKS_TO_SEEDS:
                selected.add(paper)
        logger.info("After hop 2: %d papers", len(selected))

    # Keep only edges whose both ends survived selection.
    edges = {(a, b) for a, b in edges if a in selected and b in selected and a != b}
    return selected, edges


def largest_component(nodes: set[str], edges: set[tuple[str, str]]) -> int:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)

    seen: set[str] = set()
    largest = 0
    for start in nodes:
        if start in seen:
            continue
        size = 0
        queue = deque([start])
        seen.add(start)
        while queue:
            node = queue.popleft()
            size += 1
            for neighbour in adjacency[node] - seen:
                seen.add(neighbour)
                queue.append(neighbour)
        largest = max(largest, size)
    return largest


def assert_graph_is_usable(nodes: set[str], edges: set[tuple[str, str]]) -> dict:
    """Abort on a graph too sparse for multi-hop questions or visualisation."""
    node_count, edge_count = len(nodes), len(edges)
    mean_degree = (2 * edge_count / node_count) if node_count else 0.0
    lcc = largest_component(nodes, edges)
    lcc_fraction = lcc / node_count if node_count else 0.0

    stats = {
        "paper_count": node_count,
        "edge_count": edge_count,
        "mean_degree": round(mean_degree, 2),
        "largest_component": lcc,
        "largest_component_fraction": round(lcc_fraction, 3),
    }
    logger.info("Graph stats: %s", stats)

    problems = []
    if mean_degree < MIN_MEAN_DEGREE:
        problems.append(f"mean degree {mean_degree:.2f} < {MIN_MEAN_DEGREE}")
    if lcc_fraction < MIN_LCC_FRACTION:
        problems.append(f"largest component {lcc_fraction:.0%} < {MIN_LCC_FRACTION:.0%}")
    if problems:
        raise SystemExit(
            "Graph is too sparse to be useful: "
            + "; ".join(problems)
            + ".\nWiden the seed clusters in scripts/seeds.py or lower MIN_LINKS_TO_SEEDS."
        )

    return stats


def write_dump(papers: dict[str, dict], edges: set[tuple[str, str]], stats: dict,
               seed_ids: set[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    papers_path = out_dir / "papers.jsonl.gz"
    with gzip.open(papers_path, "wt", encoding="utf-8") as fh:
        for arxiv_id in sorted(papers):
            record = dict(papers[arxiv_id])
            record["is_seed"] = arxiv_id in seed_ids
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    edges_path = out_dir / "edges.csv.gz"
    with gzip.open(edges_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["source", "target", "type"])
        for source, target in sorted(edges):
            writer.writerow([source, target, "CITES"])

    manifest = {
        "built_by": "scripts/build_dump.py",
        **stats,
        "seed_count": len(seed_ids),
        "embedding_model": None,
        "embedding_dim": None,
        "sources": {
            "metadata": "arXiv API (CC0)",
            "citations": "Semantic Scholar Graph API (identifier pairs only)",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    logger.info("Wrote %s (%.1f KB)", papers_path.name, papers_path.stat().st_size / 1024)
    logger.info("Wrote %s (%.1f KB)", edges_path.name, edges_path.stat().st_size / 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=TARGET_PAPER_COUNT)
    parser.add_argument("--out", type=Path, default=GRAPH_DUMP_DIR)
    parser.add_argument("--dry-run", action="store_true", help="crawl and report stats, write nothing")
    args = parser.parse_args()

    cache = Cache(CACHE_DIR)
    s2 = SemanticScholar(cache, SEMANTIC_SCHOLAR_API_KEY)
    arxiv = ArxivMetadata(cache)

    try:
        seed_map = resolve_seeds(arxiv)
        seed_ids = set(seed_map)
        logger.info("Resolved %d seeds", len(seed_ids))

        selected, edges = crawl(s2, seed_ids, args.target)

        logger.info("Fetching arXiv metadata for %d papers", len(selected))
        papers = arxiv.fetch(sorted(selected))
        logger.info("Got metadata for %d of %d", len(papers), len(selected))

        # A paper without metadata cannot be shown, so drop it and its edges.
        known = set(papers)
        dropped = selected - known
        if dropped:
            logger.warning("Dropping %d papers with no arXiv metadata", len(dropped))
        edges = {(a, b) for a, b in edges if a in known and b in known}

        stats = assert_graph_is_usable(known, edges)

        if args.dry_run:
            logger.info("Dry run: nothing written")
            return

        write_dump(papers, edges, stats, seed_ids & known, args.out)
        logger.info("Done. Next: scripts/extract_methods.py, then scripts/embed_dump.py")
    finally:
        s2.close()
        arxiv.close()


if __name__ == "__main__":
    main()

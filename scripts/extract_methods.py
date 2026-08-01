"""Extract method entities from abstracts.

Methods are what make set questions answerable: "which papers use A but not B" is
a set difference over (:Paper)-[:USES]->(:Method), an operation vector search
cannot express because embedding space has no negation.

Needs an LLM key. Every response is cached on disk keyed by paper id and model,
so re-runs and interrupted runs cost nothing.

    python scripts/extract_methods.py [--limit 50]
"""

import argparse
import gzip
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm.providers import active_embedding_model, get_chat_model
from config import CACHE_DIR, GRAPH_DUMP_DIR, has_llm_key
from scripts.sources import Cache

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("extract_methods")

PROMPT = """You label machine-learning papers with the named methods they introduce or use.

Return JSON only, matching this shape:
{{"introduces": ["..."], "uses": ["..."]}}

Rules:
- Use the canonical short name a researcher would say out loud: "LoRA", "FlashAttention",
  "RAG", "rotary position embeddings". Never a full sentence.
- "introduces" holds methods this paper is the origin of, usually at most one or two.
- "uses" holds methods it builds on or evaluates against.
- Include at most 5 entries in total. Omit generic terms such as "transformer",
  "neural network", "deep learning", "fine-tuning", "attention" on their own.
- If nothing specific is named, return empty lists.

Title: {title}
Abstract: {abstract}"""

GENERIC = {
    "transformer", "transformers", "neural network", "neural networks", "deep learning",
    "attention", "self-attention", "fine-tuning", "finetuning", "language model",
    "large language model", "large language models", "llm", "llms", "machine learning",
    "nlp", "natural language processing", "pretraining", "pre-training",
}


def canonical(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip().strip(".,;:")
    # Drop a trailing expansion: "LoRA (Low-Rank Adaptation)" -> "LoRA"
    name = re.sub(r"\s*\([^)]*\)$", "", name).strip()
    return name


def is_useful(name: str) -> bool:
    return bool(name) and 2 <= len(name) <= 40 and name.lower() not in GENERIC


def parse_response(text: str) -> dict[str, list[str]]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"introduces": [], "uses": []}
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return {"introduces": [], "uses": []}

    out = {}
    for key in ("introduces", "uses"):
        names = data.get(key) or []
        if not isinstance(names, list):
            names = []
        out[key] = [n for n in (canonical(str(x)) for x in names) if is_useful(n)][:5]
    return out


def merge_aliases(counts: Counter[str]) -> dict[str, dict]:
    """Fold case and hyphen variants into the most frequent spelling."""
    groups: dict[str, list[str]] = {}
    for name in counts:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        groups.setdefault(key, []).append(name)

    methods: dict[str, dict] = {}
    for variants in groups.values():
        canonical_name = max(variants, key=lambda v: (counts[v], -len(v)))
        methods[canonical_name] = {
            "name": canonical_name,
            "aliases": sorted(v for v in variants if v != canonical_name),
            "paper_count": sum(counts[v] for v in variants),
        }
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="process only the first N papers")
    parser.add_argument("--dump", type=Path, default=GRAPH_DUMP_DIR)
    parser.add_argument("--min-papers", type=int, default=2,
                        help="drop methods mentioned by fewer papers than this")
    args = parser.parse_args()

    if not has_llm_key():
        raise SystemExit(
            "No LLM key configured. Set OPENAI_API_KEY (or switch LLM_PROVIDER) in .env.\n"
            "This stage is optional: without it the graph has no Method nodes, and "
            "method comparison queries return nothing."
        )

    papers_path = args.dump / "papers.jsonl.gz"
    if not papers_path.exists():
        raise SystemExit(f"{papers_path} not found. Run scripts/build_dump.py first.")

    with gzip.open(papers_path, "rt", encoding="utf-8") as fh:
        papers = [json.loads(line) for line in fh]
    if args.limit:
        papers = papers[: args.limit]

    cache = Cache(CACHE_DIR)
    model = get_chat_model(temperature=0.0)
    model_name = getattr(model, "model_name", None) or getattr(model, "model", "unknown")

    per_paper: dict[str, dict[str, list[str]]] = {}
    counts: Counter[str] = Counter()
    calls = 0

    for i, paper in enumerate(papers, 1):
        key = f"methods::{model_name}::{paper['arxiv_id']}"
        cached = cache.get(key)
        if cached is None:
            response = model.invoke(
                PROMPT.format(title=paper["title"], abstract=paper["abstract"][:1500])
            )
            cached = parse_response(
                response.content if isinstance(response.content, str) else str(response.content)
            )
            cache.put(key, cached)
            calls += 1

        per_paper[paper["arxiv_id"]] = cached
        for name in set(cached["introduces"]) | set(cached["uses"]):
            counts[name] += 1

        if i % 25 == 0:
            logger.info("%d/%d papers (%d live calls, %d distinct methods)",
                        i, len(papers), calls, len(counts))

    methods = merge_aliases(counts)
    methods = {name: m for name, m in methods.items() if m["paper_count"] >= args.min_papers}
    logger.info("Kept %d methods mentioned by >= %d papers", len(methods), args.min_papers)

    alias_to_canonical = {
        alias: name for name, m in methods.items() for alias in [name, *m["aliases"]]
    }
    links = []
    for arxiv_id, extracted in per_paper.items():
        for relation, names in (("INTRODUCES", extracted["introduces"]), ("USES", extracted["uses"])):
            for raw in names:
                canonical_name = alias_to_canonical.get(raw)
                if canonical_name:
                    links.append({"arxiv_id": arxiv_id, "method": canonical_name, "type": relation})

    payload = {
        "extraction_model": model_name,
        "embedding_model": active_embedding_model(),
        "methods": sorted(methods.values(), key=lambda m: -m["paper_count"]),
        "links": links,
    }
    out_path = args.dump / "methods.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    logger.info("Wrote %s: %d methods, %d links, %d live calls",
                out_path.name, len(methods), len(links), calls)


if __name__ == "__main__":
    main()

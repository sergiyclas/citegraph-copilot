"""Build embeddings for the committed dump.

Deliberately separate from build_dump.py. Crawling is slow and rate-limited;
embedding is fast, cheap and repeatable. Splitting them means vectors can be
regenerated with a different provider at any time without touching arXiv or
Semantic Scholar again - which matters when the key that built the dump is
temporary.

    python scripts/embed_dump.py                 # use LLM_PROVIDER from .env
    python scripts/embed_dump.py --provider local  # offline, no key required

The manifest records the model and dimension. load_dump.py refuses to start when
the configured model no longer matches, rather than silently searching a vector
space built by a different model.
"""

import argparse
import gzip
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm.providers import EMBEDDING_DIMENSIONS, active_embedding_model, get_embeddings  # noqa: I001
from config import GRAPH_DUMP_DIR, has_llm_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("embed_dump")

LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 128


def embedding_text(paper: dict) -> str:
    return f"{paper['title']}\n{paper['abstract']}"


def embed_with_provider(texts: list[str]) -> tuple[np.ndarray, str, int]:
    if not has_llm_key():
        raise SystemExit(
            "No LLM key configured. Either set one in .env, or run with --provider local "
            "to embed offline with sentence-transformers."
        )

    model_name = active_embedding_model()
    embedder = get_embeddings()

    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        vectors.extend(embedder.embed_documents(batch))
        logger.info("embedded %d/%d", min(start + BATCH_SIZE, len(texts)), len(texts))

    array = np.asarray(vectors, dtype=np.float32)
    expected = EMBEDDING_DIMENSIONS.get(model_name)
    if expected and array.shape[1] != expected:
        raise SystemExit(
            f"{model_name} returned {array.shape[1]} dimensions, expected {expected}. "
            f"Update EMBEDDING_DIMENSIONS in app/llm/providers.py."
        )
    return array, model_name, array.shape[1]


def embed_locally(texts: list[str]) -> tuple[np.ndarray, str, int]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Local embedding needs sentence-transformers:\n"
            "    pip install sentence-transformers"
        ) from exc

    logger.info("Loading %s (first run downloads ~130 MB)", LOCAL_MODEL)
    model = SentenceTransformer(LOCAL_MODEL)
    array = model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    ).astype(np.float32)
    return array, LOCAL_MODEL, array.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["configured", "local"], default="configured")
    parser.add_argument("--dump", type=Path, default=GRAPH_DUMP_DIR)
    args = parser.parse_args()

    papers_path = args.dump / "papers.jsonl.gz"
    manifest_path = args.dump / "manifest.json"
    if not papers_path.exists():
        raise SystemExit(f"{papers_path} not found. Run scripts/build_dump.py first.")

    with gzip.open(papers_path, "rt", encoding="utf-8") as fh:
        papers = [json.loads(line) for line in fh]
    logger.info("Embedding %d papers", len(papers))

    texts = [embedding_text(p) for p in papers]
    if args.provider == "local":
        vectors, model_name, dim = embed_locally(texts)
    else:
        vectors, model_name, dim = embed_with_provider(texts)

    if len(vectors) != len(papers):
        raise SystemExit(f"Got {len(vectors)} vectors for {len(papers)} papers.")

    out_path = args.dump / "embeddings.f32.npy"
    np.save(out_path, vectors)

    # Row order is the file order of papers.jsonl.gz; record the ids so a
    # reordered dump cannot silently pair vectors with the wrong papers.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["embedding_model"] = model_name
    manifest["embedding_dim"] = dim
    manifest["embedding_row_order"] = "papers.jsonl.gz file order"
    manifest["embedding_first_id"] = papers[0]["arxiv_id"]
    manifest["embedding_last_id"] = papers[-1]["arxiv_id"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Wrote %s: shape %s, model %s (%.1f MB)",
        out_path.name, vectors.shape, model_name, out_path.stat().st_size / 1024 / 1024,
    )


if __name__ == "__main__":
    main()

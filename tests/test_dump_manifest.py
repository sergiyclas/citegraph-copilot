"""Integrity of the committed dump.

The dump is the reason `docker compose up` works with no API key, so a corrupt
or mismatched dump breaks the whole demo. These checks are cheap and run on every
commit, catching a bad rebuild before it reaches a reviewer.
"""

import csv
import gzip
import json

import numpy as np
import pytest

from config import GRAPH_DUMP_DIR

PAPERS = GRAPH_DUMP_DIR / "papers.jsonl.gz"
EDGES = GRAPH_DUMP_DIR / "edges.csv.gz"
MANIFEST = GRAPH_DUMP_DIR / "manifest.json"
VECTORS = GRAPH_DUMP_DIR / "embeddings.f32.npy"
METHODS = GRAPH_DUMP_DIR / "methods.json"

pytestmark = pytest.mark.skipif(
    not PAPERS.exists(), reason="No dump present; run scripts/build_dump.py"
)


@pytest.fixture(scope="module")
def papers():
    with gzip.open(PAPERS, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


@pytest.fixture(scope="module")
def edges():
    with gzip.open(EDGES, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_paper_count_matches_manifest(papers, manifest):
    assert len(papers) == manifest["paper_count"]


def test_edge_count_matches_manifest(edges, manifest):
    assert len(edges) == manifest["edge_count"]


def test_paper_ids_are_unique(papers):
    ids = [p["arxiv_id"] for p in papers]
    assert len(ids) == len(set(ids))


def test_every_paper_has_the_fields_the_ui_reads(papers):
    for paper in papers:
        for field in ("arxiv_id", "title", "abstract", "published", "primary_category"):
            assert paper.get(field), f"{paper.get('arxiv_id')} is missing {field}"


def test_every_edge_connects_two_known_papers(edges, papers):
    """A dangling edge would draw an arrow to a node that does not exist."""
    known = {p["arxiv_id"] for p in papers}
    dangling = [e for e in edges if e["source"] not in known or e["target"] not in known]
    assert not dangling, f"{len(dangling)} edges point outside the corpus"


def test_no_self_citations(edges):
    assert not [e for e in edges if e["source"] == e["target"]]


def test_no_duplicate_edges(edges):
    pairs = [(e["source"], e["target"]) for e in edges]
    assert len(pairs) == len(set(pairs))


def test_graph_is_dense_enough_to_be_worth_traversing(manifest):
    """The same gate build_dump.py enforces, re-checked on the committed result."""
    assert manifest["mean_degree"] >= 4.0
    assert manifest["largest_component_fraction"] >= 0.70


def test_seed_papers_are_marked(papers):
    assert sum(1 for p in papers if p.get("is_seed")) >= 10


@pytest.mark.skipif(not VECTORS.exists(), reason="No embeddings yet")
def test_vectors_line_up_with_papers(papers, manifest):
    vectors = np.load(VECTORS)
    assert vectors.shape == (len(papers), manifest["embedding_dim"])
    assert vectors.dtype == np.float32


@pytest.mark.skipif(not VECTORS.exists(), reason="No embeddings yet")
def test_vector_row_order_is_pinned(papers, manifest):
    """Row order is positional, so a reordered dump would mislabel every vector."""
    assert manifest["embedding_first_id"] == papers[0]["arxiv_id"]
    assert manifest["embedding_last_id"] == papers[-1]["arxiv_id"]


@pytest.mark.skipif(not VECTORS.exists(), reason="No embeddings yet")
def test_no_zero_vectors():
    vectors = np.load(VECTORS)
    norms = np.linalg.norm(vectors, axis=1)
    assert (norms > 0).all(), "some papers embedded to a zero vector"


@pytest.mark.skipif(not METHODS.exists(), reason="No methods yet")
def test_method_links_reference_known_papers_and_methods(papers):
    payload = json.loads(METHODS.read_text(encoding="utf-8"))
    known_papers = {p["arxiv_id"] for p in papers}
    known_methods = {m["name"] for m in payload["methods"]}

    for link in payload["links"]:
        assert link["arxiv_id"] in known_papers
        assert link["method"] in known_methods
        assert link["type"] in {"USES", "INTRODUCES"}


@pytest.mark.skipif(not METHODS.exists(), reason="No methods yet")
def test_method_names_are_not_sentences():
    """Extraction drifts toward descriptions; the graph needs short labels."""
    payload = json.loads(METHODS.read_text(encoding="utf-8"))
    for method in payload["methods"]:
        assert len(method["name"]) <= 40, method["name"]

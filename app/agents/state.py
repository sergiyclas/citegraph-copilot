"""Shared state for the research graph.

Two fields carry custom reducers. ``trace`` accumulates so the UI can show what
happened in order, and ``subgraph`` merges by identity so two retrieval rounds
over overlapping neighbourhoods do not draw the same paper twice.
"""

import operator
from typing import Annotated, Any, Literal, TypedDict


def merge_subgraph(left: dict | None, right: dict | None) -> dict:
    """Union two subgraphs, deduplicating nodes by id and edges by endpoints.

    Ingest adds papers that the next retrieval round finds again; without this
    the canvas ends up with duplicate nodes stacked on top of each other.
    """
    left = left or {"nodes": [], "edges": []}
    right = right or {"nodes": [], "edges": []}

    nodes: dict[str, dict] = {}
    for node in [*left.get("nodes", []), *right.get("nodes", [])]:
        node_id = node.get("arxiv_id")
        if not node_id:
            continue
        # Later wins, so a node re-fetched with more fields upgrades the earlier one.
        nodes[node_id] = {**nodes.get(node_id, {}), **node}

    edges: dict[tuple[str, str], dict] = {}
    for edge in [*left.get("edges", []), *right.get("edges", [])]:
        key = (edge.get("source"), edge.get("target"))
        if None in key:
            continue
        edges[key] = edge

    return {
        "nodes": sorted(nodes.values(), key=lambda n: n.get("arxiv_id", "")),
        "edges": sorted(edges.values(), key=lambda e: (e.get("source", ""), e.get("target", ""))),
    }


def merge_evidence(left: list | None, right: list | None) -> list:
    """Concatenate evidence, keeping the first mention of each paper."""
    seen: set[str] = set()
    out = []
    for item in [*(left or []), *(right or [])]:
        arxiv_id = item.get("arxiv_id")
        if arxiv_id and arxiv_id in seen:
            continue
        if arxiv_id:
            seen.add(arxiv_id)
        out.append(item)
    return out


class ResearchState(TypedDict, total=False):
    question: str
    mode: Literal["graph", "vector", "compare"]

    plan: list[str]
    seeds: list[str]
    seed_scores: list[float]

    subgraph: Annotated[dict, merge_subgraph]
    evidence: Annotated[list[dict], merge_evidence]
    coverage: float

    expansion_proposal: list[dict] | None
    approved_ids: list[str] | None
    ingest_rounds: int

    draft: str
    critique: dict[str, Any]
    revisions: int
    answer: str

    trace: Annotated[list[dict], operator.add]


def new_state(question: str, mode: str = "graph") -> ResearchState:
    return {
        "question": question,
        "mode": mode,
        "plan": [],
        "seeds": [],
        "seed_scores": [],
        "subgraph": {"nodes": [], "edges": []},
        "evidence": [],
        "coverage": 0.0,
        "expansion_proposal": None,
        "approved_ids": None,
        "ingest_rounds": 0,
        "draft": "",
        "critique": {},
        "revisions": 0,
        "answer": "",
        "trace": [],
    }


def trace_event(step: str, detail: str, **extra: Any) -> dict:
    """One line in the timeline the UI streams as the answer is assembled."""
    return {"step": step, "detail": detail, **extra}

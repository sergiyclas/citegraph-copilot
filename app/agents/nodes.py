"""Nodes of the research graph.

Only three of these call a model. ``assess_coverage`` is deliberately arithmetic:
asking a model whether it has enough evidence invites it to say yes, and the
decision gates real spending.

Retrieval, expansion and verification are delegated to the A2A agents; the nodes
here are the orchestration around them.
"""

import json
import logging
import re

from langgraph.types import interrupt

from app.agents.a2a_client import AgentUnavailable, call_skill
from app.agents.state import ResearchState, trace_event
from config import COVERAGE_THRESHOLD, has_llm_key

# Cosine bounds, measured against this corpus rather than guessed. Sampling
# on-topic questions gave 0.76 to 0.87; off-topic ones gave 0.58 to 0.71. The two
# bands nearly touch, which is why the score is stretched across the gap instead
# of used raw.
RELEVANCE_FLOOR = 0.66
RELEVANCE_CEILING = 0.80

logger = logging.getLogger(__name__)

PLAN_PROMPT = """Break this research question into at most three sub-questions that a
citation graph of machine-learning papers could answer.

Return JSON only: {{"sub_questions": ["..."], "topics": ["..."]}}

"topics" holds the two or three technical terms most worth searching for.

Question: {question}"""

SYNTHESIS_PROMPT = """Answer the question using only the papers listed as evidence.

Cite with bracketed numbers matching the evidence order: [1], [2]. Every factual
sentence needs a citation. If the evidence does not settle something, say so
plainly rather than filling the gap.

Where papers disagree, name the disagreement. Three focused paragraphs at most.

Question: {question}

Evidence:
{evidence}"""

REVISION_NOTE = """
A reviewer found these sentences unsupported by the evidence. Rewrite the answer
without them, or restate them as open questions:
{unsupported}"""


def _format_evidence(evidence: list[dict]) -> str:
    lines = []
    for i, item in enumerate(evidence[:20], 1):
        abstract = (item.get("abstract") or "")[:500]
        year = item.get("year", "")
        lines.append(f"[{i}] ({item.get('arxiv_id')}, {year}) {item.get('title')}\n{abstract}")
    return "\n\n".join(lines)


async def plan(state: ResearchState) -> dict:
    """Split the question, or pass it through untouched without a key."""
    question = state["question"]

    if not has_llm_key():
        return {
            "plan": [question],
            "trace": [trace_event("plan", "Graph-only mode: using the question as asked.")],
        }

    from app.llm.providers import get_chat_model

    response = get_chat_model(temperature=0.0).invoke(PLAN_PROMPT.format(question=question))
    content = response.content if isinstance(response.content, str) else str(response.content)

    sub_questions, topics = [question], []
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            sub_questions = [str(q) for q in (data.get("sub_questions") or [])][:3] or [question]
            topics = [str(t) for t in (data.get("topics") or [])][:3]
        except json.JSONDecodeError:
            logger.warning("Planner returned unparsable JSON; using the question as asked")

    return {
        "plan": sub_questions,
        "trace": [trace_event("plan", f"Split into {len(sub_questions)} sub-questions", topics=topics)],
    }


async def retrieve_graph(state: ResearchState) -> dict:
    """Ask the analyst for the evidence subgraph."""
    question = state["question"]
    try:
        result = await call_skill(
            "graph-analyst", "evidence_subgraph", {"question": question, "k": 5, "hops": 2}
        )
    except AgentUnavailable as exc:
        return {"trace": [trace_event("retrieve", f"Graph analyst unavailable: {exc}", error=True)]}

    evidence = result.get("evidence") or []
    nodes = [
        {
            "arxiv_id": e.get("arxiv_id"),
            "title": e.get("title"),
            "year": e.get("year"),
            "citation_count": e.get("citation_count", 0),
            "hops_from_seed": e.get("hops_from_seed", 0),
            "methods": e.get("methods") or [],
            "is_seed": e.get("arxiv_id") in (result.get("seeds") or []),
        }
        for e in evidence
        if e.get("arxiv_id")
    ]

    return {
        "seeds": result.get("seeds") or [],
        "seed_scores": result.get("seed_scores") or [],
        "evidence": evidence,
        "subgraph": {"nodes": nodes, "edges": result.get("edges") or []},
        "trace": [
            trace_event(
                "retrieve",
                f"{len(evidence)} papers, {len(result.get('edges') or [])} citation edges",
                retrieval=result.get("retrieval"),
            )
        ],
    }


def assess_coverage(state: ResearchState) -> dict:
    """Score how well the evidence covers the question. No model involved.

    Asking a model whether it has enough evidence invites it to say yes, and this
    decision gates real spending, so it is arithmetic.

    Relevance is the first factor and it gates the rest. A vector search always
    returns k rows, so structure alone cannot tell "the corpus is about this"
    from "these are merely the nearest of whatever happens to be in here" - an
    unrelated question would otherwise score a confident 1.0 off a dense but
    irrelevant neighbourhood.

    The remaining three describe the subgraph: how much evidence there is, how
    connected it is (isolated papers cannot answer a "how do these relate"
    question), and how much sits beyond the seeds, which is what separates a real
    traversal from a dressed-up similarity search.
    """
    evidence = state.get("evidence") or []
    subgraph = state.get("subgraph") or {}
    edges = subgraph.get("edges") or []
    scores = state.get("seed_scores") or []

    if not evidence:
        return {
            "coverage": 0.0,
            "trace": [trace_event("coverage", "No evidence retrieved", coverage=0.0)],
        }

    volume = min(len(evidence) / 12, 1.0)
    connectivity = min(len(edges) / max(len(evidence), 1) / 1.5, 1.0)
    beyond_seeds = sum(1 for e in evidence if (e.get("hops_from_seed") or 0) > 0)
    depth = min(beyond_seeds / max(len(evidence) * 0.5, 1), 1.0)
    structure = round(0.4 * volume + 0.3 * connectivity + 0.3 * depth, 3)

    if scores:
        # Cosine similarity on these embeddings sits around 0.75 for a genuinely
        # on-topic hit and around 0.60 for an unrelated one, so the usable band is
        # narrow and gets stretched to make the difference decisive.
        best = max(scores)
        relevance = max(0.0, min((best - RELEVANCE_FLOOR) / (RELEVANCE_CEILING - RELEVANCE_FLOOR), 1.0))
        coverage = round(structure * relevance, 3)
    else:
        relevance = None
        coverage = structure

    verdict = "sufficient" if coverage >= COVERAGE_THRESHOLD else "thin"
    detail = f"Coverage {coverage:.2f} ({verdict})"
    if relevance is not None and relevance < 0.5:
        detail += " - the closest papers are only loosely related"

    return {
        "coverage": coverage,
        "trace": [
            trace_event(
                "coverage",
                detail,
                coverage=coverage,
                structure=structure,
                relevance=round(relevance, 2) if relevance is not None else None,
                best_score=round(max(scores), 3) if scores else None,
            )
        ],
    }


async def propose_expansion(state: ResearchState) -> dict:
    """Ask the scout what is missing. Writes nothing."""
    try:
        result = await call_skill(
            "literature-scout",
            "expand_coverage",
            {"seed_ids": state.get("seeds") or [], "topic": state["question"], "budget_papers": 12},
        )
    except AgentUnavailable as exc:
        return {
            "expansion_proposal": None,
            "trace": [trace_event("expand", f"Scout unavailable: {exc}", error=True)],
        }

    proposal = result.get("proposal") or []
    return {
        "expansion_proposal": proposal,
        "trace": [
            trace_event(
                "expand",
                f"Scout proposes {len(proposal)} papers (~{result.get('estimated_tokens', 0)} tokens)",
                state=result.get("_state"),
            )
        ],
    }


def human_review(state: ResearchState) -> dict:
    """Stop and ask before spending budget and mutating the shared graph.

    One interrupt, gating three things at once: what enters the corpus everyone's
    later questions will see, the tokens spent embedding it, and whether the
    papers are actually relevant. A person can uncheck the ones that are not.
    """
    proposal = state.get("expansion_proposal") or []
    if not proposal:
        return {
            "approved_ids": [],
            "trace": [trace_event("review", "Nothing to approve; answering with what we have")],
        }

    decision = interrupt({
        "kind": "approve_ingest",
        "question": state["question"],
        "coverage": state.get("coverage", 0.0),
        "papers": [
            {
                "arxiv_id": p.get("arxiv_id"),
                "title": p.get("title"),
                "year": p.get("year"),
                "relevance": p.get("relevance"),
                "cited_by_seed": p.get("cited_by_seed"),
            }
            for p in proposal
        ],
        "estimated_tokens": len(proposal) * 280,
    })

    if isinstance(decision, dict):
        verdict = decision.get("decision", "reject")
        approved = decision.get("approved_ids")
    else:
        verdict, approved = ("approve" if decision else "reject"), None

    if verdict != "approve":
        return {
            "approved_ids": [],
            "trace": [trace_event("review", "Rejected; answering with the current corpus")],
        }

    if approved is None:
        approved = [p["arxiv_id"] for p in proposal if p.get("arxiv_id")]

    return {
        "approved_ids": approved,
        "trace": [trace_event("review", f"Approved {len(approved)} of {len(proposal)} papers")],
    }


async def ingest(state: ResearchState) -> dict:
    """Hand the approved papers to the only agent allowed to write."""
    approved = state.get("approved_ids") or []
    proposal = state.get("expansion_proposal") or []
    papers = [p for p in proposal if p.get("arxiv_id") in set(approved)]

    try:
        result = await call_skill(
            "graph-analyst", "ingest_papers", {"papers": papers, "approved_ids": approved}
        )
    except AgentUnavailable as exc:
        return {
            "ingest_rounds": state.get("ingest_rounds", 0) + 1,
            "trace": [trace_event("ingest", f"Ingest failed: {exc}", error=True)],
        }

    return {
        "ingest_rounds": state.get("ingest_rounds", 0) + 1,
        "expansion_proposal": None,
        "approved_ids": None,
        "trace": [trace_event("ingest", f"Added {result.get('added', 0)} papers to the graph")],
    }


async def synthesize(state: ResearchState) -> dict:
    """Write the answer from the evidence, citing it inline."""
    evidence = state.get("evidence") or []
    if not evidence:
        return {
            "draft": "The graph holds nothing relevant to this question.",
            "answer": "The graph holds nothing relevant to this question.",
            "trace": [trace_event("synthesize", "No evidence to write from")],
        }

    if not has_llm_key():
        titles = "\n".join(
            f"[{i}] {e.get('title')} ({e.get('year')})" for i, e in enumerate(evidence[:10], 1)
        )
        text = (
            "Graph-only mode: no language model is configured, so here is the evidence "
            f"the traversal found instead of a written answer.\n\n{titles}"
        )
        return {"draft": text, "answer": text,
                "trace": [trace_event("synthesize", "Graph-only mode: listing evidence")]}

    prompt = SYNTHESIS_PROMPT.format(question=state["question"], evidence=_format_evidence(evidence))

    critique = state.get("critique") or {}
    unsupported = critique.get("unsupported") or []
    if unsupported:
        prompt += REVISION_NOTE.format(unsupported="\n".join(f"- {s}" for s in unsupported))

    from app.llm.providers import get_chat_model

    response = get_chat_model(temperature=0.2).invoke(prompt)
    draft = response.content if isinstance(response.content, str) else str(response.content)

    revisions = state.get("revisions", 0) + (1 if unsupported else 0)
    detail = "Rewrote the answer without the unsupported claims" if unsupported else "Drafted the answer"

    return {
        "draft": draft,
        "answer": draft,
        "revisions": revisions,
        "trace": [trace_event("synthesize", detail, revision=revisions)],
    }


async def verify(state: ResearchState) -> dict:
    """Send the draft to an independent critic."""
    draft = state.get("draft") or ""
    if not draft:
        return {"critique": {}, "trace": [trace_event("verify", "Nothing to verify")]}

    try:
        result = await call_skill(
            "critic", "verify_claims", {"draft": draft, "evidence": state.get("evidence") or []}
        )
    except AgentUnavailable as exc:
        return {"critique": {}, "trace": [trace_event("verify", f"Critic unavailable: {exc}", error=True)]}

    if result.get("skipped"):
        return {"critique": {}, "trace": [trace_event("verify", result["skipped"])]}

    unsupported = result.get("unsupported_count", 0)
    return {
        "critique": result,
        "trace": [
            trace_event(
                "verify",
                f"{unsupported} unsupported claim(s) of {len(result.get('verdicts') or [])} sentences",
                unsupported=unsupported,
            )
        ],
    }

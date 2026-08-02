"""Research endpoints.

A run either finishes or parks at the approval gate. Both are normal outcomes, so
both come back as 200 with a ``status`` field rather than an error: the browser
decides whether to render an answer or an approval card.
"""

import logging
import uuid

from fastapi import APIRouter, HTTPException
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agents.graph_build import get_graph
from app.agents.state import new_state

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/research", tags=["research"])


class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: str = "graph"


class ResumeRequest(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    approved_ids: list[str] | None = None


def _shape(thread_id: str, state: dict) -> dict:
    """One response shape for both a finished run and a paused one."""
    interrupts = state.get("__interrupt__") or []
    if interrupts:
        return {
            "thread_id": thread_id,
            "status": "input_required",
            "pending": interrupts[0].value,
            "trace": state.get("trace") or [],
            "subgraph": state.get("subgraph") or {"nodes": [], "edges": []},
            "coverage": state.get("coverage", 0.0),
        }

    return {
        "thread_id": thread_id,
        "status": "completed",
        "question": state.get("question", ""),
        "answer": state.get("answer", ""),
        "evidence": state.get("evidence") or [],
        "subgraph": state.get("subgraph") or {"nodes": [], "edges": []},
        "critique": state.get("critique") or {},
        "coverage": state.get("coverage", 0.0),
        "trace": state.get("trace") or [],
    }


@router.post("")
async def start_research(request: ResearchRequest) -> dict:
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        state = await get_graph().ainvoke(new_state(request.question, request.mode), config)
    except Exception as exc:
        logger.exception("Research run failed")
        raise HTTPException(status_code=500, detail=f"The research run failed: {exc}") from exc

    return _shape(thread_id, state)


@router.post("/{thread_id}/resume")
async def resume_research(thread_id: str, request: ResumeRequest) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    graph = get_graph()

    # aget_state, not get_state: the async checkpointer rejects synchronous
    # reads from the event loop thread.
    snapshot = await graph.aget_state(config)
    if not snapshot.next:
        raise HTTPException(
            status_code=409,
            detail="This thread is not waiting for a decision. It has already finished.",
        )

    try:
        state = await graph.ainvoke(
            Command(resume={"decision": request.decision, "approved_ids": request.approved_ids}),
            config,
        )
    except Exception as exc:
        logger.exception("Resuming %s failed", thread_id)
        raise HTTPException(status_code=500, detail=f"Could not resume: {exc}") from exc

    return _shape(thread_id, state)


@router.get("/{thread_id}")
async def get_research(thread_id: str) -> dict:
    """Current state of a thread, so a reloaded page finds its approval card."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = await get_graph().aget_state(config)

    if not snapshot.created_at:
        raise HTTPException(status_code=404, detail=f"No research thread {thread_id}.")

    values = dict(snapshot.values)
    if snapshot.next and snapshot.tasks:
        pending = [t for t in snapshot.tasks if getattr(t, "interrupts", None)]
        if pending:
            values["__interrupt__"] = list(pending[0].interrupts)

    return _shape(thread_id, values)

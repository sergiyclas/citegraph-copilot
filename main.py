"""Composition root: FastAPI app, research graph and the static UI."""

import logging

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agents.a2a_client import AGENT_URLS
from app.routes.graph_view import router as graph_router
from app.routes.research import router as research_router
from config import API_PORT, HOST, STATIC_DIR, has_llm_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="citegraph-copilot",
    description="GraphRAG research assistant over the arXiv citation graph.",
    version="0.1.0",
)

app.include_router(research_router)
app.include_router(graph_router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index():
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return {"service": "citegraph-copilot", "docs": "/docs"}
    return FileResponse(page)


@app.get("/health")
async def health() -> dict:
    """Aggregates downstream availability, so compose reports the whole stack.

    Degraded rather than unhealthy when an agent is missing: the graph endpoints
    keep working, and saying so is more useful than a flat failure.
    """
    agents = {}
    async with httpx.AsyncClient(timeout=3) as client:
        for name, url in AGENT_URLS.items():
            try:
                response = await client.get(f"{url}/.well-known/agent-card.json")
                agents[name] = "up" if response.status_code == 200 else f"http {response.status_code}"
            except httpx.HTTPError:
                agents[name] = "down"

    return {
        "status": "ok" if all(v == "up" for v in agents.values()) else "degraded",
        "mode": "full" if has_llm_key() else "graph-only",
        "agents": agents,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=API_PORT)

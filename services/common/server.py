"""FastAPI app factory for an A2A agent.

Every agent serves the same three things: its card at the well-known URL, the
JSON-RPC endpoint peers post tasks to, and a health endpoint compose can poll.
"""

import logging

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCard
from fastapi import FastAPI

from services.common.executor_base import SkillExecutor, SkillHandler

logger = logging.getLogger(__name__)

RPC_URL = "/a2a"


def build_app(card: AgentCard, skills: dict[str, SkillHandler]) -> FastAPI:
    executor = SkillExecutor(card.name, skills)
    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )

    app = FastAPI(title=card.name, description=card.description)
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, RPC_URL),
    )

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "agent": card.name, "skills": sorted(skills)}

    return app


def run(app: FastAPI, port: int) -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("%s on :%d", app.title, port)
    uvicorn.run(app, host="0.0.0.0", port=port)

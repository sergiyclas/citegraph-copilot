"""Client for talking to the A2A agents.

Cards are fetched once and cached: discovery is the handshake, not something to
repeat per call. Every skill invocation goes out as JSON in a single message and
comes back as the artifact the agent produced.

Failures are translated into a value, never an exception that reaches the UI. An
agent being slow or down is an expected state of a distributed system, and the
orchestrator has to be able to carry on and say so.
"""

import asyncio
import json
import logging
import uuid
from typing import Any

import httpx
from a2a.utils import constants

from config import CRITIC_URL, GRAPH_ANALYST_URL, LITERATURE_SCOUT_URL

logger = logging.getLogger(__name__)

# A request without this header is read as protocol 0.3 and rejected outright.
# Taken from the SDK rather than hard-coded so an upgrade cannot silently
# desynchronise the client from the handler.
VERSION_HEADERS = {constants.VERSION_HEADER: constants.PROTOCOL_VERSION_1_0}

AGENT_URLS = {
    "graph-analyst": GRAPH_ANALYST_URL,
    "literature-scout": LITERATURE_SCOUT_URL,
    "critic": CRITIC_URL,
}

DEFAULT_TIMEOUT = 120.0
_card_cache: dict[str, dict] = {}


class AgentUnavailable(RuntimeError):
    """The agent could not be reached, or refused the task."""


async def fetch_card(agent: str, timeout: float = 10.0) -> dict:
    """Agent Card, cached after the first successful fetch."""
    if agent in _card_cache:
        return _card_cache[agent]

    url = AGENT_URLS[agent]
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(f"{url}/.well-known/agent-card.json")
        response.raise_for_status()
        card = response.json()

    _card_cache[agent] = card
    return card


def _task(payload: dict) -> dict:
    """Unwrap the task from a JSON-RPC response.

    A completed call arrives as {"result": {"task": {...}}}; a bare task or a
    message-only reply are also accepted so the client survives either shape.
    """
    result = payload.get("result") or payload
    return result.get("task") or result


def _extract_artifact(payload: dict) -> dict | None:
    """Pull the JSON artifact out of a task response.

    Field names arrive in either camelCase or snake_case depending on how the
    server serialised the proto, so both are accepted.
    """
    task = _task(payload)
    for key in ("artifacts", "artifact"):
        artifacts = task.get(key)
        if not artifacts:
            continue
        if isinstance(artifacts, dict):
            artifacts = [artifacts]
        for artifact in artifacts:
            for part in artifact.get("parts") or []:
                text = part.get("text")
                if not text:
                    continue
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"text": text}
    return None


def _task_state(payload: dict) -> str:
    status = _task(payload).get("status") or {}
    return str(status.get("state") or "")


async def call_skill(
    agent: str,
    skill: str,
    arguments: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    """Run one skill on one agent and return its artifact.

    The returned dict carries ``_state`` so the caller can tell a completed task
    from one parked in input-required, which is how the scout signals that it is
    waiting on a human.
    """
    url = AGENT_URLS.get(agent)
    if url is None:
        raise AgentUnavailable(f"Unknown agent {agent!r}. Known: {sorted(AGENT_URLS)}.")

    body = {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": "SendMessage",
        "params": {
            "message": {
                "message_id": str(uuid.uuid4()),
                "role": "ROLE_USER",
                "parts": [{"text": json.dumps({"skill": skill, "arguments": arguments or {}})}],
            }
        },
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(f"{url}/a2a", json=body, headers=VERSION_HEADERS)
    except httpx.TimeoutException as exc:
        raise AgentUnavailable(f"{agent} did not answer within {timeout:.0f}s.") from exc
    except httpx.HTTPError as exc:
        raise AgentUnavailable(f"{agent} is unreachable: {exc}") from exc

    if response.status_code >= 500:
        raise AgentUnavailable(f"{agent} returned HTTP {response.status_code}.")

    payload = response.json()
    if "error" in payload:
        error = payload["error"]
        raise AgentUnavailable(f"{agent}.{skill} refused the task: {error.get('message')}")

    artifact = _extract_artifact(payload) or {}
    artifact["_state"] = _task_state(payload)
    return artifact


async def gather_skills(calls: list[tuple[str, str, dict]], timeout: float = DEFAULT_TIMEOUT) -> list[dict]:
    """Run several skills concurrently, returning an error dict per failure."""
    async def one(agent: str, skill: str, arguments: dict) -> dict:
        try:
            return await call_skill(agent, skill, arguments, timeout)
        except AgentUnavailable as exc:
            logger.warning("%s.%s unavailable: %s", agent, skill, exc)
            return {"error": str(exc), "agent": agent, "skill": skill}

    return await asyncio.gather(*(one(a, s, args) for a, s, args in calls))

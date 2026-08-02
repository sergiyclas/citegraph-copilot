"""The orchestrator's side of the A2A conversation.

Driven against a mock transport rather than live agents, so the suite stays
offline. What is asserted is the part that bit during development: the response
is nested under result.task, the protocol version travels in a header, and a
peer being down has to surface as a message rather than a traceback.
"""

import json

import httpx
import pytest
from a2a.utils import constants

from app.agents import a2a_client
from app.agents.a2a_client import (
    AgentUnavailable,
    call_skill,
    fetch_card,
    gather_skills,
)


def _task_response(artifact: dict, state: str = "TASK_STATE_COMPLETED") -> dict:
    return {
        "jsonrpc": "2.0",
        "id": "1",
        "result": {
            "task": {
                "id": "t1",
                "contextId": "c1",
                "status": {"state": state},
                "artifacts": [
                    {"artifactId": "a1", "name": "skill", "parts": [{"text": json.dumps(artifact)}]}
                ],
            }
        },
    }


def _mock(handler):
    return httpx.MockTransport(handler)


@pytest.fixture(autouse=True)
def clear_card_cache():
    a2a_client._card_cache.clear()
    yield
    a2a_client._card_cache.clear()


@pytest.fixture
def patched_client(monkeypatch):
    """Route every AsyncClient through a supplied handler."""
    def install(handler):
        original = httpx.AsyncClient

        def factory(*args, **kwargs):
            kwargs["transport"] = _mock(handler)
            return original(*args, **kwargs)

        monkeypatch.setattr(a2a_client.httpx, "AsyncClient", factory)

    return install


async def test_artifact_is_read_from_the_nested_task(patched_client):
    """A completed call arrives as result.task, not result."""
    patched_client(lambda request: httpx.Response(200, json=_task_response({"answer": 42})))

    result = await call_skill("critic", "verify_claims", {"draft": "x"})

    assert result["answer"] == 42
    assert result["_state"] == "TASK_STATE_COMPLETED"


async def test_protocol_version_travels_in_a_header(patched_client):
    """Without the header the handler reads the request as 0.3 and rejects it."""
    seen = {}

    def handler(request):
        seen["header"] = request.headers.get(constants.VERSION_HEADER)
        return httpx.Response(200, json=_task_response({}))

    patched_client(handler)
    await call_skill("critic", "verify_claims", {})

    assert seen["header"] == constants.PROTOCOL_VERSION_1_0


async def test_skill_and_arguments_are_sent_as_one_json_message(patched_client):
    sent = {}

    def handler(request):
        body = json.loads(request.content)
        sent.update(json.loads(body["params"]["message"]["parts"][0]["text"]))
        return httpx.Response(200, json=_task_response({}))

    patched_client(handler)
    await call_skill("graph-analyst", "compare_methods", {"method_a": "LoRA", "method_b": "DoRA"})

    assert sent["skill"] == "compare_methods"
    assert sent["arguments"] == {"method_a": "LoRA", "method_b": "DoRA"}


async def test_input_required_is_reported_not_swallowed(patched_client):
    """The scout parks here waiting for a human; the caller must be able to tell."""
    patched_client(
        lambda request: httpx.Response(
            200, json=_task_response({"proposal": [1, 2]}, state="TASK_STATE_INPUT_REQUIRED")
        )
    )

    result = await call_skill("literature-scout", "expand_coverage", {"topic": "x"})

    assert result["_state"] == "TASK_STATE_INPUT_REQUIRED"
    assert result["proposal"] == [1, 2]


async def test_rpc_error_becomes_a_readable_failure(patched_client):
    patched_client(
        lambda request: httpx.Response(
            200, json={"jsonrpc": "2.0", "id": "1", "error": {"code": -32601, "message": "Method not found"}}
        )
    )

    with pytest.raises(AgentUnavailable, match="Method not found"):
        await call_skill("critic", "verify_claims", {})


async def test_server_error_is_reported_with_the_status(patched_client):
    patched_client(lambda request: httpx.Response(503, text="down"))

    with pytest.raises(AgentUnavailable, match="503"):
        await call_skill("critic", "verify_claims", {})


async def test_timeout_names_the_agent(patched_client):
    def handler(request):
        raise httpx.TimeoutException("too slow", request=request)

    patched_client(handler)

    with pytest.raises(AgentUnavailable, match="critic did not answer"):
        await call_skill("critic", "verify_claims", {}, timeout=5)


async def test_unknown_agent_is_rejected_before_any_request():
    with pytest.raises(AgentUnavailable, match="Unknown agent"):
        await call_skill("nope", "skill", {})


async def test_cards_are_fetched_once(patched_client):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json={"name": "critic", "skills": []})

    patched_client(handler)

    await fetch_card("critic")
    await fetch_card("critic")

    assert calls["n"] == 1


async def test_gather_returns_an_error_entry_instead_of_raising(patched_client):
    """One agent being down must not take the whole answer with it."""
    def handler(request):
        if "9103" in str(request.url):
            return httpx.Response(503, text="down")
        return httpx.Response(200, json=_task_response({"ok": True}))

    patched_client(handler)

    results = await gather_skills(
        [("graph-analyst", "evidence_subgraph", {}), ("critic", "verify_claims", {})]
    )

    assert results[0]["ok"] is True
    assert "error" in results[1]
    assert results[1]["agent"] == "critic"

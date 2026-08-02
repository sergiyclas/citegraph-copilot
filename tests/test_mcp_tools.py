"""MCP tools, exercised in-process against a fake graph.

No database and no API key: the tools are wired to a Repository, and the tests
swap in a fake one. What is asserted here is the contract an external client sees
- the tool names, their schemas, and the shape of what comes back.
"""

import json

import pytest
from fastmcp import Client

from app.mcp import server
from app.mcp.guards import CypherNotAllowed

EXPECTED_TOOLS = {
    "search_papers",
    "get_paper",
    "citation_neighborhood",
    "shortest_citation_path",
    "compare_methods",
    "run_cypher",
}

PAPER = {
    "arxiv_id": "2205.14135",
    "title": "FlashAttention",
    "year": 2022,
    "citation_count": 12,
    "category": "cs.LG",
    "abstract": "IO-aware exact attention.",
    "authors": ["Tri Dao"],
    "methods": ["FlashAttention"],
}


class FakeRepository:
    """In-memory stand-in. Records calls so argument passing can be asserted."""

    def __init__(self):
        self.calls: list[tuple] = []

    def paper(self, arxiv_id):
        self.calls.append(("paper", arxiv_id))
        return PAPER if arxiv_id == PAPER["arxiv_id"] else None

    def search(self, query, top_k, year_from, category):
        self.calls.append(("search", query, top_k, year_from, category))
        return [PAPER][:top_k]

    def neighborhood(self, arxiv_id, hops, direction, limit):
        self.calls.append(("neighborhood", arxiv_id, hops, direction, limit))
        if direction not in {"cites", "cited_by", "both"}:
            raise ValueError(f"Unsupported direction: {direction!r}")
        return {
            "seed": {"arxiv_id": arxiv_id, "title": "FlashAttention"},
            "nodes": [{"arxiv_id": "2307.08691", "title": "FlashAttention-2"}],
            "edges": [{"source": "2307.08691", "target": arxiv_id}],
        }

    def shortest_path(self, from_id, to_id, max_hops):
        self.calls.append(("shortest_path", from_id, to_id, max_hops))
        if from_id == to_id:
            return None
        return {"chain": [{"arxiv_id": from_id}, {"arxiv_id": to_id}], "hops": 1}

    def methods(self, method_a, method_b):
        self.calls.append(("methods", method_a, method_b))
        if method_a == "unknown" or method_b == "unknown":
            return None
        return {"both": [], "only_a": [PAPER], "only_b": [], "method_a": method_a, "method_b": method_b}

    def stats(self):
        self.calls.append(("stats",))
        return {"papers": 800, "citations": 2456, "methods": 129, "authors": 4326}

    def raw_cypher(self, query, params):
        self.calls.append(("raw_cypher", query, params))
        from app.mcp.guards import assert_read_only

        assert_read_only(query)
        return [{"n": 1}]


@pytest.fixture
def repo():
    fake = FakeRepository()
    server.set_repository(fake)
    yield fake
    server.set_repository(server.Neo4jRepository())


@pytest.fixture
def client():
    return Client(server.mcp)


def _payload(result):
    """Unwrap a tool result into plain Python."""
    if getattr(result, "data", None) is not None:
        return result.data
    text = result.content[0].text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


async def test_exposes_exactly_the_documented_tools(client):
    async with client:
        names = {tool.name for tool in await client.list_tools()}
    assert names == EXPECTED_TOOLS


async def test_every_tool_has_a_described_schema(client):
    """An external client picks tools by their description and schema alone."""
    async with client:
        tools = await client.list_tools()

    for tool in tools:
        assert tool.description, f"{tool.name} has no description"
        assert tool.inputSchema.get("properties"), f"{tool.name} exposes no arguments"


async def test_ingest_is_not_exposed_over_mcp(client):
    """Mutating the shared graph is an A2A task, not a tool call."""
    async with client:
        names = {tool.name for tool in await client.list_tools()}
    assert not any("ingest" in name for name in names)


async def test_get_paper_returns_the_record(client, repo):
    async with client:
        result = await client.call_tool("get_paper", {"arxiv_id": "2205.14135"})
    assert _payload(result)["title"] == "FlashAttention"


async def test_get_paper_reports_a_missing_paper_without_raising(client, repo):
    async with client:
        result = await client.call_tool("get_paper", {"arxiv_id": "0000.00000"})
    assert "error" in _payload(result)


async def test_search_passes_filters_through(client, repo):
    async with client:
        await client.call_tool(
            "search_papers", {"query": "attention", "top_k": 3, "year_from": 2024, "category": "cs.CL"}
        )
    assert ("search", "attention", 3, 2024, "cs.CL") in repo.calls


async def test_search_caps_top_k(client, repo):
    """A tool call must not be able to pull the whole corpus."""
    async with client:
        await client.call_tool("search_papers", {"query": "x", "top_k": 10_000})
    assert repo.calls[-1][2] <= 25


async def test_neighborhood_returns_nodes_and_edges(client, repo):
    async with client:
        result = await client.call_tool("citation_neighborhood", {"arxiv_id": "2205.14135"})
    payload = _payload(result)
    assert payload["nodes"] and payload["edges"]


async def test_bad_direction_becomes_a_message_not_a_traceback(client, repo):
    async with client:
        result = await client.call_tool(
            "citation_neighborhood", {"arxiv_id": "2205.14135", "direction": "sideways"}
        )
    assert "error" in _payload(result)


async def test_shortest_path_explains_when_there_is_none(client, repo):
    async with client:
        result = await client.call_tool(
            "shortest_citation_path", {"from_id": "same", "to_id": "same"}
        )
    assert _payload(result)["error"]


async def test_compare_methods_reports_unknown_method(client, repo):
    async with client:
        result = await client.call_tool(
            "compare_methods", {"method_a": "LoRA", "method_b": "unknown"}
        )
    assert "error" in _payload(result)


async def test_run_cypher_rejects_writes_through_the_tool(client, repo):
    async with client:
        result = await client.call_tool("run_cypher", {"query": "MATCH (n) DETACH DELETE n"})
    payload = _payload(result)
    assert "error" in (payload[0] if isinstance(payload, list) else payload)


async def test_run_cypher_allows_reads(client, repo):
    async with client:
        result = await client.call_tool("run_cypher", {"query": "MATCH (n) RETURN count(n) AS n"})
    payload = _payload(result)
    assert payload == [{"n": 1}]


def test_repository_enforces_the_guard_before_touching_the_database():
    """The guard must run in the repository, not only in the tool wrapper."""
    from app.mcp.repository import Neo4jRepository

    with pytest.raises(CypherNotAllowed):
        Neo4jRepository().raw_cypher("CREATE (:Paper)", None)


async def test_health_reports_the_graph_size(repo):
    """Compose polls this; it must fail when the graph is unreachable, not only
    when the process is dead."""
    from starlette.testclient import TestClient

    app = server.mcp.http_app()
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["papers"] == 800


async def test_health_is_unhealthy_when_the_graph_is_down(repo, monkeypatch):
    def explode():
        raise RuntimeError("bolt connection refused")

    monkeypatch.setattr(repo, "stats", explode)

    from starlette.testclient import TestClient

    app = server.mcp.http_app()
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503

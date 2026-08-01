"""Agent Cards are the A2A handshake, so they are worth asserting in CI.

a2a-sdk 1.x moved AgentCard from a pydantic model to a protobuf message and
replaced the flat ``url`` field with ``supported_interfaces``. The dependency is
pinned exactly for that reason; these tests are what turns a silent SDK upgrade
into a red build instead of agents that cannot find each other at runtime.
"""

import pytest
from google.protobuf.json_format import MessageToDict

from services.common.card import PROTOCOL_VERSION, build_card, skill


def _all_cards():
    from services.critic.card import card as critic_card
    from services.graph_analyst.card import card as analyst_card
    from services.literature_scout.card import card as scout_card

    return {
        "graph-analyst": analyst_card(),
        "literature-scout": scout_card(),
        "critic": critic_card(),
    }


@pytest.mark.parametrize("name", ["graph-analyst", "literature-scout", "critic"])
def test_card_builds_and_names_itself(name):
    card = _all_cards()[name]
    assert card.name == name
    assert card.description


@pytest.mark.parametrize("name", ["graph-analyst", "literature-scout", "critic"])
def test_card_advertises_a_reachable_interface(name):
    """Without supported_interfaces a client has nowhere to send the task."""
    card = _all_cards()[name]
    assert len(card.supported_interfaces) >= 1

    interface = card.supported_interfaces[0]
    assert interface.url.startswith("http")
    assert interface.protocol_version == PROTOCOL_VERSION


@pytest.mark.parametrize("name", ["graph-analyst", "literature-scout", "critic"])
def test_skill_ids_are_unique_and_documented(name):
    card = _all_cards()[name]
    ids = [s.id for s in card.skills]

    assert ids, f"{name} advertises no skills"
    assert len(ids) == len(set(ids)), f"{name} has duplicate skill ids"
    for s in card.skills:
        assert s.description, f"{name}.{s.id} has no description"
        assert s.tags, f"{name}.{s.id} has no tags"


def test_cards_serialise_to_json():
    """The card is served over HTTP, so it has to survive proto to JSON."""
    for name, card in _all_cards().items():
        payload = MessageToDict(card, preserving_proto_field_name=True)
        assert payload["name"] == name
        assert payload["supported_interfaces"][0]["url"]
        assert payload["skills"]


def test_url_follows_configuration(monkeypatch):
    """Cards must not hard-code localhost, or they break inside compose."""
    from services.graph_analyst import card as analyst

    monkeypatch.setattr(analyst, "GRAPH_ANALYST_URL", "http://graph-analyst:9101")
    assert analyst.card().supported_interfaces[0].url == "http://graph-analyst:9101"


def test_ingest_is_an_a2a_skill_not_an_mcp_tool():
    """Mutating the shared graph has a lifecycle and an approval step."""
    analyst = _all_cards()["graph-analyst"]
    assert any("ingest" in s.id for s in analyst.skills)


def test_builder_rejects_nothing_silently():
    card = build_card("x", "d", "http://localhost:1", [skill("s", "S", "desc", ["t"])])
    assert card.skills[0].input_modes
    assert card.default_output_modes

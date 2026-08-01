"""Agent Card construction.

Cards are built in code rather than written as static JSON so the URL follows the
deployment and the skill list cannot drift from what the executor implements.

The shape here is specific to a2a-sdk 1.x, where AgentCard is a protobuf message
and the endpoint lives in ``supported_interfaces`` rather than a flat ``url``
field as in 0.3. That is why the dependency is pinned exactly and why
tests/test_agent_cards.py builds every card: a silent SDK upgrade breaks the
handshake, and CI should say so.
"""

from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill

PROTOCOL_VERSION = "1.0"
VERSION = "0.1.0"


def skill(
    skill_id: str,
    name: str,
    description: str,
    tags: list[str],
    examples: list[str] | None = None,
) -> AgentSkill:
    return AgentSkill(
        id=skill_id,
        name=name,
        description=description,
        tags=tags,
        examples=examples or [],
        input_modes=["text/plain", "application/json"],
        output_modes=["application/json"],
    )


def build_card(
    name: str,
    description: str,
    url: str,
    skills: list[AgentSkill],
    streaming: bool = False,
) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        version=VERSION,
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding="JSONRPC",
                protocol_version=PROTOCOL_VERSION,
            )
        ],
        capabilities=AgentCapabilities(streaming=streaming, push_notifications=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["application/json"],
        skills=skills,
    )

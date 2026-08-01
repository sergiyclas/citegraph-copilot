"""Agent Card for the critic.

Owns no data at all. It is a separate service for one architectural reason: a
verifier must not see the author's reasoning. As a node inside the same graph
state it would read the draft's own justification and start agreeing with it,
which is exactly the failure a verification step exists to prevent.

Being a separate A2A agent also makes the boundary honest: someone else's
verifier could be dropped in here without touching the orchestrator.
"""

from a2a.types import AgentCard

from config import CRITIC_URL
from services.common.card import build_card, skill

NAME = "critic"
DESCRIPTION = (
    "Checks a draft answer sentence by sentence against the evidence it claims to "
    "rest on, and reports which sentences are supported, partially supported or "
    "unsupported."
)


def card() -> AgentCard:
    return build_card(
        name=NAME,
        description=DESCRIPTION,
        url=CRITIC_URL,
        skills=[
            skill(
                "verify_claims",
                "Verify claims",
                "Given a draft and the papers retrieved as evidence, return a verdict "
                "per sentence with the arXiv ids that support it.",
                tags=["verification", "grounding", "faithfulness"],
                examples=["Check this draft against the retrieved abstracts."],
            ),
        ],
    )

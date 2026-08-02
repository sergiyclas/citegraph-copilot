"""Skills for the critic.

Receives a draft and the evidence it claims to rest on, and returns a verdict per
sentence. It never receives the reasoning that produced the draft, and that
restriction is the whole point: a verifier that can see the author's
justification tends to accept it. Enforcing the boundary at the process edge
makes the omission structural rather than a matter of prompt discipline.

Runs on CRITIC_MODEL when one is set, so the check can come from a different
model than the one being checked.
"""

import json
import logging
import re
from typing import Any

from config import has_llm_key

logger = logging.getLogger(__name__)

VERDICTS = {"supported", "partially", "unsupported"}

PROMPT = """You check whether each sentence of an answer is supported by the evidence.

Evidence (each item is a paper the answer may cite):
{evidence}

Answer to check:
{draft}

For every sentence of the answer, decide:
- "supported": the evidence states this.
- "partially": the evidence points this way but does not establish it.
- "unsupported": the evidence does not back this up, or contradicts it.

Judge only against the evidence above. Do not use anything else you know, and do
not reward confident phrasing. A sentence that merely introduces or connects
other sentences and makes no factual claim is "supported".

Return JSON only:
{{"verdicts": [{{"sentence": "...", "verdict": "...", "arxiv_ids": ["..."], "note": "..."}}]}}"""


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def format_evidence(evidence: list[dict]) -> str:
    lines = []
    for item in evidence[:20]:
        abstract = (item.get("abstract") or "")[:600]
        lines.append(f"[{item.get('arxiv_id')}] {item.get('title')}\n{abstract}")
    return "\n\n".join(lines) if lines else "(no evidence supplied)"


def parse_verdicts(text: str, sentences: list[str]) -> list[dict]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return []

    out = []
    for row in data.get("verdicts") or []:
        verdict = str(row.get("verdict", "")).lower().strip()
        if verdict not in VERDICTS:
            continue
        out.append({
            "sentence": str(row.get("sentence", "")).strip(),
            "verdict": verdict,
            "arxiv_ids": [str(x) for x in (row.get("arxiv_ids") or [])],
            "note": str(row.get("note", "")).strip(),
        })
    return out


async def verify_claims(arguments: dict[str, Any]) -> dict:
    """Check a draft sentence by sentence against the retrieved evidence."""
    draft = arguments.get("draft") or arguments.get("answer") or ""
    evidence = arguments.get("evidence") or []

    if not draft:
        return {"error": "verify_claims needs a 'draft'."}

    sentences = split_sentences(draft)

    if not has_llm_key():
        # Honest degradation: say the check did not run rather than return
        # verdicts nobody produced.
        return {
            "verdicts": [],
            "unsupported_count": 0,
            "skipped": "No LLM key configured, so no verification was performed.",
        }

    from app.llm.providers import get_critic_model

    model = get_critic_model()
    response = model.invoke(PROMPT.format(evidence=format_evidence(evidence), draft=draft))
    content = response.content if isinstance(response.content, str) else str(response.content)

    verdicts = parse_verdicts(content, sentences)
    if not verdicts:
        logger.warning("Critic returned no parsable verdicts")
        return {"verdicts": [], "unsupported_count": 0,
                "skipped": "The critic did not return a usable response."}

    unsupported = [v for v in verdicts if v["verdict"] == "unsupported"]
    return {
        "verdicts": verdicts,
        "unsupported_count": len(unsupported),
        "unsupported": [v["sentence"] for v in unsupported],
        "model": getattr(model, "model_name", None) or getattr(model, "model", "unknown"),
    }


SKILLS = {"verify_claims": verify_claims}

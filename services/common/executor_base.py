"""Shared plumbing for the A2A agents.

Each agent differs only in which skills it offers and what they do, so the task
lifecycle, argument parsing and error reporting live here once.

Agent logic is written against ``SkillHandler`` rather than the SDK's types. The
A2A specification reached 1.0 recently and 1.x already renamed fields relative to
0.3, so keeping the SDK at the edge means a future upgrade touches this file and
the card builder, not every skill.
"""

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Part, Task, TaskState, TaskStatus

logger = logging.getLogger(__name__)

SkillHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class SkillNotFound(ValueError):
    """The caller asked for a skill this agent does not advertise."""


def _text_part(payload: dict[str, Any]) -> Part:
    return Part(text=json.dumps(payload, ensure_ascii=False, default=str))


def parse_request(raw: str, metadata: dict[str, Any] | None = None) -> tuple[str, dict]:
    """Pull the skill name and arguments out of an incoming message.

    Two accepted shapes, because both callers are real: our orchestrator sends
    JSON, while a human poking at the agent with curl sends a bare skill name.
    """
    metadata = metadata or {}
    skill = metadata.get("skill")
    arguments: dict[str, Any] = dict(metadata.get("arguments") or {})

    text = (raw or "").strip()
    if text:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            arguments.setdefault("question", text)
        else:
            if isinstance(payload, dict):
                skill = payload.get("skill", skill)
                arguments.update(payload.get("arguments") or {})
                # Allow a flat body: {"skill": "...", "question": "..."}
                for key, value in payload.items():
                    if key not in {"skill", "arguments"}:
                        arguments.setdefault(key, value)
            else:
                arguments.setdefault("question", payload)

    if not skill:
        raise SkillNotFound(
            "No skill requested. Send {\"skill\": \"<id>\", \"arguments\": {...}} "
            "or set the skill in message metadata."
        )
    return skill, arguments


class SkillExecutor(AgentExecutor):
    """Routes an incoming task to one of the agent's skills.

    A skill returning ``{"_requires_input": ...}`` parks the task in
    input-required instead of completing it. That state is the reason the scout
    is an A2A agent rather than a tool: a proposal waiting on a human is a task
    with a lifecycle, and the tool protocol has no way to express one.
    """

    def __init__(self, name: str, skills: dict[str, SkillHandler]):
        self.name = name
        self.skills = skills

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        # The Task itself has to reach the queue before any status update, or the
        # server rejects the first event with "should enqueue Task before ...".
        if context.current_task is None:
            await event_queue.enqueue_event(
                Task(
                    id=context.task_id,
                    context_id=context.context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                )
            )
        else:
            await updater.submit()

        try:
            skill, arguments = parse_request(context.get_user_input(), context.metadata)
        except SkillNotFound as exc:
            await self._fail(updater, str(exc))
            return

        handler = self.skills.get(skill)
        if handler is None:
            await self._fail(
                updater,
                f"{self.name} has no skill {skill!r}. Available: {sorted(self.skills)}.",
            )
            return

        await updater.start_work()
        logger.info("%s executing %s", self.name, skill)

        try:
            result = await handler(arguments)
        except Exception as exc:
            logger.exception("%s failed while running %s", self.name, skill)
            await self._fail(updater, f"{skill} failed: {exc}")
            return

        await updater.add_artifact([_text_part(result)], name=skill)

        if isinstance(result, dict) and result.get("_requires_input"):
            await updater.requires_input(
                updater.new_agent_message([_text_part(result["_requires_input"])])
            )
            return

        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()

    async def _fail(self, updater: TaskUpdater, message: str) -> None:
        await updater.failed(updater.new_agent_message([_text_part({"error": message})]))

"""Task lifecycle and request parsing for the A2A agents.

No network and no key: the executor is driven directly with a fake context and a
recording event queue, so what is asserted is the lifecycle a peer observes.

The case that matters most is a skill returning _requires_input. That is the
state a stateless tool call cannot express, and it is the reason the scout is an
agent rather than a tool.
"""

import json

import pytest

from services.common.executor_base import SkillExecutor, SkillNotFound, parse_request


class RecordingQueue:
    """Captures events instead of publishing them."""

    def __init__(self):
        self.events = []

    async def enqueue_event(self, event):
        self.events.append(event)

    def states(self) -> list[str]:
        """Task states by name.

        The state is a protobuf enum, so str() gives its number; TaskState.Name
        turns it back into TASK_STATE_COMPLETED and friends.
        """
        from a2a.types import TaskState

        out = []
        for event in self.events:
            status = getattr(event, "status", None)
            if status is not None and getattr(status, "state", None):
                out.append(TaskState.Name(status.state))
        return out

    def artifacts(self) -> list[dict]:
        out = []
        for event in self.events:
            artifact = getattr(event, "artifact", None)
            if artifact is None:
                continue
            for part in artifact.parts:
                if part.text:
                    try:
                        out.append(json.loads(part.text))
                    except json.JSONDecodeError:
                        pass
        return out

    def texts(self) -> str:
        chunks = []
        for event in self.events:
            for holder in (getattr(event, "status", None), event):
                message = getattr(holder, "message", None) if holder is not None else None
                if message is not None:
                    chunks.extend(p.text for p in message.parts if p.text)
        return " ".join(chunks)


class FakeContext:
    def __init__(self, text: str = "", metadata: dict | None = None, current_task=None):
        self.task_id = "task-1"
        self.context_id = "ctx-1"
        self.metadata = metadata or {}
        # A first request carries no task yet, so the executor has to create one
        # before emitting any status.
        self.current_task = current_task
        self._text = text

    def get_user_input(self) -> str:
        return self._text


# --- parse_request ---------------------------------------------------------

def test_parses_structured_body():
    skill, arguments = parse_request(json.dumps({"skill": "compare_methods",
                                                 "arguments": {"method_a": "LoRA"}}))
    assert skill == "compare_methods"
    assert arguments["method_a"] == "LoRA"


def test_parses_flat_body():
    """A flat object is accepted so curl stays usable."""
    skill, arguments = parse_request(json.dumps({"skill": "evidence_subgraph",
                                                 "question": "why?"}))
    assert skill == "evidence_subgraph"
    assert arguments["question"] == "why?"


def test_skill_may_come_from_metadata():
    skill, arguments = parse_request("just some text", {"skill": "citation_lineage"})
    assert skill == "citation_lineage"
    assert arguments["question"] == "just some text"


def test_missing_skill_is_an_explicit_error():
    with pytest.raises(SkillNotFound, match="No skill requested"):
        parse_request("hello")


def test_metadata_arguments_merge_with_body():
    skill, arguments = parse_request(
        json.dumps({"arguments": {"k": 3}}), {"skill": "evidence_subgraph", "arguments": {"hops": 2}}
    )
    assert skill == "evidence_subgraph"
    assert arguments == {"hops": 2, "k": 3}


# --- lifecycle -------------------------------------------------------------

async def test_successful_skill_completes_and_returns_an_artifact():
    async def skill(arguments):
        return {"answer": 42, "got": arguments}

    queue = RecordingQueue()
    await SkillExecutor("test-agent", {"work": skill}).execute(
        FakeContext(json.dumps({"skill": "work", "arguments": {"x": 1}})), queue
    )

    states = queue.states()
    assert any("SUBMITTED" in s for s in states)
    assert any("WORKING" in s for s in states)
    assert any("COMPLETED" in s for s in states)
    assert queue.artifacts()[0]["answer"] == 42


async def test_requires_input_parks_the_task_instead_of_completing():
    """The scout stops here and waits for a human. This is the A2A-only state."""
    async def skill(arguments):
        return {"proposal": [], "_requires_input": {"kind": "approve_ingest", "papers": []}}

    queue = RecordingQueue()
    await SkillExecutor("scout", {"expand": skill}).execute(
        FakeContext(json.dumps({"skill": "expand"})), queue
    )

    states = queue.states()
    assert any("INPUT_REQUIRED" in s for s in states)
    assert not any("COMPLETED" in s for s in states)


async def test_unknown_skill_fails_with_the_available_list():
    queue = RecordingQueue()
    await SkillExecutor("test-agent", {"work": lambda a: None}).execute(
        FakeContext(json.dumps({"skill": "nope"})), queue
    )

    assert any("FAILED" in s for s in queue.states())
    assert "work" in queue.texts()


async def test_a_raising_skill_becomes_a_failed_task_not_a_traceback():
    """A peer should receive a message, never our stack trace."""
    async def skill(arguments):
        raise RuntimeError("neo4j is down")

    queue = RecordingQueue()
    await SkillExecutor("analyst", {"work": skill}).execute(
        FakeContext(json.dumps({"skill": "work"})), queue
    )

    assert any("FAILED" in s for s in queue.states())
    text = queue.texts()
    assert "neo4j is down" in text
    assert "Traceback" not in text


async def test_missing_skill_in_request_fails_before_any_work():
    queue = RecordingQueue()
    await SkillExecutor("analyst", {"work": lambda a: None}).execute(FakeContext("hello"), queue)

    states = queue.states()
    assert any("FAILED" in s for s in states)
    assert not any("WORKING" in s for s in states)

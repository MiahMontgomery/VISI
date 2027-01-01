"""Tests for strict namespace-isolated memory and APScheduler proactive check-ins."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from core.persona_loader import PersonaRegistry
from core.scheduler import ProactiveScheduler
from memory.mem0_client import AgentMemoryStore


def test_sqlite_namespace_isolation_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "isolated.db"
    store = AgentMemoryStore(backend="sqlite_fallback", sqlite_path=db_path)

    store.add_memory("ns_test_tutor", "Student struggles with sign errors in quadratic formula.")
    store.add_memory("ns_other_agent", "User loves sci-fi novels and jazz records.")

    tutor_hits = store.search_memories("ns_test_tutor", "quadratic jazz")
    assert len(tutor_hits) == 1
    assert "quadratic" in tutor_hits[0].text
    assert all(m.namespace == "ns_test_tutor" for m in tutor_hits)

    other_hits = store.get_recent_memories("ns_other_agent")
    assert len(other_hits) == 1
    assert "jazz" in other_hits[0].text

    # Re-open from disk and confirm persistence
    reloaded = AgentMemoryStore(backend="sqlite_fallback", sqlite_path=db_path)
    assert len(reloaded.get_recent_memories("ns_test_tutor")) == 1
    assert reloaded.delete_namespace("ns_other_agent") == 1
    assert len(reloaded.get_recent_memories("ns_other_agent")) == 0
    assert len(reloaded.get_recent_memories("ns_test_tutor")) == 1


def test_mem0_wrapper_enforces_namespace_arguments() -> None:
    class FakeMem0:
        def __init__(self) -> None:
            self.add_calls: list[dict[str, Any]] = []
            self.search_calls: list[dict[str, Any]] = []

        def add(self, content, **kwargs):
            self.add_calls.append({"content": content, **kwargs})
            return {"results": [{"id": "mem-1"}]}

        def search(self, query, **kwargs):
            self.search_calls.append({"query": query, **kwargs})
            return {
                "results": [
                    {
                        "id": "mem-1",
                        "memory": "Prefers visual circuit diagrams",
                        "agent_id": kwargs["agent_id"],
                        "metadata": {"namespace": kwargs["agent_id"]},
                    },
                    {
                        "id": "mem-leak",
                        "memory": "SHOULD BE FILTERED OUT",
                        "agent_id": "wrong_ns",
                        "metadata": {"namespace": "wrong_ns"},
                    },
                ]
            }

        def get_all(self, **kwargs):
            return self.search("", **kwargs)

    fake_mem0 = FakeMem0()
    store = AgentMemoryStore(mem0_client=fake_mem0)

    store.add_memory("ns_test_tutor", "Prefers visual circuit diagrams", user_id="sam")
    assert fake_mem0.add_calls[0]["agent_id"] == "ns_test_tutor"
    assert fake_mem0.add_calls[0]["user_id"] == "ns_test_tutor::sam"
    assert fake_mem0.add_calls[0]["metadata"]["namespace"] == "ns_test_tutor"

    results = store.search_memories("ns_test_tutor", "diagrams", user_id="sam")
    assert [r.id for r in results] == ["mem-1"]
    assert fake_mem0.search_calls[0]["agent_id"] == "ns_test_tutor"
    assert fake_mem0.search_calls[0]["user_id"] == "ns_test_tutor::sam"


def test_proactive_scheduler_registration_and_trigger(
    registry: PersonaRegistry, memory_store: AgentMemoryStore, fake_llm
) -> None:
    memory_store.add_memory("ns_test_tutor", "Completed Kirchhoff's voltage law practice.")
    dispatched: list[tuple[str, list[str]]] = []

    async def sender(chat_guid: str, bubbles: list[str]) -> None:
        dispatched.append((chat_guid, bubbles))

    scheduler = ProactiveScheduler(
        persona_registry=registry,
        memory_store=memory_store,
        llm_client=fake_llm,
        outbound_sender=sender,
    )
    job_ids = scheduler.register_personas()
    assert "proactive_test_tutor" in job_ids

    jobs = scheduler.list_jobs()
    assert any(j["id"] == "proactive_test_tutor" for j in jobs)

    result = asyncio.run(
        scheduler.trigger_checkin("test_tutor", chat_guid="iMessage;-;student@example.local")
    )
    assert result["dispatched"] is True
    assert result["agent_id"] == "test_tutor"
    assert "Kirchhoff" in result["memories_used"][0]
    assert len(dispatched) == 1
    assert all("[SFX:" not in b for b in dispatched[0][1])

    # Check-in logged to memory
    recent = memory_store.get_recent_memories("ns_test_tutor")
    assert any("[proactive check-in]" in r.text for r in recent)

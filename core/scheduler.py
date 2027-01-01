"""APScheduler-driven proactive check-in scheduler for configured personas."""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from audio.mixer import strip_sfx_tags
from brain.llm_client import LLMClient
from core.persona_loader import PersonaRegistry
from memory.mem0_client import AgentMemoryStore

logger = logging.getLogger(__name__)

OutboundSender = Callable[[str, list[str]], Awaitable[Any]]


class ProactiveScheduler:
    """Schedules and executes autonomous check-in messages per agent persona."""

    def __init__(
        self,
        persona_registry: PersonaRegistry,
        memory_store: AgentMemoryStore,
        llm_client: LLMClient,
        outbound_sender: OutboundSender | None = None,
        timezone: str = "UTC",
        default_chat_resolver: Callable[[str], str | None] | None = None,
    ) -> None:
        self.persona_registry = persona_registry
        self.memory_store = memory_store
        self.llm_client = llm_client
        self.outbound_sender = outbound_sender
        self.timezone = timezone
        self.default_chat_resolver = default_chat_resolver
        self.scheduler = AsyncIOScheduler(timezone=timezone)
        self._registered_job_ids: set[str] = set()
        self._finance_job_callback: Callable[[], Awaitable[Any]] | None = None
        self._finance_interval_minutes: int = 30

    def register_finance_job(
        self,
        callback: Callable[[], Awaitable[Any]],
        interval_minutes: int = 30,
    ) -> str:
        self._finance_job_callback = callback
        self._finance_interval_minutes = max(5, int(interval_minutes))
        job_id = "finance_periodic_audit"
        self.scheduler.add_job(
            callback,
            trigger="interval",
            minutes=self._finance_interval_minutes,
            id=job_id,
            name="Periodic Finance Audit & Bank-Hours Reminder",
            replace_existing=True,
            coalesce=True,
            max_instances=1,
        )
        return job_id

    def register_personas(self) -> list[str]:
        """Synchronize cron jobs with all currently loaded personas."""
        desired_job_ids: set[str] = set()

        for persona in self.persona_registry.list_personas():
            if not persona.proactive_schedule_cron:
                continue
            job_id = f"proactive_{persona.agent_id}"
            trigger = CronTrigger.from_crontab(
                persona.proactive_schedule_cron, timezone=self.timezone
            )
            self.scheduler.add_job(
                self.trigger_checkin,
                trigger=trigger,
                args=[persona.agent_id],
                id=job_id,
                name=f"Proactive check-in for {persona.display_name}",
                replace_existing=True,
                coalesce=True,
                max_instances=1,
            )
            desired_job_ids.add(job_id)

        stale_ids = self._registered_job_ids - desired_job_ids
        for job_id in stale_ids:
            if self.scheduler.get_job(job_id) is not None:
                self.scheduler.remove_job(job_id)

        self._registered_job_ids = desired_job_ids
        return sorted(desired_job_ids)

    def start(self) -> None:
        self.register_personas()
        if not self.scheduler.running:
            self.scheduler.start()

    def shutdown(self, wait: bool = False) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=wait)

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        for job in self.scheduler.get_jobs():
            next_run = getattr(job, "next_run_time", None)
            jobs.append(
                {
                    "id": job.id,
                    "name": job.name,
                    "trigger": str(job.trigger),
                    "next_run_time": next_run.isoformat() if next_run else None,
                }
            )
        return jobs

    async def trigger_checkin(
        self,
        agent_id: str,
        chat_guid: str | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        """Execute a single context-aware proactive check-in for `agent_id`."""
        persona = self.persona_registry.require(agent_id)
        recent = self.memory_store.get_recent_memories(
            namespace=persona.memory_namespace,
            user_id=user_id,
            limit=5,
        )
        memory_lines = [record.text for record in recent]

        history = self.memory_store.get_recent_conversation_turns(
            namespace=persona.memory_namespace,
            user_id=user_id,
            max_turns=8,
        )
        effective_persona = self.memory_store.apply_vault_personality(persona)
        reply = await self.llm_client.generate_reply(
            persona=effective_persona,
            user_message=effective_persona.proactive_prompt,
            memory_context=memory_lines,
            history=history,
            multi_bubble=True,
        )
        bubbles = [strip_sfx_tags(b) for b in reply["bubbles"]]
        bubbles = [b for b in bubbles if b]

        target_chat = chat_guid or persona.default_chat_guid
        if not target_chat and self.default_chat_resolver is not None:
            target_chat = self.default_chat_resolver(persona.agent_id) or ""
        dispatched = False
        if self.outbound_sender is not None and target_chat and bubbles:
            await self.outbound_sender(target_chat, bubbles)
            dispatched = True

        if bubbles:
            self.memory_store.add_memory(
                namespace=persona.memory_namespace,
                content=f"[proactive check-in] {' '.join(bubbles)}",
                user_id=user_id,
                metadata={"kind": "proactive_checkin", "chat_guid": target_chat or ""},
            )

        logger.info(
            "Proactive check-in triggered for %s (dispatched=%s, memories=%d)",
            persona.agent_id,
            dispatched,
            len(memory_lines),
        )
        return {
            "agent_id": persona.agent_id,
            "memory_namespace": persona.memory_namespace,
            "chat_guid": target_chat,
            "bubbles": bubbles,
            "memories_used": memory_lines,
            "dispatched": dispatched,
        }

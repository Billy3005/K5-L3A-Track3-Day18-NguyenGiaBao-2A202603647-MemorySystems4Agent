from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    format_fact_answer,
    is_recall_query,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B (Advanced): within-session memory + persistent `User.md` + compact memory."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        decay_enabled: bool = False,
        decay_max_age_steps: int = 10,
        decay_min_mentions: int = 2,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
            min_confidence=self.config.confidence_threshold,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_memory_keys: dict[str, set[str]] = {}
        self._last_updates: dict[str, list[str]] = {}

        # Optional Bonus B2: controlled memory decay (off by default for core benchmark stability)
        self.decay_enabled = decay_enabled
        self.decay_max_age_steps = decay_max_age_steps
        self.decay_min_mentions = decay_min_mentions

        self.langchain_agent = None

    def _memory_key(self, user_id: str, thread_id: str) -> str:
        """Namespace thread state per user so identical thread IDs never leak across users."""

        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route to deterministic offline path (or optional live path when enabled)."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent tokens (user + assistant) for `thread_id`."""

        return int(self.thread_tokens.get(thread_id, 0))

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt tokens processed across all turns in `thread_id`."""

        return int(self.thread_prompt_tokens.get(thread_id, 0))

    def memory_file_size(self, user_id: str) -> int:
        """Return current persistent `User.md` size in bytes for `user_id`."""

        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        """Return total compaction count for `thread_id`."""

        keys = self._thread_memory_keys.get(thread_id)
        if not keys:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline advanced pipeline:
        1. Extract stable profile facts (filtered by `config.confidence_threshold`).
        2. Persist facts to `User.md` on disk (and apply persistent-step decay on non-recall turns if enabled).
        3. Append incoming user message into compact memory.
        4. Measure prompt tokens from `User.md` + compact summary + recent messages.
        5. Generate deterministic answer backed by persisted profile + thread context.
        6. Append assistant reply and update token/prompt counters.
        """

        mem_key = self._memory_key(user_id, thread_id)
        self._thread_memory_keys.setdefault(thread_id, set()).add(mem_key)

        recall_turn = is_recall_query(message)
        step: int | None = None
        if self.decay_enabled and not recall_turn:
            # Read persisted step from disk so decay works identically across agent restarts
            step = self.profile_store.read_step(user_id) + 1

        # 1 & 2. Extract and persist stable facts to disk
        updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )
        self._last_updates[mem_key] = list(updates.keys())
        if updates:
            self.profile_store.upsert_facts(user_id, updates, step=step)

        if self.decay_enabled and not recall_turn and step is not None:
            self.profile_store.decay_stale_facts(
                user_id,
                current_step=step,
                max_age_steps=self.decay_max_age_steps,
                min_mentions_to_pin=self.decay_min_mentions,
            )

        # 3. Append user message to compact memory (may trigger compaction)
        self.compact_memory.append(mem_key, "user", message)

        # 4. Estimate prompt context load (profile + summary + recent messages, user msg counted once)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate response from persistent profile + thread context
        response_text = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant reply and update counters
        self.compact_memory.append(mem_key, "assistant", response_text)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate prompt tokens carried into one turn: `User.md` + summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        mem_key = self._memory_key(user_id, thread_id)
        ctx = self.compact_memory.context(mem_key)
        summary_text = str(ctx["summary"])
        messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(m["content"]) for m in messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic answer grounded in `User.md`, compact summary, and recent messages."""

        mem_key = self._memory_key(user_id, thread_id)
        ctx = self.compact_memory.context(mem_key)

        combined_facts: dict[str, str] = {}
        summary_text = str(ctx["summary"])
        if summary_text:
            for key, val in extract_profile_updates(
                summary_text,
                min_confidence=self.config.confidence_threshold,
            ).items():
                combined_facts[key] = val

        messages: list[dict[str, str]] = ctx["messages"]  # type: ignore[assignment]
        for msg in messages:
            if msg.get("role") == "user":
                for key, val in extract_profile_updates(
                    msg.get("content", ""),
                    min_confidence=self.config.confidence_threshold,
                ).items():
                    combined_facts[key] = val

        persisted_facts = self.profile_store.read_facts(user_id)
        combined_facts.update(persisted_facts)

        return format_fact_answer(
            message,
            combined_facts,
            updated_fields=self._last_updates.get(mem_key, []),
        )

    def _maybe_build_langchain_agent(self):
        """Optional bonus hook for live LLM mode."""

        return build_chat_model(self.config.model)

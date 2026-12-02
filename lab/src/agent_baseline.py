from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    estimate_tokens,
    extract_profile_updates,
    format_fact_answer,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A (Baseline): within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_keys: dict[str, set[str]] = {}
        self.langchain_agent = None

    def _session_key(self, user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Process one user turn using within-thread session memory only."""

        return self._reply_offline(thread_id, message, user_id=user_id)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent tokens (user + assistant) for `thread_id`."""

        keys = self._thread_keys.get(thread_id)
        if not keys:
            return 0
        return sum(self.sessions[k].token_usage for k in keys if k in self.sessions)

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt tokens processed across all turns in `thread_id`."""

        keys = self._thread_keys.get(thread_id)
        if not keys:
            return 0
        return sum(self.sessions[k].prompt_tokens_processed for k in keys if k in self.sessions)

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _extract_session_facts(self, messages: list[dict[str, str]]) -> dict[str, str]:
        """Derive facts strictly from user messages inside the current thread."""

        facts: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(
                msg.get("content", ""),
                min_confidence=self.config.confidence_threshold,
            )
            facts.update(updates)
        return facts

    def _reply_offline(
        self,
        thread_id: str,
        message: str,
        *,
        user_id: str = "",
    ) -> dict[str, Any]:
        """Deterministic offline baseline using full within-thread history only."""

        key = self._session_key(user_id, thread_id)
        session = self.sessions.setdefault(key, SessionState())
        self._thread_keys.setdefault(thread_id, set()).add(key)

        # 1. Append incoming user message once to this thread's history
        session.messages.append({"role": "user", "content": message})

        # 2. Measure full within-thread prompt context (every prior turn + current user turn once)
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        # 3. Generate deterministic reply using ONLY this thread's messages
        in_thread_facts = self._extract_session_facts(session.messages)
        new_updates = extract_profile_updates(
            message,
            min_confidence=self.config.confidence_threshold,
        )
        response_text = format_fact_answer(
            message,
            in_thread_facts,
            updated_fields=list(new_updates.keys()),
        )

        # 4. Append assistant reply and update counters
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Optional bonus hook for live LLM mode."""

        return build_chat_model(self.config.model)

from __future__ import annotations

import dataclasses
import json
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens
from vi_text import normalize_text

try:
    from tabulate import tabulate as _tabulate
except ImportError:  # pragma: no cover - fallback when tabulate is absent
    _tabulate = None

_FALLBACK_CUES = (
    "chưa có thông tin",
    "không biết",
    "không nhớ",
    "chưa nhớ",
)


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read benchmark conversations JSON from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm_casefold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """Score cross-session recall in {0.0, 0.5, 1.0} using NFC + casefold matching.

    - Empty expected list -> 0.0
    - All expected substrings present -> 1.0
    - Some (at least one, not all) present -> 0.5
    - None present -> 0.0
    """

    if not expected:
        return 0.0
    normalized_answer = _norm_casefold(answer)
    hits = sum(1 for item in expected if _norm_casefold(item) in normalized_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Deterministic offline quality heuristic in [0.0, 5.0].

    Formula:
      quality = coverage_score (0..3.5) + directness_score (0..1.0) + conciseness_score (0..0.5)

    Where:
      - coverage_score = 3.5 * (matched_expected / len(expected)) if expected else 0.0
      - directness_score:
          * When `expected` is non-empty and `matched_expected == 0`:
              - 0.5 for an honest refusal/fallback (len >= 8)
              - 0.0 for a confident wrong/hallucinated answer (never outscore honest refusal)
          * Otherwise (matched_expected > 0 or empty expected):
              - 1.0 if len(text) >= 12 and not a fallback;
              - 0.5 if len(text) >= 8; else 0.25
      - conciseness_score = 0.5 if 1 <= estimate_tokens(text) <= 120; else 0.25
      - Empty/whitespace answer returns 0.0.

    Note: This is a lightweight deterministic heuristic for offline comparison,
    not a semantic LLM-as-a-judge evaluation.
    """

    cleaned = normalize_text(answer)
    if not cleaned:
        return 0.0

    norm_low = _norm_casefold(cleaned)
    hits = 0
    if expected:
        hits = sum(1 for item in expected if _norm_casefold(item) in norm_low)
        coverage_score = 3.5 * (hits / len(expected))
    else:
        coverage_score = 0.0

    is_fallback = any(cue in norm_low for cue in _FALLBACK_CUES)
    if expected and hits == 0:
        directness_score = 0.5 if (is_fallback and len(cleaned) >= 8) else 0.0
    elif len(cleaned) >= 12 and not is_fallback:
        directness_score = 1.0
    elif len(cleaned) >= 8:
        directness_score = 0.5
    else:
        directness_score = 0.25

    toks = estimate_tokens(cleaned)
    conciseness_score = 0.5 if 1 <= toks <= 120 else 0.25

    total = coverage_score + directness_score + conciseness_score
    return round(min(5.0, max(0.0, total)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a benchmark suite following the unified protocol.

    Protocol:
    1. Record initial memory file size for all users in the suite.
    2. For each conversation in order:
       - Feed all `turns` into a dedicated training thread.
       - Immediately evaluate each item in `recall_questions` on its own fresh thread,
         never passing `expected_contains` into the agent.
    3. Aggregate agent tokens, prompt tokens, and compactions across ALL training and recall threads.
    4. Compute mean recall, mean heuristic quality, and total memory growth across users.
    """

    unique_users: list[str] = []
    seen_users: set[str] = set()
    for conv in conversations:
        uid = conv["user_id"]
        if uid not in seen_users:
            seen_users.add(uid)
            unique_users.append(uid)

    initial_sizes = {uid: int(agent.memory_file_size(uid)) for uid in unique_users}

    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv["id"]
        train_thread = f"{conv_id}::train::{conv_idx}"
        all_threads.append(train_thread)

        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{conv_idx}::{q_idx}"
            all_threads.append(recall_thread)

            result = agent.reply(user_id, recall_thread, item["question"])
            answer = result["response"]
            expected = list(item.get("expected_contains", []))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(int(agent.token_usage(t)) for t in all_threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(t)) for t in all_threads)
    compactions = sum(int(agent.compaction_count(t)) for t in all_threads)
    memory_growth_bytes = sum(
        int(agent.memory_file_size(uid)) - initial_sizes[uid] for uid in unique_users
    )

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 4) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]
        for row in rows
    ]

    if _tabulate is not None:
        return _tabulate(table, headers=headers, tablefmt="github")

    widths = [
        max(len(headers[i]), *(len(r[i]) for r in table)) if table else len(headers[i])
        for i in range(len(headers))
    ]
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for r in table
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _run_suite(title: str, dataset_path: Path, base_config) -> str:
    conversations = load_conversations(dataset_path)
    total_turns = sum(len(c["turns"]) for c in conversations)
    total_recalls = sum(len(c.get("recall_questions", [])) for c in conversations)

    with tempfile.TemporaryDirectory(prefix="memory_lab_bench_") as tmp_dir:
        suite_config = dataclasses.replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]

    conv_label = "conversation" if len(conversations) == 1 else "conversations"
    heading = f"## {title} ({len(conversations)} {conv_label}, {total_turns} turns, {total_recalls} recall questions)"
    return f"{heading}\n\n{format_rows(rows)}"


def main() -> None:
    """Run Standard and Long-Context Stress benchmarks with isolated temporary state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard_block = _run_suite(
        "Standard Benchmark",
        root / "lab/raw-data/conversations.json",
        config,
    )
    stress_block = _run_suite(
        "Long-Context Stress Benchmark",
        root / "lab/raw-data/advanced_long_context.json",
        config,
    )
    print(standard_block)
    print()
    print(stress_block)


if __name__ == "__main__":
    main()

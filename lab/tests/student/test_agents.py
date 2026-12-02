from __future__ import annotations

import dataclasses
import unicodedata
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from benchmark import heuristic_quality
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    extract_profile_updates_with_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig backed by `tmp_path` with low compact thresholds."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return dataclasses.replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` CRUD, single-occurrence edit, case-safe isolation, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    written = store.write_text("alice", "Nơi ở: Cần Thơ. Ghi chú: Cần Thơ có chợ nổi.")
    assert written == store.path_for("alice")
    assert written.exists()
    assert store.file_size("alice") == len("Nơi ở: Cần Thơ. Ghi chú: Cần Thơ có chợ nổi.".encode("utf-8"))

    # Edit replaces only the first occurrence
    assert store.edit_text("alice", "Cần Thơ", "Đà Lạt") is True
    assert store.read_text("alice") == "Nơi ở: Đà Lạt. Ghi chú: Cần Thơ có chợ nổi."
    assert store.edit_text("alice", "chuỗi không tồn tại", "mới") is False

    # User isolation including case-distinct IDs on Windows NTFS ("Alice" vs "alice") & reload from disk
    store.write_text("Alice", "Nơi ở: Huế.")
    store.write_text("bob", "Nơi ở: Hải Phòng.")
    reloaded = UserProfileStore(tmp_path / "profiles")
    assert reloaded.path_for("Alice") != reloaded.path_for("alice")
    assert reloaded.read_text("alice") == "Nơi ở: Đà Lạt. Ghi chú: Cần Thơ có chợ nổi."
    assert reloaded.read_text("Alice") == "Nơi ở: Huế."
    assert reloaded.read_text("bob") == "Nơi ở: Hải Phòng."

    # Path traversal rejected
    with pytest.raises(ValueError):
        store.path_for("../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction while preserving recent messages and early facts."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread_long", "user", "Mình tên là Minh Châu. Mình đang sống ở Quy Nhơn.")
    for idx in range(8):
        manager.append(
            "thread_long",
            "user",
            f"Ghi chú dự án dài số {idx}: " + ("phân tích kiến trúc hệ thống phân tán " * 8),
        )
    manager.append("thread_long", "user", "Tin nhắn gần nhất 1")
    manager.append("thread_long", "assistant", "Tin nhắn gần nhất 2")

    ctx = manager.context("thread_long")
    assert manager.compaction_count("thread_long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_long")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert "minh châu" in _norm(ctx["summary"])
    assert "quy nhơn" in _norm(ctx["summary"])
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất 2"},
    ]

    # Separate thread remains untouched
    manager.append("thread_other", "user", "Xin chào ngắn gọn")
    assert manager.compaction_count("thread_other") == 0
    assert len(manager.context("thread_other")["messages"]) == 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls after instance restart on a new thread while Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Nguyễn Hoàng Minh Gia Bảo. Mình đang sống ở Quy Nhơn và làm data scientist."
    baseline.reply("student_user", "session_1", intro)
    advanced.reply("student_user", "session_1", intro)

    # Baseline remembers within same thread, forgets on new thread, creates no profile file
    same_thread = _norm(baseline.reply("student_user", "session_1", "Mình tên gì?")["response"])
    fresh_base = _norm(baseline.reply("student_user", "session_2", "Mình tên gì và đang ở đâu?")["response"])
    assert "nguyễn hoàng minh gia bảo" in same_thread
    assert "gia bảo" not in fresh_base and "quy nhơn" not in fresh_base
    assert baseline.memory_file_size("student_user") == 0

    # Advanced persists to disk and recalls accurately from a brand-new instance
    assert advanced.memory_file_size("student_user") > 0
    restarted = AdvancedAgent(cfg, force_offline=True)
    fresh_adv = _norm(
        restarted.reply("student_user", "session_2", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"]
    )
    assert "nguyễn hoàng minh gia bảo" in fresh_adv
    assert "quy nhơn" in fresh_adv
    assert "data scientist" in fresh_adv


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify Advanced processes significantly fewer prompt tokens than Baseline on long threads."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    baseline.reply("long_user", "t_stress", "Mình tên là Thảo Vy. Mình sống ở Cần Thơ.")
    advanced.reply("long_user", "t_stress", "Mình tên là Thảo Vy. Mình sống ở Cần Thơ.")

    for turn in range(25):
        msg = f"Lượt {turn}: " + ("Thảo luận chi tiết về tối ưu hóa băng thông và lưu trữ ngữ cảnh. " * 7)
        baseline.reply("long_user", "t_stress", msg)
        advanced.reply("long_user", "t_stress", msg)

    assert advanced.compaction_count("t_stress") > 0
    assert baseline.compaction_count("t_stress") == 0
    assert 0 < advanced.prompt_token_usage("t_stress") < baseline.prompt_token_usage("t_stress")

    # Even after repeated compactions, Advanced still recalls early profile facts
    recall = _norm(advanced.reply("long_user", "t_fresh", "Mình tên gì và đang ở đâu?")["response"])
    assert "thảo vy" in recall and "cần thơ" in recall


def test_unseen_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Extra test outside dataset: unseen places, 3rd-person, jokes, questions without '?', isolation."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    # User 1: unseen hyphenated name, unseen cities (no trailing dots!), corrections, noise, 3rd-person
    agent.reply("user_vn_1", "shared_t", "Mình tên là Jean-Luc Picard. Mình sống ở Sapa. Mình là bác sĩ nhi khoa.")
    agent.reply("user_vn_1", "shared_t", "Mình không còn ở Sapa, giờ chuyển tới Phú Quốc.")
    agent.reply("user_vn_1", "shared_t", "Mình chuyển đến Đắk Lắk từ tháng trước.")
    agent.reply("user_vn_1", "shared_t", "Mình không còn làm bác sĩ nhi khoa nữa, giờ chuyển sang giảng viên đại học.")
    agent.reply("user_vn_1", "shared_t", "Bạn thân mình đang sống ở London.")
    agent.reply("user_vn_1", "shared_t", "Mình đùa thôi là mình làm phi công.")
    agent.reply("user_vn_1", "shared_t", "Hôm qua mình nói vui rằng hay chuyển sang làm đầu bếp.")
    agent.reply("user_vn_1", "shared_t", "Cho mình biết mình có đang sống ở Đà Nẵng không")

    # User 2 uses the EXACT same thread_id — must remain completely isolated
    agent.reply("user_vn_2", "shared_t", "Xin chào, mình là Phạm Thu Hà. Mình đang sống ở Vũng Tàu.")

    facts_1 = agent.profile_store.read_facts("user_vn_1")
    assert facts_1["name"] == "Jean-Luc Picard"
    assert facts_1["location"] == "Đắk Lắk"
    assert facts_1["profession"] == "giảng viên đại học"

    ans_1 = _norm(agent.reply("user_vn_1", "verify_1", "Mình tên gì, hiện tại đang ở đâu và làm nghề gì?")["response"])
    assert "jean-luc picard" in ans_1 and "đắk lắk" in ans_1 and "giảng viên đại học" in ans_1
    for forbidden in ("sapa", "phú quốc", "london", "đà nẵng", "phi công", "đầu bếp", "bác sĩ", "phạm thu hà"):
        assert forbidden not in ans_1

    ans_2 = _norm(agent.reply("user_vn_2", "verify_2", "Mình tên gì và đang ở đâu?")["response"])
    assert "phạm thu hà" in ans_2 and "vũng tàu" in ans_2
    assert "jean-luc" not in ans_2 and "đắk lắk" not in ans_2

    # Honest refusal must never score lower than a confident hallucination
    assert heuristic_quality("Mình chưa có thông tin đó trong bộ nhớ phiên hiện tại.", ["Huế"]) > heuristic_quality(
        "Thông tin hiện tại của bạn — Nơi ở hiện tại: Đà Nẵng.", ["Huế"]
    )


def test_bonus_b1_confidence_threshold_effect(tmp_path: Path) -> None:
    """Bonus B1: quantitative before/after comparison across multiple confident + speculative cases."""

    mixed_turns = [
        ("Mình tên là Minh Anh.", True),
        ("Mình đang sống ở Cần Thơ.", True),
        ("Mình làm kỹ sư phần mềm.", True),
        ("Có lẽ mình sẽ chuyển sang sống ở Đà Lạt.", False),
        ("Hình như mình đang tính chuyển sang làm quản lý dự án.", False),
        ("Chắc là đồ uống yêu thích của mình là trà xanh.", False),
    ]

    for msg, is_confident in mixed_turns:
        scored = extract_profile_updates_with_confidence(msg)
        assert scored, f"Expected extraction candidate for: {msg}"
        for _, conf in scored.values():
            if is_confident:
                assert conf >= 0.7
            else:
                assert conf < 0.7

    # Run identical mixed sequence under strict (0.7) vs permissive (0.3) thresholds
    cfg_strict = dataclasses.replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    cfg_loose = dataclasses.replace(make_config(tmp_path / "loose"), confidence_threshold=0.3)
    strict_agent = AdvancedAgent(cfg_strict, force_offline=True)
    loose_agent = AdvancedAgent(cfg_loose, force_offline=True)

    for idx, (msg, _) in enumerate(mixed_turns):
        strict_agent.reply("u_conf", f"t_{idx}", msg)
        loose_agent.reply("u_conf", f"t_{idx}", msg)

    strict_facts = strict_agent.profile_store.read_facts("u_conf")
    loose_facts = loose_agent.profile_store.read_facts("u_conf")

    # Strict (0.7): 0 speculative false writes, preserves true location/profession and blocks speculative drink
    assert strict_facts["name"] == "Minh Anh"
    assert strict_facts["location"] == "Cần Thơ"
    assert strict_facts["profession"] == "kỹ sư phần mềm"
    assert "favorite_drink" not in strict_facts

    # Permissive (0.3): all 3 speculative statements overwrite/bloat User.md
    assert loose_facts["location"] == "Đà Lạt"
    assert loose_facts["profession"] == "quản lý dự án"
    assert loose_facts["favorite_drink"] == "trà xanh"
    strict_bytes = strict_agent.memory_file_size("u_conf")
    loose_bytes = loose_agent.memory_file_size("u_conf")
    assert loose_bytes > strict_bytes

    # Compact summary also respects agent's confidence_threshold
    assert strict_agent.compact_memory.min_confidence == 0.7
    assert loose_agent.compact_memory.min_confidence == 0.3

    print(
        f"\n[B1] threshold=0.7 -> bytes={strict_bytes}, facts={strict_facts}\n"
        f"[B1] threshold=0.3 -> bytes={loose_bytes}, facts={loose_facts}"
    )


def test_bonus_b2_controlled_memory_decay(tmp_path: Path) -> None:
    """Bonus B2: verify persistent-step decay across restarts and compare recall/size vs no-decay control."""

    cfg_decay = make_config(tmp_path / "decay")
    cfg_control = make_config(tmp_path / "control")

    agent_decay = AdvancedAgent(
        cfg_decay,
        force_offline=True,
        decay_enabled=True,
        decay_max_age_steps=3,
        decay_min_mentions=2,
    )
    agent_control = AdvancedAgent(cfg_control, force_offline=True, decay_enabled=False)

    turns_phase_1 = [
        "Mình tên là Gia Bảo. Mình đang sống ở Huế. Đồ uống yêu thích là trà đào.",
        "Hôm nay mình đang đọc tài liệu về memory decay.",
        "Mình vẫn ở Huế để làm việc từ xa.",
    ]
    for i, msg in enumerate(turns_phase_1):
        agent_decay.reply("u_decay", f"s{i}", msg)
        agent_control.reply("u_decay", f"s{i}", msg)

    # Simulate full process restart: brand-new AdvancedAgent reading persisted step from disk
    restarted_decay = AdvancedAgent(
        cfg_decay,
        force_offline=True,
        decay_enabled=True,
        decay_max_age_steps=3,
        decay_min_mentions=2,
    )
    assert restarted_decay.profile_store.read_step("u_decay") == 3

    # Advance 2 more non-recall turns after restart (step 4 -> step 5, drink age = 5 - 1 = 4 > 3)
    for i, msg in enumerate(
        ("Mình đang viết test cho bài lab.", "Mình kiểm tra lại kích thước hồ sơ."),
        start=3,
    ):
        restarted_decay.reply("u_decay", f"s{i}", msg)
        agent_control.reply("u_decay", f"s{i}", msg)

    # Verify persisted facts AND actual cross-session recall responses on fresh thread
    assert restarted_decay.profile_store.read_step("u_decay") == 5
    recall_decay = _norm(
        restarted_decay.reply("u_decay", "fresh_verify", "Mình tên gì, đang ở đâu và đồ uống yêu thích là gì?")["response"]
    )
    recall_control = _norm(
        agent_control.reply("u_decay", "fresh_verify", "Mình tên gì, đang ở đâu và đồ uống yêu thích là gì?")["response"]
    )

    # Decay keeps protected name & reinforced location, prunes stale single-mention drink
    assert "gia bảo" in recall_decay and "huế" in recall_decay
    assert "trà đào" not in recall_decay
    # Control without decay still recalls trà đào (illustrating trade-off: memory control vs forgetting)
    assert "gia bảo" in recall_control and "huế" in recall_control and "trà đào" in recall_control

    decay_bytes = restarted_decay.memory_file_size("u_decay")
    control_bytes = agent_control.memory_file_size("u_decay")
    print(
        f"\n[B2] decay_enabled=True  -> step={restarted_decay.profile_store.read_step('u_decay')}, "
        f"bytes={decay_bytes}, facts={restarted_decay.profile_store.read_facts('u_decay')}\n"
        f"[B2] decay_enabled=False -> step={agent_control.profile_store.read_step('u_decay')}, "
        f"bytes={control_bytes}, facts={agent_control.profile_store.read_facts('u_decay')}"
    )

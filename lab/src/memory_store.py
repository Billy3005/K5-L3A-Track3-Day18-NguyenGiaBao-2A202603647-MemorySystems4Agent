from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_FIELD = {label.casefold(): key for key, label in PROFILE_FIELDS.items()}

DEFAULT_EXTRACTION_CONFIDENCE = 0.7

_WINDOWS_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

# General Vietnamese/English interrogative cues (both with and without '?')
_QUESTION_CUE_RE = re.compile(
    r"\b("
    r"tên gì|ở đâu|nghề gì|làm nghề gì|con gì|là gì|như thế nào|phải không|đúng không|đâu mới là|"
    r"có\s+(?:đang\s+|phải\s+|còn\s+)?(?:sống|ở|làm|nuôi|thích|uống|ăn)\b[^.!?]*\bkhông|"
    r"có\s+(?:biết|nhớ)\b[^.!?]*\bkhông|"
    r"(?:cho\s+(?:mình|tôi)\s+biết|liệu\s+(?:mình|tôi))\b[^.!?]*\b(?:không|gì|đâu|nào)"
    r")\b",
    re.IGNORECASE,
)

# Imperative recall requests that ask the agent to repeat known facts rather than declare new ones
_RECALL_IMPERATIVE_RE = re.compile(
    r"\b(nhắc lại|nhắc ngắn gọn|bạn có thể nhắc|bạn thử nhớ|hãy nhắc|tóm tắt(?: ngắn)? về mình|mô tả(?: ngắn gọn)? mình là ai)\b",
    re.IGNORECASE,
)

# Speculative / tentative wording reduces extraction confidence (Bonus B1)
_LOW_CONFIDENCE_RE = re.compile(
    r"\b(có lẽ|chắc là|hình như|có thể sẽ|đang cân nhắc|đang tính|tính chuyển|dự định|maybe|probably|might)\b",
    re.IGNORECASE,
)

# Third-person subjects whose attributes must NOT overwrite the user's own profile
_THIRD_PERSON_SUBJECT_RE = re.compile(
    r"(?:^|\s)(?:"
    r"(?:bạn(?:\s+thân|\s+cùng\s+lớp)?|đồng nghiệp|sếp|anh(?:\s+trai)?|chị(?:\s+gái)?|"
    r"em(?:\s+trai|\s+gái)?|bố|mẹ|ba|má|vợ|chồng|người yêu|con(?:\s+trai|\s+gái)?|"
    r"công ty|văn phòng|đối tác|khách hàng)\s+(?:của\s+)?(?:mình|tôi)\s+"
    r"(?:đang|vẫn|hiện|sống|ở|làm|chuyển|tên|có|muốn|thích)"
    r"|(?:anh ấy|chị ấy|bạn ấy|cô ấy|ông ấy|bà ấy|họ)\s+(?:đang|vẫn|hiện|sống|ở|làm|chuyển|tên|thích)"
    r")\b",
    re.IGNORECASE,
)

# Noise / negation markers for location clauses
_LOCATION_NOISE_RE = re.compile(
    r"\b("
    r"không còn|không sống|không phải|chỉ là|đi họp|bay ra họp|ra họp|họp ở|công tác|"
    r"lúc đầu|trước đó|ví dụ cũ|đừng lấy|đừng nói|du lịch|ghé qua|từng ở|trước kia|trước đây|"
    r"có văn phòng ở|chi nhánh ở"
    r")\b",
    re.IGNORECASE,
)
_LOCATION_POSITIVE_RE = re.compile(
    r"\b("
    r"đang ở|hiện ở|hiện đang ở|đang sống ở|sống ở|vẫn ở|mình ở|tôi ở|"
    r"nơi ở hiện tại(?:\s+là)?|nơi ở(?:\s+mới)?\s+là|đang làm việc ở|"
    r"chuyển sang\s+(?:sống\s+)?ở|chuyển về(?:\s+sống)?\s+ở|"
    r"chuyển tới|chuyển đến|chuyển về"
    r")\b",
    re.IGNORECASE,
)
_LOCATION_TRANSITION_RE = re.compile(
    r"(?:cập nhật|chuyển|đổi)\s+(?:nơi ở\s+)?(?:từ\s+[\wÀ-ỹ.\s]{1,40}?\s+)?"
    r"(sang|tới|về|đến)\s+(?:(sống\s+ở|ở)\s+)?([^.!?]+)",
    re.IGNORECASE,
)
_CAP_PLACE_RE = re.compile(
    r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:-[A-ZÀ-Ỹ][\wÀ-ỹ]*)*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*(?:-[A-ZÀ-Ỹ][\wÀ-ỹ]*)*){0,4})"
)
_UNSEEN_LOCATION_RE = re.compile(
    r"(?:[Đđ]ang\s+sống\s+ở|[Cc]huyển\s+sang\s+sống\s+ở|[Ss]ống\s+ở|[Đđ]ang\s+ở|[Hh]iện\s+ở|"
    r"[Nn]ơi\s+ở\s+hiện\s+tại\s+là|[Mm]ình\s+ở|[Tt]ôi\s+ở|[Cc]huyển\s+(?:tới|đến|về))\s+"
    r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:-[A-ZÀ-Ỹ][\wÀ-ỹ]*)*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*(?:-[A-ZÀ-Ỹ][\wÀ-ỹ]*)*){0,4})"
)

# Noise / joke / past-role markers for profession clauses
_PROFESSION_NOISE_RE = re.compile(
    r"\b("
    r"không còn|chỉ là câu đùa|câu đùa|đùa thôi|nói đùa|đùa với|đùa rằng|chỉ đùa|"
    r"nói vui|nói chơi|từng làm|đã từng|đừng nói|thông tin cũ|nghề cũ|không phải|"
    r"hay(?:\s+là)?\s+chuyển sang|định chuyển sang|trước kia|trước đây"
    r")\b",
    re.IGNORECASE,
)
_NON_PROFESSION_STARTS = {
    "việc", "sạch", "bài", "lab", "test", "thử", "xong", "quen", "gì", "sao",
    "đúng", "sai", "tốt", "được", "hết", "đủ", "rõ", "lại", "thêm", "ra",
    "vậy", "thế", "cả", "một", "nhiều", "báo", "code", "benchmark", "hệ",
    "nghiệp", "cũ", "mới", "hiện", "của", "cho", "người", "cái", "kiểu",
    "ví", "thông", "ai", "đây", "đó", "chủ", "mục", "phần", "fan", "thành",
    "tín", "đứa", "kẻ", "con", "khách",
}
_ENGLISH_ROLE_HINT_RE = re.compile(
    r"\b(engineer|developer|scientist|researcher|designer|analyst|manager|architect|consultant|specialist|lead|director|doctor|teacher|lecturer)\b",
    re.IGNORECASE,
)

# Name patterns supporting up to 6 words and hyphenated foreign names (e.g., Jean-Luc Picard)
_NAME_TOKEN = r"[A-ZÀ-Ỹ][\wÀ-ỹ]*(?:-[A-ZÀ-Ỹ][\wÀ-ỹ]*)*"
_NAME_GROUP = rf"({_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,5}})"
_NAME_PATTERNS = (
    re.compile(rf"(?:[Mm]ình|[Tt]ôi|[Ee]m|[Aa]nh|[Cc]hị)\s+[Tt]ên\s+(?:là\s+)?{_NAME_GROUP}"),
    re.compile(rf"[Tt]ên\s+(?:của\s+)?(?:[Mm]ình|[Tt]ôi)\s+(?:là|:)\s*{_NAME_GROUP}"),
    re.compile(rf"(?:^|[:;,]\s*)[Tt]ên\s+{_NAME_GROUP}(?=[,.;!?]|$)"),
    re.compile(rf"\b(?:[Mm]y\s+name\s+is|I\s+am\s+called)\s+{_NAME_GROUP}"),
)
_INTRO_NAME_RE = re.compile(
    rf"(?:^|[.,;!]\s*)(?:[Xx]in\s+chào[,\s]+|[Cc]hào\s+bạn[,\s]+)?(?:[Mm]ình|[Tt]ôi)\s+là\s+({_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{1,5}})(?=[,.;!?]|$)"
)
_NAME_TRAILING_STOPWORDS = {"là", "ở", "hiện", "đang", "và", "nhé", "nha", "ạ", "nhưng", "còn", "nghề"}

_DRINK_PATTERNS = (
    re.compile(r"đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+([^.,;!?]+)", re.IGNORECASE),
    re.compile(
        r"(?:mình|tôi)\s+(?:vẫn\s+)?(?:thường\s+|hay\s+)?(?:thích\s+)?uống\s+([^.,;!?]+?)"
        r"(?:\s+(?:như cũ|nhưng|mỗi|buổi|vào|để|khi|ở)|[.,;!?]|$)",
        re.IGNORECASE,
    ),
)

_FOOD_PATTERNS = (
    re.compile(r"món(?:\s+ăn)?\s+yêu thích(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+([^.,;!?]+)", re.IGNORECASE),
    re.compile(r"món ruột(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+([^.,;!?]+)", re.IGNORECASE),
    re.compile(
        r"(?:mình|tôi)\s+thích\s+ăn\s+([^.,;!?]+?)(?:\s+(?:nhất|nhưng|mỗi|vào|khi|ở)|[.,;!?]|$)",
        re.IGNORECASE,
    ),
)

_PET_PATTERNS = (
    re.compile(
        r"(?:mình|tôi)\s+(?:đang\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?([^.,;!?]+?)"
        r"(?:\s+(?:rất|khá|hay|được|vì|nên)|[.,;!?]|$)",
        re.IGNORECASE,
    ),
    re.compile(r"thú cưng(?:\s+của\s+(?:mình|tôi))?\s+(?:vẫn\s+)?là\s+([^.,;!?]+)", re.IGNORECASE),
)

_STYLE_CUE_RE = re.compile(
    r"\b(trả lời|giải thích|style trả lời|cách trình bày|câu trả lời)\b",
    re.IGNORECASE,
)
_STYLE_PREF_RE = re.compile(
    r"\b(muốn|thích|hãy|ưu tiên|giữ|theo dạng|thành|ngắn gọn|bullet|ví dụ|trade-off|đừng lan man|số liệu)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from normalized UTF-8 text.

    - Returns 0 for empty or whitespace-only text.
    - Approximates ~4 characters per token (ceiling division), returning >= 1 for non-empty text.
    - Shared across BaselineAgent, AdvancedAgent, CompactMemoryManager, and benchmark.
    """

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return int((len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent Markdown storage for per-user `User.md` profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Map a user ID to `<root_dir>/<safe_user_id>/User.md`, preventing traversal & collisions.

        Preserves case-sensitive distinctness even on case-insensitive filesystems (e.g. Windows NTFS)
        and avoids Windows reserved device names.
        """

        raw = normalize_text(user_id)
        if not raw:
            raise ValueError("user_id must not be empty")
        if ".." in raw or "/" in raw or "\\" in raw or ":" in raw or "\x00" in raw:
            raise ValueError(f"Unsafe user_id rejected: {user_id!r}")

        if re.fullmatch(r"[a-z0-9_-]{1,64}", raw) and raw not in _WINDOWS_RESERVED_NAMES:
            safe_id = raw
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "_", raw.lower()).strip("_")[:32] or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            safe_id = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        target = self.root_dir / safe_id / "User.md"
        if not target.resolve().is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir for user_id={user_id!r}")
        return target

    def read_text(self, user_id: str) -> str:
        """Return `User.md` contents, or empty string if the user has no profile yet."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Persist raw Markdown content to `User.md` (UTF-8, LF) and return its path."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace exactly one occurrence of `search_text` in `User.md` and report if changed."""

        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        path.write_text(updated, encoding="utf-8", newline="\n")
        return True

    def file_size(self, user_id: str) -> int:
        """Return current `User.md` size in bytes (0 if file does not exist)."""

        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return int(path.stat().st_size)

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key-value facts from `User.md`."""

        text = self.read_text(user_id)
        return parse_profile_markdown(text)

    def read_step(self, user_id: str) -> int:
        """Read persisted global step counter from `User.md` (Bonus B2, survives restarts)."""

        text = self.read_text(user_id)
        m = re.search(r"<!--\s*meta:__global__:step=(\d+)\s*-->", text)
        if m:
            return int(m.group(1))
        meta = self.read_fact_metadata(user_id)
        if meta:
            return max(step for step, _ in meta.values())
        return 0

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        *,
        step: int | None = None,
    ) -> Path | None:
        """Merge new/corrected facts into `User.md` and persist on disk."""

        if not updates and step is None:
            return None

        existing = self.read_facts(user_id)
        meta = self.read_fact_metadata(user_id) if step is not None else {}

        if not updates and not existing:
            return None

        for key, raw_value in updates.items():
            value = normalize_text(raw_value)
            if not value:
                continue
            if key == "interests" and existing.get(key):
                existing[key] = _merge_comma_items(existing[key], value)
            elif key == "response_style" and existing.get(key):
                existing[key] = _merge_style_preferences(existing[key], value)
            else:
                existing[key] = value

            if step is not None:
                prev_mentions = meta.get(key, (0, 0))[1]
                meta[key] = (step, prev_mentions + 1)

        rendered = render_profile_markdown(
            user_id,
            existing,
            metadata=meta if step is not None else None,
            global_step=step,
        )
        return self.write_text(user_id, rendered)

    def read_fact_metadata(self, user_id: str) -> dict[str, tuple[int, int]]:
        """Read optional decay metadata `(last_step, mentions)` stored in HTML comments (Bonus B2)."""

        text = self.read_text(user_id)
        result: dict[str, tuple[int, int]] = {}
        for match in re.finditer(r"<!--\s*meta:([a-z_]+):step=(\d+):mentions=(\d+)\s*-->", text):
            result[match.group(1)] = (int(match.group(2)), int(match.group(3)))
        return result

    def decay_stale_facts(
        self,
        user_id: str,
        current_step: int,
        *,
        max_age_steps: int = 10,
        min_mentions_to_pin: int = 2,
        protected_fields: tuple[str, ...] = ("name",),
    ) -> list[str]:
        """Controlled memory decay (Bonus B2): prune stale low-frequency facts and persist step."""

        facts = self.read_facts(user_id)
        meta = self.read_fact_metadata(user_id)
        if not facts:
            return []

        removed: list[str] = []
        for key in list(facts.keys()):
            if key in protected_fields or key not in meta:
                continue
            last_step, mentions = meta[key]
            age = current_step - last_step
            if age > max_age_steps and mentions < min_mentions_to_pin:
                del facts[key]
                del meta[key]
                removed.append(key)

        self.write_text(
            user_id,
            render_profile_markdown(user_id, facts, metadata=meta, global_step=current_step),
        )
        return removed


def parse_profile_markdown(text: str) -> dict[str, str]:
    """Extract `PROFILE_FIELDS` key-value pairs from a Markdown profile string."""

    facts: dict[str, str] = {}
    for raw_line in (text or "").splitlines():
        line = re.sub(r"<!--.*?-->", "", raw_line).strip()
        if not line.startswith("- ") or ":" not in line:
            continue
        label, value = line[2:].split(":", 1)
        label_clean = normalize_text(label).casefold()
        value_clean = normalize_text(value)
        if not value_clean:
            continue
        key = _LABEL_TO_FIELD.get(label_clean)
        if key:
            facts[key] = value_clean
        elif label_clean in PROFILE_FIELDS:
            facts[label_clean] = value_clean
    return facts


def render_profile_markdown(
    user_id: str,
    facts: dict[str, str],
    *,
    metadata: dict[str, tuple[int, int]] | None = None,
    global_step: int | None = None,
) -> str:
    """Render structured user facts to clean, human-readable Markdown."""

    header = f"# User Profile: {normalize_text(user_id)}"
    if global_step is not None:
        header += f" <!-- meta:__global__:step={global_step} -->"
    lines = [header, ""]
    ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [k for k in facts if k not in PROFILE_FIELDS]
    for key in ordered_keys:
        label = PROFILE_FIELDS.get(key, key)
        suffix = ""
        if metadata and key in metadata:
            last_step, mentions = metadata[key]
            suffix = f" <!-- meta:{key}:step={last_step}:mentions={mentions} -->"
        lines.append(f"- {label}: {facts[key]}{suffix}")
    return "\n".join(lines) + "\n"


def _merge_comma_items(existing: str, incoming: str) -> str:
    """Merge comma/and-separated items while deduplicating case-insensitively."""

    def _split(text: str) -> list[str]:
        parts = re.split(r",|\bvà\b", text)
        return [normalize_text(p) for p in parts if normalize_text(p)]

    merged: list[str] = []
    seen: set[str] = set()
    for item in _split(existing) + _split(incoming):
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return ", ".join(merged)


def _merge_style_preferences(existing: str, incoming: str) -> str:
    """Combine complementary response style traits without duplicating or losing key constraints."""

    def _chunks(text: str) -> list[str]:
        parts = re.split(r",|;|\bvà\b", text)
        return [normalize_text(p) for p in parts if normalize_text(p)]

    existing_norm = existing.casefold()
    merged = _chunks(existing)
    for chunk in _chunks(incoming):
        c_low = chunk.casefold()
        if c_low in existing_norm:
            continue
        if any(c_low in m.casefold() for m in merged):
            continue
        merged.append(chunk)
        existing_norm = ", ".join(merged).casefold()
    return ", ".join(merged[:5])


def _has_explicit_fact_declaration(sentence: str) -> bool:
    """Return True if a sentence explicitly declares concrete profile values (e.g. `tên X, nghề Y`)."""

    return bool(
        re.search(rf"\b[Tt]ên\s+(?:là\s+)?{_NAME_TOKEN}", sentence)
        or re.search(r"\bnơi ở hiện tại\s+là\s+[A-ZÀ-Ỹ]", sentence, re.IGNORECASE)
    )


def _is_question_or_recall_prompt(sentence: str) -> bool:
    """Return True if a sentence is a question or pure recall request, not a declarative fact."""

    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    if _QUESTION_CUE_RE.search(s):
        return True
    if _RECALL_IMPERATIVE_RE.search(s) and not _has_explicit_fact_declaration(s):
        return True
    return False


def _sentence_confidence(sentence: str, base_confidence: float) -> float:
    """Lower confidence when the sentence uses uncertain or speculative phrasing."""

    if _LOW_CONFIDENCE_RE.search(sentence):
        return min(base_confidence, 0.45)
    return base_confidence


def _clean_extracted_name(raw_name: str) -> str:
    tokens = normalize_text(raw_name).strip(" .,:;!?\"'()[]").split()
    while tokens and tokens[-1].casefold() in _NAME_TRAILING_STOPWORDS:
        tokens.pop()
    return " ".join(tokens)


def _extract_location(sentence: str) -> tuple[str, float] | None:
    """Extract current residence from a declarative sentence, ignoring trips/noise/3rd-person/old locations."""

    # 1. Explicit transition ("chuyển từ X sang Y", "chuyển tới Phú Quốc", "chuyển đến Đắk Lắk")
    trans = _LOCATION_TRANSITION_RE.search(sentence)
    if trans and not _PROFESSION_NOISE_RE.search(sentence) and not _THIRD_PERSON_SUBJECT_RE.search(sentence):
        preposition = trans.group(1).casefold()
        has_o = bool(trans.group(2))
        target_part = trans.group(3).strip()

        locs = find_known_locations(target_part)
        if locs:
            return locs[0][0], _sentence_confidence(sentence, 0.95)

        unseen = _CAP_PLACE_RE.match(target_part)
        if unseen and not _ENGLISH_ROLE_HINT_RE.search(unseen.group(1)):
            candidate = unseen.group(1).strip(" .,:;!?")
            is_destination_prep = preposition in {"tới", "đến", "về"}
            has_residence_context = has_o or bool(re.search(r"\b(nơi ở|sống ở|ở)\b", sentence, re.IGNORECASE))
            if candidate and (is_destination_prep or has_residence_context):
                return candidate, _sentence_confidence(sentence, 0.88)

    # 2. Clause-level inspection to separate positive user residence from negated/noise/3rd-person clauses
    clauses = [
        normalize_text(c)
        for c in re.split(r"[,;]|\b(?:chứ|nhưng|dù|mặc dù|còn)\b", sentence, flags=re.IGNORECASE)
    ]
    chosen: tuple[str, float] | None = None
    for clause in clauses:
        if not clause or _LOCATION_NOISE_RE.search(clause) or _THIRD_PERSON_SUBJECT_RE.search(clause):
            continue
        if not _LOCATION_POSITIVE_RE.search(clause):
            continue

        locs = find_known_locations(clause)
        if locs:
            cue_match = _LOCATION_POSITIVE_RE.search(clause)
            cue_pos = cue_match.start() if cue_match else 0
            after_cue = [loc for loc, pos in locs if pos >= cue_pos]
            loc_name = after_cue[0] if after_cue else locs[-1][0]
            chosen = (loc_name, _sentence_confidence(clause, 0.92))
            continue

        # Support unseen city/region names not listed in KNOWN_LOCATIONS
        unseen_match = _UNSEEN_LOCATION_RE.search(clause)
        if unseen_match:
            candidate = normalize_text(unseen_match.group(1)).strip(" .,:;!?\"'()[]")
            if candidate and candidate.casefold() not in {
                "đây", "đó", "nhà", "quán", "công ty", "startup", "team", "nhóm",
            }:
                chosen = (candidate, _sentence_confidence(clause, 0.86))
    return chosen


def _clean_profession(raw: str) -> str:
    text = normalize_text(raw)
    text = re.split(
        r"\s+(?:cho|tại|ở|với|nữa|nhé|nha|ạ|không đổi|nên|để|vì|và|nhưng|chứ|trong|từ|khi|hồi)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = text.strip(" .,:;!?\"'()[]")
    if not text:
        return ""
    first_word = text.split()[0].casefold()
    if first_word in _NON_PROFESSION_STARTS:
        return ""
    if len(text) < 3 or len(text) > 55:
        return ""
    return text


def _extract_profession(sentence: str) -> tuple[str, float] | None:
    """Extract current profession from declarative clauses, filtering jokes, 3rd-person, and old roles."""

    clauses = [
        normalize_text(c)
        for c in re.split(r"[,;]|\b(?:chứ|nhưng|mà)\b", sentence, flags=re.IGNORECASE)
    ]
    chosen: tuple[str, float] | None = None
    for clause in clauses:
        if not clause or _PROFESSION_NOISE_RE.search(clause) or _THIRD_PERSON_SUBJECT_RE.search(clause):
            continue

        patterns = (
            (
                re.compile(
                    r"(?:nghề(?:\s+nghiệp)?(?:\s+(?:hiện tại|mới|của mình|của tôi))?\s+(?:thì\s+)?(?:vẫn\s+)?là)\s+([^.,;!?]+)",
                    re.IGNORECASE,
                ),
                0.95,
            ),
            (
                re.compile(
                    r"(?:giờ\s+|hiện\s+)?(?:mình\s+|tôi\s+)?chuyển\s+sang(?:\s+làm)?\s+(?!sống\b|ở\b)([^.,;!?]+)",
                    re.IGNORECASE,
                ),
                0.93,
            ),
            (
                re.compile(
                    r"(?:(?:mình|tôi)\s+(?:đang\s+|vẫn\s+|hiện\s+)?|(?:^|\s)và\s+(?:đang\s+|vẫn\s+|hiện\s+)?)làm(?:\s+nghề|\s+công việc)?\s+([^.,;!?]+)",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            (
                re.compile(
                    r"(?:^|[:]\s*)nghề\s+(?!nghiệp\b|cũ\b|mới\b|hiện\b|của\b)([^.,;!?]+)",
                    re.IGNORECASE,
                ),
                0.90,
            ),
            # Lowercase Vietnamese role or explicit English role after subject "mình/tôi là ..." (never "của mình là ...")
            (
                re.compile(
                    r"(?:^|[.,;:\s])(?<!của\s)(?:[Mm]ình|[Tt]ôi)\s+(?:hiện\s+|vẫn\s+)?là\s+([a-zà-ỹ][\wÀ-ỹ\s/+-]{2,45}|[A-Z][\w\s/+-]{2,45})"
                ),
                0.86,
            ),
        )
        for idx, (pat, base_conf) in enumerate(patterns):
            m = pat.search(clause)
            if not m:
                continue
            raw_cand = m.group(1)
            # For pattern "mình là <X>", avoid confusing capitalized personal names with professions
            if idx == 4 and raw_cand and raw_cand[0].isupper() and not _ENGLISH_ROLE_HINT_RE.search(raw_cand):
                continue
            cand = _clean_profession(raw_cand)
            if not cand:
                continue
            if any(loc.casefold() == cand.casefold() for loc, _ in find_known_locations(cand)):
                continue
            chosen = (cand, _sentence_confidence(clause, base_conf))
            break
    return chosen


def _extract_response_style(sentence: str) -> tuple[str, float] | None:
    """Extract desired assistant response style concisely."""

    if not (_STYLE_CUE_RE.search(sentence) and _STYLE_PREF_RE.search(sentence)):
        return None
    if re.search(r"\b(nhớ lại|nhắc lại|hỏi lại)\b", sentence, re.IGNORECASE) and not re.search(
        r"\b(ngắn gọn|3 bullet|bullet ngắn|ví dụ thực)\b", sentence, re.IGNORECASE
    ):
        return None

    traits: list[str] = []
    low = sentence.casefold()
    if "ngắn gọn" in low:
        traits.append("ngắn gọn")
    elif "ngắn" in low and "bullet" not in low:
        traits.append("ngắn gọn")
    if "3 bullet" in low:
        traits.append("3 bullet ngắn")
    elif "bullet" in low:
        traits.append("bullet ngắn")
    if "rõ ý" in low:
        traits.append("rõ ý")
    if "có cấu trúc" in low or "gọn, có cấu trúc" in low:
        traits.append("có cấu trúc")
    if "ví dụ thực chiến" in low:
        traits.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in low:
        traits.append("có ví dụ thực tế")
    elif "ví dụ số liệu" in low:
        traits.append("có ví dụ số liệu")
    if "trade-off" in low:
        traits.append("ưu tiên so sánh trade-off")

    if traits:
        return ", ".join(traits), _sentence_confidence(sentence, 0.90)

    # General fallback for unseen style instructions (e.g. "trả lời chi tiết bằng tiếng Anh")
    m = re.search(
        r"(?:style trả lời(?:\s+(?:mình|tôi) thích)?\s*(?:là|:)|(?:trả lời|giải thích)\s+(?:theo dạng\s+|thành\s+)?)([^.!?]{4,80})",
        sentence,
        re.IGNORECASE,
    )
    if m:
        phrase = normalize_text(m.group(1)).strip(" .,:;!?")
        if (
            phrase
            and not _QUESTION_CUE_RE.search(phrase)
            and not re.match(r"^(?:mình|tôi|của mình|có phần|như thế|ở đây)\b", phrase, re.IGNORECASE)
        ):
            return phrase, _sentence_confidence(sentence, 0.82)
    return None


def _extract_interests(sentence: str) -> tuple[str, float] | None:
    """Extract technical/topic interests from declarative user sentences using general syntax rules."""

    if _THIRD_PERSON_SUBJECT_RE.search(sentence):
        return None
    if re.search(
        r"\b(?:không thích|thích\s+(?:cách|kiểu|câu trả lời|style|ăn|uống|hơn là|so sánh|nói|nghe|đi|làm|xem|đọc|tin\s+này|bài\s+này|điều\s+này|việc\s+này))\b",
        sentence,
        re.IGNORECASE,
    ):
        return None
    # Skip sentences purely praising a format/tool with "vì dễ ..." commentary
    if re.search(r"\bthích\b[^.!?]+\bvì\s+(?:dễ|nó\s+giúp|giống)\b", sentence, re.IGNORECASE):
        return None

    m = re.search(
        r"(?:mình|tôi)\s+(?:đang\s+|vẫn\s+)?(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|thích)\s+([^.!?]+)",
        sentence,
        re.IGNORECASE,
    )
    if not m:
        return None

    raw = normalize_text(m.group(1))
    # Stop at trailing reason/style/time adverbials
    raw = re.split(
        r"\b(?:và cách\s+|vì\b|nên\b|khi\b|để\b|trong\s+\w+\s+này\b)",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    raw = raw.strip(" .,:;!?")
    if not raw or len(raw) < 2:
        return None
    # Filter out general action-verb phrases rather than topic nouns
    if re.match(r"^(?:chạy|nghe|đi|nói|làm|hơn là|so sánh|trong\s+|xem\s+|đọc\s+)\b", raw, re.IGNORECASE):
        return None
    return raw, _sentence_confidence(sentence, 0.85)


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract candidate profile facts along with heuristic confidence scores in [0, 1].

    Supports Bonus B1 (confidence threshold) while powering `extract_profile_updates`.
    """

    results: dict[str, tuple[str, float]] = {}
    sentences = split_sentences(normalize_text(message))

    for sent in sentences:
        if _is_question_or_recall_prompt(sent):
            continue

        # 1. Name (skip 3rd-person subjects)
        if not _THIRD_PERSON_SUBJECT_RE.search(sent):
            matched_name = False
            for pat in _NAME_PATTERNS:
                m = pat.search(sent)
                if m:
                    name = _clean_extracted_name(m.group(1))
                    if name and len(name) >= 2:
                        results["name"] = (name, _sentence_confidence(sent, 0.96))
                        matched_name = True
                        break
            if not matched_name:
                m_intro = _INTRO_NAME_RE.search(sent)
                if m_intro and not _ENGLISH_ROLE_HINT_RE.search(m_intro.group(1)):
                    name = _clean_extracted_name(m_intro.group(1))
                    if name and len(name.split()) >= 2:
                        results["name"] = (name, _sentence_confidence(sent, 0.90))

        # 2. Location
        loc = _extract_location(sent)
        if loc:
            results["location"] = loc

        # 3. Profession
        prof = _extract_profession(sent)
        if prof:
            results["profession"] = prof

        # 4. Response style
        style = _extract_response_style(sent)
        if style:
            if "response_style" in results:
                prev_val, prev_conf = results["response_style"]
                results["response_style"] = (
                    _merge_style_preferences(prev_val, style[0]),
                    max(prev_conf, style[1]),
                )
            else:
                results["response_style"] = style

        # 5. Favorite drink
        if not _THIRD_PERSON_SUBJECT_RE.search(sent):
            for pat in _DRINK_PATTERNS:
                m = pat.search(sent)
                if m:
                    drink = normalize_text(m.group(1)).strip(" .,:;!?")
                    if drink and len(drink) >= 2 and drink.casefold() not in {"gì", "nước"}:
                        results["favorite_drink"] = (drink, _sentence_confidence(sent, 0.92))
                        break

        # 6. Favorite food
        if not _THIRD_PERSON_SUBJECT_RE.search(sent):
            for pat in _FOOD_PATTERNS:
                m = pat.search(sent)
                if m:
                    food = normalize_text(m.group(1)).strip(" .,:;!?")
                    if food and len(food) >= 2 and food.casefold() != "gì":
                        results["favorite_food"] = (food, _sentence_confidence(sent, 0.92))
                        break

        # 7. Pet
        if not _THIRD_PERSON_SUBJECT_RE.search(sent):
            for pat in _PET_PATTERNS:
                m = pat.search(sent)
                if m:
                    pet = normalize_text(m.group(1)).strip(" .,:;!?")
                    if pet and len(pet) >= 2 and pet.casefold() != "con gì":
                        results["pet"] = (pet, _sentence_confidence(sent, 0.92))
                        break

        # 8. Interests
        interests = _extract_interests(sent)
        if interests:
            if "interests" in results:
                prev_val, prev_conf = results["interests"]
                results["interests"] = (
                    _merge_comma_items(prev_val, interests[0]),
                    max(prev_conf, interests[1]),
                )
            else:
                results["interests"] = interests

    return results


def extract_profile_updates(message: str, min_confidence: float = DEFAULT_EXTRACTION_CONFIDENCE) -> dict[str, str]:
    """Convert raw user text into stable profile facts meeting `min_confidence`."""

    scored = extract_profile_updates_with_confidence(message)
    return {
        key: value
        for key, (value, confidence) in scored.items()
        if confidence >= min_confidence
    }


def _condense_text(text: str, max_chars: int = 110) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def summarize_messages(
    messages: list[dict[str, str]],
    max_items: int = 6,
    *,
    min_confidence: float = DEFAULT_EXTRACTION_CONFIDENCE,
) -> str:
    """Create a bounded, fact-preserving compact summary of older messages."""

    if not messages:
        return ""

    pinned_facts: dict[str, str] = {}
    highlights: list[str] = []
    seen_highlights: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "summary":
            for raw_line in str(msg.get("content", "")).splitlines():
                line = normalize_text(raw_line)
                if not line or line.startswith("[Summary]"):
                    continue
                if line.startswith("Facts:"):
                    for part in line[len("Facts:") :].split(";"):
                        if ":" in part:
                            lbl, val = part.split(":", 1)
                            key = _LABEL_TO_FIELD.get(normalize_text(lbl).casefold())
                            if key and normalize_text(val):
                                pinned_facts[key] = normalize_text(val)
                    continue
                bullet = line.lstrip("-• ").strip()
                if bullet:
                    dedup_key = bullet[:48].casefold()
                    if dedup_key not in seen_highlights:
                        seen_highlights.add(dedup_key)
                        highlights.append(bullet)
            continue

        if role == "user":
            extracted = extract_profile_updates(content, min_confidence=min_confidence)
            for k, v in extracted.items():
                if k == "interests" and pinned_facts.get(k):
                    pinned_facts[k] = _merge_comma_items(pinned_facts[k], v)
                elif k == "response_style" and pinned_facts.get(k):
                    pinned_facts[k] = _merge_style_preferences(pinned_facts[k], v)
                else:
                    pinned_facts[k] = v

        if role == "assistant" and content.startswith(("Mình đã ghi nhận", "Đã ghi nhận thông tin:")):
            continue

        sentences = split_sentences(content)
        snippet = _condense_text(sentences[0] if sentences else content, max_chars=110)
        entry = f"{role}: {snippet}"
        dedup_key = entry[:48].casefold()
        if dedup_key not in seen_highlights:
            seen_highlights.add(dedup_key)
            highlights.append(entry)

    kept_highlights = highlights[-max(1, max_items) :]

    parts: list[str] = ["[Summary]"]
    if pinned_facts:
        fact_pairs = [
            f"{PROFILE_FIELDS.get(k, k)}: {pinned_facts[k]}"
            for k in PROFILE_FIELDS
            if k in pinned_facts
        ]
        if fact_pairs:
            parts.append("Facts: " + "; ".join(fact_pairs))
    for item in kept_highlights:
        parts.append(f"- {item}")

    return "\n".join(parts)


@dataclass
class CompactMemoryManager:
    """Per-thread compact memory manager for long conversations."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    min_confidence: float = DEFAULT_EXTRACTION_CONFIDENCE

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, entry: dict[str, object]) -> int:
        summary_tokens = estimate_tokens(str(entry["summary"]))
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        msg_tokens = sum(estimate_tokens(m["content"]) for m in messages)
        return summary_tokens + msg_tokens

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message to `thread_id` and compact older messages if threshold is exceeded."""

        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        if self._thread_tokens(entry) > self.threshold_tokens and len(messages) > keep:
            split_idx = len(messages) - keep if keep > 0 else len(messages)
            older = messages[:split_idx]
            recent = messages[split_idx:]
            if older:
                to_summarize: list[dict[str, str]] = []
                existing_summary = str(entry["summary"])
                if existing_summary:
                    to_summarize.append({"role": "summary", "content": existing_summary})
                to_summarize.extend(older)
                entry["summary"] = summarize_messages(
                    to_summarize,
                    min_confidence=self.min_confidence,
                )
                entry["messages"] = recent
                entry["compactions"] = int(entry["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        """Return per-thread state with keys `messages`, `summary`, and `compactions`."""

        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(entry["summary"]),
            "compactions": int(entry["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return number of compactions executed for `thread_id`."""

        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])


_FIELD_QUERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "name",
        re.compile(
            r"\b(tên gì|tên mình|tên của mình|tên tôi|mình là ai|là ai|nhắc ngắn gọn tên|nhắc lại giúp mình[:\s]+tên|nhắc lại giúp mình tên|tóm tắt.*tên|my name)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "location",
        re.compile(
            r"\b(ở đâu|nơi ở|nơi mình đang sống|đang sống ở đâu|sống ở .* không|còn ở .* không|where do i live)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "profession",
        re.compile(
            r"\b(nghề gì|làm nghề|nghề nghiệp|nghề hiện tại|công việc hiện tại|my job|profession)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "response_style",
        re.compile(
            r"\b(style trả lời|kiểu trả lời|cách trả lời|trả lời như thế nào|response style)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "interests",
        re.compile(
            r"\b(mối quan tâm|quan tâm chính|sở thích|interests)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "favorite_drink",
        re.compile(
            r"\b(đồ uống|uống gì|favorite drink)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "favorite_food",
        re.compile(
            r"\b(món ăn|món ruột|ăn gì|favorite food)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "pet",
        re.compile(
            r"\b(nuôi con gì|thú cưng|con gì|pet)\b",
            re.IGNORECASE,
        ),
    ),
)

_SUMMARY_QUERY_RE = re.compile(
    r"\b(tóm tắt(?: ngắn)? về mình|mô tả(?: ngắn gọn)? mình là ai|bạn nhớ gì về mình|nhớ những gì về mình)\b",
    re.IGNORECASE,
)


def is_recall_query(message: str) -> bool:
    """Return True if the user message is asking the agent to recall stored information."""

    text = normalize_text(message)
    if not text:
        return False
    if "?" in text:
        return True
    if _QUESTION_CUE_RE.search(text):
        return True
    if _SUMMARY_QUERY_RE.search(text):
        return True
    if _RECALL_IMPERATIVE_RE.search(text) and not _has_explicit_fact_declaration(text):
        return True
    return False


def detect_requested_fields(message: str) -> list[str]:
    """Identify which `PROFILE_FIELDS` keys a recall question is asking about."""

    text = normalize_text(message)
    requested: list[str] = []
    for field_key, pattern in _FIELD_QUERY_PATTERNS:
        if pattern.search(text) and field_key not in requested:
            requested.append(field_key)

    if not requested and _SUMMARY_QUERY_RE.search(text):
        requested = list(PROFILE_FIELDS.keys())
    return requested


def format_fact_answer(message: str, facts: dict[str, str], *, updated_fields: list[str] | None = None) -> str:
    """Build a concise, deterministic Vietnamese reply from known facts."""

    if is_recall_query(message):
        requested = detect_requested_fields(message)
        if not requested and facts:
            requested = [k for k in PROFILE_FIELDS if k in facts]

        found_parts: list[str] = []
        missing_labels: list[str] = []
        for key in requested:
            label = PROFILE_FIELDS.get(key, key)
            val = facts.get(key)
            if val:
                found_parts.append(f"{label}: {val}")
            else:
                missing_labels.append(label.lower())

        if found_parts:
            summary = "; ".join(found_parts) + "."
            if missing_labels and len(missing_labels) <= 3:
                return f"Thông tin hiện tại của bạn — {summary} (Chưa có thông tin về {', '.join(missing_labels)}.)"
            return f"Thông tin hiện tại của bạn — {summary}"

        return "Mình chưa có thông tin đó trong bộ nhớ phiên hiện tại."

    if updated_fields:
        labels = [PROFILE_FIELDS.get(k, k) for k in updated_fields]
        return f"Đã ghi nhận thông tin: {', '.join(labels)}."
    return "Mình đã ghi nhận nội dung bạn chia sẻ trong phiên này."

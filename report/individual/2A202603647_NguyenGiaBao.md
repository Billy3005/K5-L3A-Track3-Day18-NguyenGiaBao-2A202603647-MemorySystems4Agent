# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Gia Bảo
- **MSSV:** 2A202603647
- **Link repo:** `https://github.com/Billy3005/K5-L3A-Track3-Day18-NguyenGiaBao-2A202603647-MemorySystems4Agent`
- **Commit code đã chạy:** `a36f8e1` (toàn bộ code trong `lab/src/`, test trong `lab/tests/student/` và 4 file log trong `lab/results/` được chạy trực tiếp trên commit này; gốc đề bài: `fab9df1`).
- **Môi trường thực tế:** Windows (win32), Python `3.13.5`, `pytest 8.4.2`, chạy hoàn toàn **offline** (không cần API key, GPU hay cơ sở dữ liệu ngoài).
- **Lệnh cài đặt và tái hiện từ root repo:**

```powershell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc ba lớp bộ nhớ và tách biệt phạm vi

Hệ thống tách bạch ba lớp bộ nhớ với vai trò và vòng đời độc lập:

1. **Short-term / Within-session memory:**
   - Trong `BaselineAgent` (`lab/src/agent_baseline.py`), mỗi phiên lưu toàn bộ danh sách tin nhắn `SessionState.messages` trên RAM, khóa theo `self._session_key(user_id, thread_id) = f"{user_id}::{thread_id}"`. Baseline không đọc/ghi `User.md`, nhớ trong cùng thread (kể cả đính chính trong thread), quên hoàn toàn ở thread mới (`memory_file_size == 0`, `compaction_count == 0`).
2. **Persistent user profile (`User.md`):**
   - Triển khai qua `UserProfileStore` trong `lab/src/memory_store.py`.
   - Ánh xạ từng người dùng tới file riêng `<root_dir>/<safe_id>/User.md` qua `path_for(user_id)`.
   - **Bảo vệ đường dẫn & chống đụng độ đa nền tảng:** `path_for` từ chối ngay `user_id` rỗng hoặc chứa ký tự nguy hiểm (`..`, `/`, `\`, `:`, `\x00`) bằng `ValueError`; chặn trùng tên thiết bị dành riêng của Windows (`CON`, `PRN`, `AUX`, `NUL`, `COM1..9`, `LPT1..9`); và chỉ giữ nguyên tên thư mục khi `user_id` thuần chữ thường ASCII `[a-z0-9_-]`. Mọi ID có chữ hoa, khoảng trắng, dấu chấm hoặc ký tự Unicode (ví dụ `"Alice"` vs `"alice"`, `"user a"` vs `"user_a"`, `"a.b"` vs `"a_b"`) đều gắn hậu tố 8 ký tự SHA-256 trên chuỗi NFC gốc nên **không bao giờ ghi đè nhau trên Windows NTFS**, rồi kiểm tra cuối bằng `target.resolve().is_relative_to(root_dir.resolve())`.
   - **CRUD & định dạng hồ sơ:** `read_text` trả chuỗi rỗng nếu chưa có file; `write_text` tạo thư mục cha và ghi UTF-8; `edit_text` thay đúng **một lần xuất hiện đầu tiên** (`replace(..., 1)`) và trả `bool`; `upsert_facts` dùng `parse_profile_markdown` và `render_profile_markdown` lưu dạng Markdown có cấu trúc (`# User Profile: <user_id>` kèm `- <Label>: <value>` theo `PROFILE_FIELDS`).
3. **Per-thread compact memory (`CompactMemoryManager`):**
   - Triển khai trong `lab/src/memory_store.py` với `append`, `context`, `compaction_count` và `summarize_messages`.
   - Mỗi thread lưu độc lập `{"messages", "summary", "compactions"}`. Khi tổng token ước lượng (`estimate_tokens(summary) + sum(estimate_tokens(m["content"]))`) vượt `threshold_tokens` **và** `len(messages) > keep_messages`, manager tách `older` và `recent`, truyền `summary` cũ + `older` cùng `min_confidence` vào `summarize_messages`, giữ nguyên vẹn `recent` đúng thứ tự và tăng `compactions` thêm 1.
   - **Bảo toàn fact qua nhiều lần nén:** `summarize_messages` tách dòng `Facts:` ghim các fact ổn định đã trích được (kế thừa từ `summary` cũ và cập nhật theo `older`), cộng tối đa `max_items = 6` bullet tóm tắt ngắn (≤ 110 ký tự, khử trùng lặp, bỏ câu xác nhận boilerplate của assistant). Nhờ vậy fact sớm không bị mất sau nhiều lần nén trong khi summary vẫn có kích thước bị chặn trên.

### 2. Estimator dùng chung và quy trình đếm token

- `estimate_tokens(text)` trong `lab/src/memory_store.py` chuẩn hóa chuỗi bằng `vi_text.normalize_text` (Unicode NFC + gộp khoảng trắng): trả `0` cho chuỗi rỗng/trắng và `int((len(cleaned) + 3) // 4)` cho văn bản có nội dung.
- Cả `BaselineAgent`, `AdvancedAgent`, `CompactMemoryManager` và `benchmark.py` đều dùng chung đúng một hàm:
  - `token_usage(thread_id)`: tổng `estimate_tokens(user_msg) + estimate_tokens(assistant_reply)` qua các lượt.
  - `prompt_token_usage(thread_id)`:
    - Baseline: cộng tổng `estimate_tokens` của toàn bộ `session.messages` (lịch sử trước đó + tin nhắn user hiện tại đúng 1 lần) tại mỗi lượt.
    - Advanced (`_estimate_prompt_context_tokens`): cộng `estimate_tokens(profile_text) + estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in recent_messages)` sau khi append tin nhắn user hiện tại vào compact memory (không đếm đôi tin nhắn hiện tại).

### 3. Trích xuất fact tổng quát, xử lý correction, lọc nhiễu và tách user/thread

- `extract_profile_updates(message, min_confidence=0.7)` (xây trên `extract_profile_updates_with_confidence`) dựa trên quy tắc cú pháp tiếng Việt/Anh tổng quát kết hợp `vi_text.split_sentences` và `vi_text.find_known_locations`:
  - **Bỏ câu hỏi (cả có và không có dấu `?`) và yêu cầu recall:** `_is_question_or_recall_prompt` nhận diện cấu trúc nghi vấn (`tên gì`, `ở đâu`, `có đang sống ở ... không`, `cho mình biết ... không`, …) và mệnh lệnh yêu cầu nhắc lại khi không chứa khai báo giá trị cụ thể.
  - **Lọc chủ ngữ ngôi thứ 3, nhiễu và câu đùa:** `_THIRD_PERSON_SUBJECT_RE` chặn mệnh đề nói về người/tổ chức khác (`bạn thân mình`, `đồng nghiệp mình`, `công ty mình`, `anh ấy`, …) để không ghi đè hồ sơ của chính người dùng. `_LOCATION_NOISE_RE` và `_PROFESSION_NOISE_RE` tách câu theo mệnh đề để loại trừ nơi đi họp/du lịch/văn phòng/quá khứ và các biến thể câu đùa (`chỉ là câu đùa`, `đùa thôi`, `nói vui`, `nói chơi`, `hay chuyển sang`).
  - **Hỗ trợ dữ liệu ngoài dataset:** trích xuất tên tiếng Việt tới 6 chữ, tên nước ngoài có dấu gạch nối (`Jean-Luc Picard`), địa danh ngoài `KNOWN_LOCATIONS` (kể cả cấu trúc `"chuyển tới/đến <địa danh>"`, loại bỏ sạch dấu câu cuối), và nghề nghiệp theo cả cấu trúc `"làm <nghề>"`, `"và làm <nghề>"` lẫn `"mình là <nghề>"` (loại trừ nhầm lẫn với `"của mình là ..."`).
  - **Tách người dùng và thread:** `AdvancedAgent` luôn đọc trực tiếp `self.profile_store.read_facts(user_id)` từ đĩa (không phụ thuộc cache RAM) và namespace khóa compact memory theo `f"{user_id}::{thread_id}"`.

---

## Hai bảng benchmark CP4

Số liệu dưới đây được trích nguyên văn từ log chạy thật [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt).

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 3311              | 14562                   | 0.00                 | 1.00             | 0                     | 0           |
| Advanced | 3673              | 24738                   | 1.00                 | 5.00             | 460                   | 0           |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 2758              | 22680                   | 0.00                 | 1.00             | 0                     | 0           |
| Advanced | 2847              | 8845                    | 1.00                 | 5.00             | 340                   | 12          |

### Định nghĩa phép đo và giao thức benchmark

- **Chuẩn hóa & chấm Cross-session recall (`recall_points` trong `lab/src/benchmark.py`):** chuẩn hóa câu trả lời và từng chuỗi kỳ vọng về Unicode `NFC` + `casefold()`. `expected` rỗng → `0.0`; khớp hết → `1.0`; khớp một phần → `0.5`; không khớp → `0.0`.
- **Công thức `heuristic_quality(answer, expected)` trong thang `[0.0, 5.0]`:**
  $$\text{quality} = \min\big(5.0,\ \text{coverage} + \text{directness} + \text{conciseness}\big)$$
  - `coverage` ($0 \rightarrow 3.5$): $3.5 \times \frac{\text{số chuỗi expected khớp}}{\text{tổng số chuỗi expected}}$ ($0.0$ nếu `expected` rỗng).
  - `directness` ($0 \rightarrow 1.0$):
    - Khi `expected` khác rỗng và không khớp chuỗi nào (`hits == 0`): câu từ chối trung thực (`chưa có thông tin`, `không biết`, … dài $\ge 8$ ký tự) nhận `0.5`; câu trả lời sai/bịa tự tin nhận `0.0` (đảm bảo **từ chối trung thực `1.0` luôn cao điểm hơn bịa sai `0.5`**).
    - Khi `hits > 0` (hoặc `expected` rỗng): `1.0` nếu dài $\ge 12$ ký tự và không phải fallback; `0.5` nếu dài $\ge 8$ ký tự; còn lại `0.25`.
  - `conciseness` ($0 \rightarrow 0.5$): `0.5` nếu $1 \le \text{estimate\_tokens(answer)} \le 120$; `0.25` nếu dài hơn 120 token; chuỗi rỗng trả thẳng `0.0`.
  - *Phạm vi phép đo:* đây là heuristic xác định cho chế độ offline, **không phải** đánh giá ngữ nghĩa của LLM thật (LLM-as-a-judge).
- **Giao thức & lặp lại:** sau mỗi conversation trên `train_thread`, từng câu trong `recall_questions` được hỏi ngay trên một `recall_thread` mới hoàn toàn (không truyền `expected_contains` vào agent). Toàn bộ token, prompt token và compaction được cộng đủ trên cả training và recall threads. Mỗi suite dùng một `tempfile.TemporaryDirectory` riêng qua `dataclasses.replace(config, state_dir=...)`. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho output giống nhau từng byte (`deterministic=True`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả và đánh đổi (trade-off)

- **Recall bền vững qua instance mới:** Baseline đạt `0.00` ở cả hai suite vì mỗi câu recall nằm trên thread mới; Advanced đạt `1.00` (14/14 câu ở Standard và 3/3 câu ở Stress) nhờ lưu `User.md` trên đĩa và xử lý đúng correction (`Đà Nẵng → Huế`, `backend engineer → MLOps engineer` ở Standard; `Huế → Đà Nẵng` và bỏ nhiễu `Hà Nội`, `product manager` ở Stress).
- **Tại sao Advanced tốn prompt token hơn Baseline ở hội thoại ngắn (Standard):**
  - Mỗi conversation ở Standard ngắn (~10 lượt) nên chưa chạm ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`).
  - Mỗi lượt của Advanced đều nạp thêm `User.md` (~110 token) vào prompt, khiến tổng prompt tokens qua 115 lượt là `24,738` so với `14,562` của Baseline (**tăng +69.9%**). `Agent tokens only` của Advanced (`3,673`) cũng cao hơn Baseline (`3,311`) vì câu trả lời recall đầy đủ thông tin dài hơn câu từ chối ngắn của Baseline.
- **Tác động của compact memory ở hội thoại dài (Stress):**
  - Ở Stress (16 lượt dài + 3 lượt recall), lịch sử Baseline phình tuyến tính theo từng lượt làm tổng prompt token tăng bậc hai ($O(N^2)$) lên `22,680` tokens.
  - Advanced kích hoạt **12 lần compaction**, giữ `User.md` (`340 bytes`) + `summary` bị chặn kích thước + tối đa 4 message gần nhất, đưa tổng prompt token xuống còn `8,845` tokens (**giảm 61.0% so với Baseline**) trong khi vẫn giữ recall `1.00`.
- **Tăng trưởng bộ nhớ, rủi ro fact sai và giới hạn offline:**
  - `Memory growth` tăng lên `460 bytes` (Standard) và `340 bytes` (Stress) (ghi chuẩn hóa UTF-8 LF nên nhất quán tuyệt đối giữa Windows và Linux). Nếu không kiểm soát ngưỡng tin cậy hoặc cơ chế dọn dẹp theo thời gian, file hồ sơ sẽ phình dần theo số phiên và kéo chi phí prompt tăng đều ở mọi lượt sau.
  - Trích xuất bằng rule heuristic có thể sót các cách diễn đạt ẩn dụ hoặc mỉa mai phức tạp; còn `summarize_messages` nén các đoạn tin tức dài xuống 6 bullet ngắn (≤ 110 ký tự) nên có thể làm rơi các con số chi tiết phụ nếu không được ghim vào `Facts:`.
  - Chấm recall bằng so khớp chuỗi con chưa đủ đánh giá tính nhất quán ngữ nghĩa nếu không kèm kiểm tra phủ định giá trị cũ (như test correction), và `estimate_tokens` (`len/4`) chỉ là xấp xỉ, không thay thế tokenizer BPE hay hóa đơn API thật.

### 2. Test cá nhân, bằng chứng và các lỗi thực tế đã phát hiện & sửa

- **Bằng chứng chạy test:**
  - Autograder core: `27 passed` — [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt).
  - Test cá nhân + bonus: `7 passed` — [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt).
  - Toàn bộ suite (hạ tầng + frozen + autograder + student): `54 passed`, `FROZEN OK: 39/39`.
- **Các test trong [`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py):**
  1. `test_user_markdown_read_write_edit`: kiểm tra CRUD `User.md`, `edit_text` thay đúng 1 lần, trả `False` khi không khớp, tách user kể cả phân biệt hoa/thường trên Windows (`"Alice"` vs `"alice"`), đọc lại qua instance mới và từ chối path traversal (`../escape`).
  2. `test_compact_trigger`: kiểm tra ngưỡng nén thấp kích hoạt `compactions >= 2`, giữ chính xác `recent messages`, bảo toàn fact sớm trong `summary` và cô lập thread khác.
  3. `test_cross_session_recall`: dùng dữ liệu ngoài dataset (`Nguyễn Hoàng Minh Gia Bảo`, `Quy Nhơn`, `data scientist`) xác nhận Baseline quên ở thread mới (`memory_file_size == 0`) còn Advanced nhớ sau khi khởi tạo instance mới.
  4. `test_compact_reduces_prompt_load_on_long_thread`: so trực tiếp Baseline vs Advanced qua 26 lượt dài trên cùng input, xác nhận `advanced.compaction_count > 0`, `advanced.prompt_token_usage < baseline.prompt_token_usage` và vẫn recall được fact sớm.
  5. `test_unseen_correction_and_noise_outside_dataset`: kiểm tra tên nước ngoài có dấu gạch nối (`Jean-Luc Picard`), địa danh mới không dấu chấm (`Sapa → Phú Quốc → Đắk Lắk`), nghề mới (`bác sĩ nhi khoa → giảng viên đại học`), chặn ngôi thứ 3 (`Bạn thân mình đang sống ở London.`), câu đùa (`đùa thôi`, `nói vui`), câu hỏi không dấu `?` (`Cho mình biết mình có đang sống ở Đà Nẵng không`), tách hai user dùng chung `thread_id`, và kiểm tra `heuristic_quality` chấm từ chối trung thực cao hơn bịa sai.
  6. Hai test đối chứng định lượng cho Bonus B1 và B2.
- **Các lỗi thực tế đã phát hiện và sửa trong quá trình kiểm thử & phản biện:**
  - *Lỗi 1:* Regex tên ban đầu không khớp `"Mình"` viết hoa đầu câu; và câu hỏi recall không có dấu `?` (`"Nhắc lại giúp mình: ... nghề nghiệp hiện tại..."`) khớp nhầm vào pattern nghề nghiệp tạo giá trị `"nghiệp hiện"`. Đã sửa nhận diện hoa/thường đầu câu và bộ lọc câu hỏi/recall không dấu `?`, đưa recall lên `1.00`.
  - *Lỗi 2:* Khi kiểm thử phản biện ngoài dataset phát hiện: (a) trên Windows NTFS `"Alice"` và `"alice"` ghi đè cùng file; (b) địa danh mới dính dấu chấm cuối câu (`'Phú Quốc.'`), bỏ sót `"chuyển tới Phú Quốc"` và bị ngôi thứ 3/câu đùa ghi đè; (c) pattern `"mình là ..."` khớp nhầm `"của mình là trà xanh"` thành nghề nghiệp. Đã sửa triệt để bằng hash phân biệt hoa/thường trong `path_for`, loại bỏ dấu câu cuối địa danh, bộ lọc ngôi thứ 3 `_THIRD_PERSON_SUBJECT_RE`, mở rộng lọc câu đùa và negative lookbehind `(?<!của\s)` cho pattern nghề nghiệp.
  - *Lỗi 3:* Ở Bonus B2, bộ đếm `step` lưu trên RAM bị reset về `0` sau khi khởi tạo lại `AdvancedAgent`, làm `age` bị âm và vô hiệu hóa decay. Đã chuyển sang lưu `<!-- meta:__global__:step=N -->` trực tiếp trong `User.md` và xác nhận decay hoạt động chuẩn qua restart.

---

## Bonus và tự đánh giá

### Bonus đã thực hiện (log: [`lab/results/bonus-b1-b2.txt`](../../lab/results/bonus-b1-b2.txt))

- **B1 — Confidence threshold có tác dụng (`+3/3`):**
  - `extract_profile_updates_with_confidence` gán độ tin cậy cao (`0.85–0.96`) cho câu khẳng định rõ ràng và hạ xuống `0.45` cho câu phỏng đoán (`Có lẽ...`, `Hình như...`, `Chắc là...`). Ngưỡng `config.confidence_threshold` được truyền đồng bộ vào cả `AdvancedAgent` (ghi `User.md`) lẫn `CompactMemoryManager` / `summarize_messages`.
  - **Đối chứng định lượng trước/sau** trên chuỗi 6 lượt trộn 3 fact khẳng định (`Minh Anh`, `Cần Thơ`, `kỹ sư phần mềm`) + 3 câu phỏng đoán (`Đà Lạt`, `quản lý dự án`, `trà xanh`) trong `test_bonus_b1_confidence_threshold_effect`:

| Cấu hình | Fact đúng được giữ | Ghi sai do phỏng đoán (False writes) | Kích thước `User.md` | Kết quả hồ sơ |
|---|---:|---:|---:|---|
| `confidence_threshold = 0.7` (mặc định) | 3 / 3 | **0 / 3** | **131 bytes** | Giữ nguyên `Cần Thơ`, `kỹ sư phần mềm`; chặn `trà xanh` |
| `confidence_threshold = 0.3` (đối chứng) | 1 / 3 | **3 / 3** | 167 bytes (+27.5%) | Bị ghi đè thành `Đà Lạt`, `quản lý dự án`, thêm `trà xanh` |

- **B2 — Memory decay có kiểm soát (`+3/3`):**
  - Lưu bền vững bộ đếm bước toàn cục (`<!-- meta:__global__:step=N -->`) và `(last_step, mentions)` của từng fact trong `User.md`; `decay_stale_facts` loại các fact quá hạn (`current_step - last_step > max_age_steps`) có số lần nhắc `< min_mentions_to_pin`, bảo vệ trường cốt lõi (`protected_fields=("name",)`), và chỉ chạy ở lượt không phải recall để câu hỏi recall không tự xóa fact ngay trước khi trả lời.
  - **Đối chứng xác định qua restart instance** (`max_age_steps=3`, `min_mentions=2`, tổng 5 bước non-recall với restart giữa bước 3 và bước 4) trong `test_bonus_b2_controlled_memory_decay`:

| Chế độ | `step` sau restart | Fact còn trong `User.md` | Cross-session recall (3 trường: tên, nơi ở, đồ uống) | Kích thước `User.md` |
|---|---:|---|---|---:|
| `decay_enabled=True` | `5` (bền vững trên đĩa) | `name`, `location` (`favorite_drink` bị loại) | **2 / 3** (nhớ `Gia Bảo`, `Huế`; quên `trà đào`) | 184 bytes *(gồm metadata comment)* |
| `decay_enabled=False` (đối chứng) | `0` | `name`, `location`, `favorite_drink` | **3 / 3** (nhớ đủ cả `trà đào`) | 113 bytes |

  - **Đánh đổi & rủi ro:** Decay giúp ngăn fact nhất thời tích tụ mãi trong hồ sơ dài hạn, nhưng có hai mặt trái rõ rệt: (1) **nguy cơ quên fact ít nhắc mà vẫn còn đúng** (như đồ uống yêu thích hoặc dị ứng chỉ nói 1 lần ở phiên đầu), cần chính sách bảo vệ trường cốt lõi; (2) lưu metadata trực tiếp trong Markdown tạo chi phí cố định (~70–90 bytes), chỉ thực sự tiết kiệm dung lượng khi số lượng fact cũ bị dọn dẹp đủ lớn theo thời gian.
- **B3 — Live mode (`0/4`):** **Không thực hiện** trong bài nộp offline này (không dùng/commit API key hay chạy provider trả phí).

### Tự đánh giá theo Rubric

| Phần | Tiêu chí | Tự chấm | Bằng chứng |
|---|---|---:|---|
| Core | C1–C3 (CP1: estimator, CRUD/path/case-safe, compact) | 30 / 30 | `memory_store.py`, 11/11 test `cp1` + test cá nhân |
| Core | C4 (CP2: Baseline & counter) | 10 / 10 | `agent_baseline.py`, 2/2 test `cp2` |
| Core | C5–C6 (CP3: persistent recall, correction/nhiễu/isolation) | 25 / 25 | `agent_advanced.py`, 6/6 test `cp3` + test phản biện ngoài dataset |
| Core | C7–C8 (CP4: 6 chỉ số, protocol benchmark) | 20 / 20 | `benchmark.py`, 8/8 test `cp4`, 2 lần chạy khớp 100% |
| Core | C9–C10 (CP5: test cá nhân, báo cáo & log) | 15 / 15 | `test_agents.py`, `lab/results/*.txt`, báo cáo đầy đủ, `FROZEN OK` |
| **Tổng bắt buộc** | **C1–C10** | **100 / 100** | Hoàn thiện đầy đủ và tái hiện được 100% |
| Bonus | B1 (Confidence threshold) | +3 / 3 | Đối chứng định lượng 6 lượt (`0.7` vs `0.3`), truyền đồng bộ cả compact |
| Bonus | B2 (Memory decay) | +3 / 3 | Bền vững qua restart, đối chứng recall trực tiếp bật/tắt decay |
| Bonus | B3 (Live mode) | 0 / 4 | Không thực hiện |
| **Tổng bonus riêng** | **B1–B3** | **+6 / 10** | Tách riêng khỏi phần bắt buộc |

---

## AI, tài liệu tham khảo và khó khăn

- **Khai báo sử dụng AI:** Sử dụng trợ lý AI (Antigravity / Gemini) hỗ trợ rà soát yêu cầu đề, thiết kế quy tắc trích xuất tiếng Việt tổng quát, thực hiện phản biện/kiểm thử ẩn (adversarial testing) để tìm lỗi biên và hoàn thiện cấu trúc báo cáo. Toàn bộ mã nguồn và số liệu đều được chạy kiểm chứng trực tiếp cục bộ qua `check_frozen.py` (39/39), `pytest` (54/54), chạy `benchmark.py` hai lần độc lập để xác nhận khớp byte và kiểm tra trực tiếp file `User.md` + `summary` sinh ra.
- **Tài liệu tham khảo:** Các tài liệu chính thức của đề bài (`docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/SUBMISSION.md`) và các helper cho sẵn (`lab/src/vi_text.py`, `lab/src/config.py`, `lab/src/model_provider.py`).
- **Khó khăn và quyết định thiết kế có thể giải thích:**
  - Thách thức lớn nhất là xây dựng bộ trích xuất tiếng Việt đủ tổng quát cho dữ liệu hoàn toàn ngoài dataset (địa danh mới, tên dài/gạch nối, chủ ngữ ngôi thứ 3, câu hỏi không dấu `?`, biến thể câu đùa) mà không viết luật khớp cứng câu chữ dataset. Giải pháp tách mệnh đề kết hợp lọc chủ ngữ ngôi thứ 3, lọc câu hỏi/recall và lọc nhiễu theo ngữ nghĩa giúp xử lý gọn cả hai dataset lẫn bộ test phản biện.
  - Ở lớp compact memory, thiết kế summary hai tầng (`Facts:` ghim ổn định + tối đa 6 bullet rút gọn) cân bằng trực tiếp giữa độ chính xác recall qua nhiều lần nén và việc giảm mạnh tải prompt (-61.0% ở Stress benchmark).

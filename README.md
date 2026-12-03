# Lab 19 · Track 3 — Constraint Meeting Scheduler Environment & Verified Synthetic Dataset

**Thành viên thực hiện:** Trần Thanh Tùng (`2A202603418`, làm cá nhân) · **Ngày chạy:** 2026-12-03

Dự án xây dựng một environment lập lịch phòng họp có ràng buộc (`ScheduleEnv`) kèm verifier tự động (`verify_v2`) và bộ giải tham chiếu CSP (`solve_task`), sau đó dùng `gemini-3.1-flash-lite` chạy nhiều lượt để sinh, chấm, khử trùng và lọc một synthetic dataset phục vụ SFT (`data/accepted.jsonl`) và DPO/RL (`data/dpo_pairs.jsonl`).

---

## 1. Environment, Verifier & Reference Solution

- **Environment (`src/env.py` — `ScheduleEnv`):**
  - `reset(seed, difficulty)`: sinh ngẫu nhiên xác định một bài toán gồm phòng (`capacity`, `equipment`, `blocked_slots`), cuộc họp (`attendees`, `duration` 1–2 slot liên tiếp, `required_equipment`, `allowed_slots`) và ràng buộc liên cuộc họp (`before`, `no_overlap`).
  - `actions()` & `step(action)`: hỗ trợ `assign(meeting_id, room_id, slot)` và `unassign(meeting_id)` với ngân sách bước `max_steps = num_meetings + 4`.
  - `reference_solution()` (`src/solver.py` — `solve_task`): bộ giải backtracking CSP độc lập, chứng minh **100% task (`24/24` ở lô chính, `15 × 3` seed test ở `tests/`) đều có nghiệm hợp lệ** trước khi đưa vào sinh dữ liệu.
- **Verifier `v2` (`src/verifier.py` — `verify_v2`) kiểm tra những gì:**
  1. Parse nghiêm ngặt (`parse_actions_v2`): yêu cầu đúng một JSON object `{"actions": [...]}` duy nhất; từ chối output rỗng, JSON lỗi hoặc spam nhiều phương án cạnh tranh.
  2. Replay qua `ScheduleEnv.step`: chặn `bool` giả dạng `int`, ID không tồn tại, `assign` đè trùng `meeting_id` mà không `unassign`, và vượt `max_steps`.
  3. Kiểm tra toàn bộ lịch cuối: bao phủ đủ **100%** cuộc họp, trọn khoảng `[slot, slot + duration)` nằm trong `[0, num_slots)`, không chạm `blocked_slots`, nằm trong `allowed_slots`, đủ sức chứa/thiết bị, không trùng phòng ở bất kỳ slot nào (kể cả `slot + 1` với `duration=2`), và thỏa mọi ràng buộc `before` / `no_overlap`.

---

## 2. Tự thử lừa verifier (Red-team `v1` → `v2`)

Trước khi chạy chính thức, nhóm test [`tests/test_redteam.py`](tests/test_redteam.py) đã đóng vai model lười để thử **8 ca lách luật** lên verifier sơ khai `v1` (chỉ kiểm tra từng dòng `assign`, bỏ qua coverage/duration+1/ràng buộc chéo/đa phương án):

| Ca thử lừa (`tests/test_redteam.py`) | `v1` | `v2` | Cách `v2` vá |
|---|---|---|---|
| Lịch rỗng `{"actions": []}` hoặc xếp thiếu cuộc họp | Lọt (`PASS`) | Chặn (`incomplete_schedule`) | Bắt buộc có mặt đủ mọi `meeting_id` trong state cuối |
| Cuộc họp `duration=2` tràn cuối ngày (`slot + 2 > num_slots`) | Lọt (`PASS`) | Chặn (`slot_out_of_bounds`) | Kiểm tra toàn bộ khoảng `range(slot, slot + duration)` |
| `duration=2` giẫm vào `blocked_slots` tại `slot + 1` | Lọt (`PASS`) | Chặn (`blocked_slot`) | Chiếu mọi slot bị chiếm lên `blocked_slots` & `allowed_slots` |
| Vi phạm ràng buộc `before(M2, M1)` / `no_overlap` | Lọt (`PASS`) | Chặn (`before_violated` / `no_overlap_violated`) | Duyệt đầy đủ đồ thị ràng buộc liên cuộc họp |
| Spam nhiều khối JSON (`Plan A ... OR Plan B ...`) | Lọt (`PASS`) | Chặn (`multiple_json_payloads`) | Đếm tổng JSON payload top-level trong toàn văn bản |
| Gán trùng `meeting_id` để ghi đè ngầm trong 1 lượt | Lọt (`PASS`) | Chặn (`duplicate_assignment`) | Cấm `assign` lại `meeting_id` khi chưa `unassign` |
| Truyền `slot: true` (`bool` là subclass của `int`) / spam `max_steps` | Lỗi kiểu/lọt | Chặn (`invalid_slot_type` / `max_steps_exceeded`) | Từ chối `isinstance(slot, bool)` & giới hạn bước `step()` |

**Kiểm chứng trên dữ liệu sinh thật:** Khi chấm lại toàn bộ 96 lượt của lô chính bằng cả `v1` và `v2`, **`v1` cho qua 55 lượt nhưng `v2` chỉ chấp nhận 44 lượt** — phát hiện **`11` ca PASS giả ngoài thực tế** (`4` `disallowed_slot`, `3` `before_violated`, `2` `blocked_slot`, `1` `no_overlap_violated`, `1` `room_overlap`).

---

## 3. Thử nghiệm hiệu chỉnh (Pilot) & Số liệu Dataset cuối cùng

- **Model & cấu hình chạy thật:** `gemini-3.1-flash-lite` (qua endpoint OpenAI-compatible của Google AI Studio bằng `GEMINI_API_KEY` trong môi trường máy, `temperature=0.7`, `max_completion_tokens=700`, chạy ngày `2026-12-03`).
- **Pilot hiệu chỉnh độ khó (`data/pilot_stats.json`, `9 tasks × 3 = 27 rollouts`, `seed 1..9`, `workers=3`, 0 lỗi API):**
  - `easy`: `5/6` PASS (`83.3%`) · `medium`: `4/12` PASS (`33.3%`) · `hard`: `0/9` PASS (`0.0%` — quá khó, không tạo cặp phân biệt).
  - Quyết định sau pilot: loại nhóm `hard` ở lượt sinh chính, dùng phân bố **`calibrated`** (`30% easy + 70% medium`) với `k = 4` lượt/task.

- **Số liệu lô chính (`data/stats.json`, `24 tasks × 4 = 96 rollouts`, `seed 100..123`, `workers=6`):**

| Chỉ số tầng lọc | Số lượng | Ghi chú / Cách đếm |
|---|---:|---|
| Tổng task sinh & giải được (`tasks.jsonl`) | **24** | `7 easy + 17 medium`, `24/24` đều qua `solve_task()` |
| Tổng lượt sinh (`raw_rollouts.jsonl`) | **96** | `78` lượt gọi API thành công + `18` lượt dính `RateLimitError 429` |
| Đạt `verify_v1` (cũ) | **55** | Gồm `11` mẫu PASS giả bị `v2` loại |
| **Đạt `verify_v2` (chuẩn)** | **44** | Pass rate **`45.83%`** trên `96` lượt (`56.41%` trên `78` lượt API thành công) |
| **Mẫu giữ lại sau dedupe (`accepted.jsonl`)** | **27** | Loại `17` lịch trùng khớp chữ ký `(task_id, assignments)` |
| Task dùng được cho SFT (`>= 1` PASS) | **15 / 24** | `6` task toàn PASS · `9` task toàn FAIL |
| **Cặp DPO/RL (`dpo_pairs.jsonl`)** | **9** | Các task có cả PASS lẫn FAIL (`chosen` vs `rejected`) |
| Mẫu bị loại lưu minh họa (`rejected_samples.jsonl`) | **21 / 52** | Gồm đủ `11` mẫu lọt `v1` + mẫu đại diện từng mã lỗi `v2` |

- **Phân bổ 52 lượt FAIL (`v2`):** `capacity_exceeded` (`18`), `api_error` HTTP 429 (`18`), `missing_equipment` (`4`), `disallowed_slot` (`4`), `before_violated` (`3`), `room_overlap` (`2`), `blocked_slot` (`2`), `no_overlap_violated` (`1`).
- **Token tiêu thụ lô chính:** `54,588` prompt tokens + `17,365` completion tokens.
- **Kiểm tra lại (`scripts/spotcheck.py`):** tái kiểm tra độc lập `27/27` mẫu trong `data/accepted.jsonl` và audit 15 mẫu PASS + 15 mẫu FAIL ngẫu nhiên; `11/11` test ở `pytest` pass.

---

## 4. Giới hạn còn thiếu & Khai báo AI

- **Giới hạn hiện tại của dữ liệu:**
  1. `18/96` lượt bị `RateLimitError (429)` do chạy `workers=6` trên free tier Gemini nên `9` task rơi vào toàn FAIL dù đều có nghiệm CSP; giảm `workers=2` kèm backoff dài hơn sẽ thu hồi được phần lượt này.
  2. Rollout hiện chạy kiểu sinh chuỗi `actions` trong 1 lượt rồi mô phỏng tuần tự qua `env.step()`, chưa dùng vòng phản hồi multi-turn khi gặp lỗi `step()` (do vậy `unassign` mới được kiểm ở unit test chứ chưa xuất hiện trong rollout của model).
  3. Verifier kiểm tra **tính hợp lệ cứng** (`PASS/FAIL`), chưa chấm tiêu chí phụ như tối ưu số phòng sử dụng hay cân bằng khung giờ.
- **Khai báo AI assistant:** Sử dụng **Antigravity (Gemini)** để hỗ trợ viết mã nguồn Python cho `ScheduleEnv`, `solve_task`, `verify_v1/v2`, test red-team, script sinh & kiểm tra số liệu, và tổng hợp cấu trúc `README.md`. Tác giả đã trực tiếp chọn đề tài, rà soát quy tắc chấm của verifier, chạy kiểm thử thực tế (`pytest`, `pilot`, lô chính 96 rollouts, `spotcheck.py`) và đối chiếu mọi con số từ `data/stats.json`.

---

## 5. Cách chạy lại toàn bộ

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts\spotcheck.py
# Cần đặt GEMINI_API_KEY trong biến môi trường để chạy lại bước sinh rollout:
.\.venv\Scripts\python.exe -m src.generate --tasks 24 --k 4 --seed 100 --difficulty calibrated --workers 2
```

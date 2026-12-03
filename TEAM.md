# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `AnBaTuKhang` *(làm cá nhân 1 thành viên)*
- Lớp: `L3A`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): https://github.com/tungtran306/K5-L3A-Track3-DAY19-AnBaTuKhang-SyntheticDatasetLab
- Task nhóm chọn: Xếp lịch phòng họp có ràng buộc (`ScheduleEnv`: sức chứa, thiết bị, slot bảo trì, khung giờ cho phép, thời lượng 1–2 slot, ràng buộc `before` & `no_overlap`)

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

Vai do nhóm tự chia theo hai phần của lab:

- **Environment:** task, `reset` / action / `step`, chỗ model làm việc.
- **Verifier:** code trả PASS hoặc FAIL kèm lý do, và một ca đã thử lừa verifier (kết quả, và cách vá nếu lách được).
- **Dataset và README:** số lượt sinh, số giữ, vài mẫu bị loại kèm lý do, giới hạn còn thiếu.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Trần Thanh Tùng | 2A202603418 | Environment, Verifier, Dataset & README (làm cá nhân) |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## TranThanhTung-2A202603418

### Phần việc phụ trách

Thực hiện cá nhân cả hai phần của lab:
- **Phần 1 (Environment, Solver & Verifier):** `src/env.py` (`ScheduleEnv`), `src/solver.py` (`solve_task`), `src/verifier.py` (`verify_v1`, `verify_v2`, `parse_actions_v2`), `tests/test_env_and_solver.py`, `tests/test_redteam.py`.
- **Phần 2 (Sinh, chấm, lọc dataset & kiểm chứng):** `src/generate.py`, `scripts/spotcheck.py`, `data/` (`tasks.jsonl`, `raw_rollouts.jsonl`, `accepted.jsonl`, `dpo_pairs.jsonl`, `rejected_samples.jsonl`, `stats.json`, `pilot_stats.json`), và `README.md`.

### Đóng góp cụ thể

- **Task & Environment (`ScheduleEnv`):** mỗi seed sinh xác định một bài toán lập lịch gồm 3 phòng và 4–6 cuộc họp (`duration` 1–2 slot), luôn được kiểm chứng có ít nhất 1 nghiệm hợp lệ bằng bộ giải backtracking CSP `solve_task()`.
- **Verifier & Red-team (`v1` → `v2`):** `verify_v1` sơ khai bỏ sót lịch rỗng/thiếu cuộc họp, `duration=2` tràn hoặc giẫm slot bảo trì ở `slot+1`, ràng buộc `before`/`no_overlap`, ghi đè trùng `meeting_id`, kiểu `bool` cho `slot` và spam nhiều khối JSON. Đã kiểm chứng 8 ca lách luật trong `tests/test_redteam.py`; tất cả lọt qua `v1` và bị `v2` chặn. Khi chạy lại trên dữ liệu thật, `v2` phát hiện thêm `11` ca PASS giả lọt qua `v1` (`55` vs `44`).
- **Dataset (`gemini-3.1-flash-lite`, `temperature=0.7`):**
  - Pilot 9 task × 3 = 27 lượt (`easy` 5/6, `medium` 4/12, `hard` 0/9) → loại `hard` ở lô chính.
  - Lô chính 24 task × 4 = **96 lượt** (78 API OK, 18 lỗi HTTP 429): **`44` lượt PASS** qua `v2` (`45.83%`), giữ **`27` mẫu** sau dedupe (`accepted.jsonl`, loại 17 lịch trùng), tách được **`9` cặp DPO** (`dpo_pairs.jsonl`) và lưu **`21/52` mẫu FAIL** tiêu biểu kèm lý do (`rejected_samples.jsonl`).
- **Công cụ AI đã sử dụng:** Sử dụng Antigravity (Gemini) hỗ trợ viết code Python cho environment, solver, verifier, red-team test, script sinh dữ liệu và biên tập `README.md`/`TEAM.md`; toàn bộ số liệu và test đều do tự chạy và đối chiếu từ `data/stats.json`.

### Bằng chứng

- **Files chính:** `src/env.py`, `src/solver.py`, `src/verifier.py`, `src/generate.py`, `tests/test_redteam.py`, `tests/test_env_and_solver.py`, `scripts/spotcheck.py`, `data/stats.json`, `README.md`, `TEAM.md` (trên nền fork từ commit gốc `3e0f9bd`).
- **Lệnh kiểm chứng người khác tự chạy lại được:**
  - `.\.venv\Scripts\python.exe -m pytest -v` → **`11 passed`** (`test_env_and_solver.py` + `test_redteam.py`).
  - `.\.venv\Scripts\python.exe scripts\spotcheck.py` → xác nhận **`24/24`** task có nghiệm CSP và **`27/27`** mẫu `accepted.jsonl` qua `verify_v2` và không trùng lặp.
- **Phần chưa hoàn hảo / tình trạng hiện tại:** còn `18/96` lượt ở lô chính gặp `RateLimitError (429)` do chạy `workers=6` trên free tier; model hiện trả về chuỗi `actions` trong 1 lượt rồi replay qua `env.step()` chứ chưa chạy vòng sửa lỗi multi-turn khi gặp lỗi giữa chừng.

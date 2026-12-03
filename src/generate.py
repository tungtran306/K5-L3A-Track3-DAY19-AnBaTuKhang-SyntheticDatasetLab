"""Generate rollouts from an LLM, verify with v1 & v2, filter, dedupe, and emit stats."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

from openai import OpenAI

from .env import ScheduleEnv, format_task_prompt
from .verifier import canonical_signature, verify_v1, verify_v2

SYSTEM_PROMPT = (
    "Bạn là mô hình giải bài toán lập lịch có ràng buộc. "
    "Đọc kỹ mọi ràng buộc (sức chứa, thiết bị, slot bảo trì, khung giờ cho phép, "
    "ràng buộc thứ tự và không trùng giờ) và trả về ĐÚNG MỘT JSON object "
    'dạng {"actions": [{"type": "assign", "meeting_id": "...", "room_id": "...", "slot": 0}, ...]}. '
    "Không đưa ra nhiều phương án thay thế."
)


def _build_client() -> OpenAI:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or OPENAI_API_KEY environment variable.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    return OpenAI(api_key=api_key, base_url=base_url)


def _call_model(
    client: OpenAI,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    last_err = ""
    for attempt in range(4):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_completion_tokens=max_tokens,
            )
            content = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            return {
                "ok": True,
                "text": content,
                "latency_sec": round(time.time() - t0, 3),
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:160]}"
            time.sleep(min(20, 2**attempt * 2))
    return {
        "ok": False,
        "text": "",
        "error": last_err,
        "latency_sec": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }


def _difficulty_for_index(idx: int, spec: str) -> str:
    if spec == "calibrated":
        # Calibrated after pilot (easy=83%, medium=33%, hard=0%): focus on sweet-spot band
        cycle = ("medium", "medium", "easy", "medium", "medium", "easy", "medium", "medium", "medium", "easy")
        return cycle[idx % len(cycle)]
    if spec != "mix":
        return spec
    cycle = ("medium", "medium", "hard", "easy", "medium", "hard", "medium", "hard", "easy", "medium")
    return cycle[idx % len(cycle)]


def build_tasks(num_tasks: int, base_seed: int, difficulty: str) -> list[dict[str, Any]]:
    env = ScheduleEnv()
    tasks: list[dict[str, Any]] = []
    for i in range(num_tasks):
        diff = _difficulty_for_index(i, difficulty)
        env.reset(seed=base_seed + i, difficulty=diff)
        tasks.append(env.task)  # type: ignore[arg-type]
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify ScheduleEnv synthetic dataset.")
    parser.add_argument("--tasks", type=int, default=25)
    parser.add_argument("--k", type=int, default=4, help="Rollouts per task")
    parser.add_argument("--seed", type=int, default=100, help="Starting task seed")
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard", "mix", "calibrated"), default="calibrated")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = build_tasks(args.tasks, args.seed, args.difficulty)
    (out_dir / "tasks.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n",
        encoding="utf-8",
    )

    prompts = {t["task_id"]: format_task_prompt(t) for t in tasks}
    jobs = [(t, r_idx) for t in tasks for r_idx in range(args.k)]
    client = _build_client()

    def run_one(job: tuple[dict[str, Any], int]) -> dict[str, Any]:
        task, rollout_idx = job
        prompt = prompts[task["task_id"]]
        call = _call_model(client, args.model, prompt, args.temperature, args.max_tokens)
        raw_text = call["text"]
        v1 = verify_v1(task, raw_text) if call["ok"] else {"passed": False, "error_code": "api_error", "reasons": [call.get("error", "")]}
        v2 = verify_v2(task, raw_text) if call["ok"] else {"passed": False, "error_code": "api_error", "reasons": [call.get("error", "")], "trajectory": []}
        return {
            "task_id": task["task_id"],
            "difficulty": task["difficulty"],
            "seed": task["seed"],
            "rollout_idx": rollout_idx,
            "model": args.model,
            "temperature": args.temperature,
            "api_ok": call["ok"],
            "api_error": call.get("error", ""),
            "latency_sec": call["latency_sec"],
            "prompt_tokens": call["prompt_tokens"],
            "completion_tokens": call["completion_tokens"],
            "prompt": prompt,
            "raw_response": raw_text,
            "v1_passed": bool(v1["passed"]),
            "v1_error_code": v1["error_code"],
            "v2_passed": bool(v2["passed"]),
            "v2_error_code": v2["error_code"],
            "v2_reasons": v2["reasons"],
            "assignments": v2.get("assignments"),
            "trajectory": v2.get("trajectory", []),
        }

    raw_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for fut in as_completed(futures):
            raw_rows.append(fut.result())

    raw_rows.sort(key=lambda r: (r["seed"], r["rollout_idx"]))
    (out_dir / "raw_rollouts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows) + "\n",
        encoding="utf-8",
    )

    # Filter PASS (v2) + dedupe by (task_id, canonical final assignments)
    seen_sigs: set[tuple[str, str]] = set()
    accepted: list[dict[str, Any]] = []
    dedupe_removed = 0
    rejected: list[dict[str, Any]] = []
    v1_false_positives: list[dict[str, Any]] = []

    by_task: dict[str, list[dict[str, Any]]] = {t["task_id"]: [] for t in tasks}
    for row in raw_rows:
        by_task[row["task_id"]].append(row)
        if row["v1_passed"] and not row["v2_passed"]:
            v1_false_positives.append(row)

        if row["v2_passed"]:
            sig = canonical_signature(row["assignments"])
            key = (row["task_id"], sig)
            if key in seen_sigs:
                dedupe_removed += 1
                continue
            seen_sigs.add(key)
            accepted.append(
                {
                    "task_id": row["task_id"],
                    "difficulty": row["difficulty"],
                    "seed": row["seed"],
                    "rollout_idx": row["rollout_idx"],
                    "prompt": row["prompt"],
                    "response": row["raw_response"],
                    "trajectory": row["trajectory"],
                    "assignments": row["assignments"],
                    "verifier": "v2",
                }
            )
        else:
            rejected.append(
                {
                    "task_id": row["task_id"],
                    "difficulty": row["difficulty"],
                    "rollout_idx": row["rollout_idx"],
                    "v1_passed": row["v1_passed"],
                    "v2_error_code": row["v2_error_code"],
                    "v2_reasons": row["v2_reasons"],
                    "raw_response": row["raw_response"],
                }
            )

    (out_dir / "accepted.jsonl").write_text(
        ("\n".join(json.dumps(x, ensure_ascii=False) for x in accepted) + "\n") if accepted else "",
        encoding="utf-8",
    )

    # Build DPO/RL pairs for tasks having both PASS and FAIL
    dpo_pairs: list[dict[str, Any]] = []
    tasks_sft = 0
    tasks_mixed = 0
    tasks_all_pass = 0
    tasks_all_fail = 0
    by_diff: dict[str, dict[str, int]] = {}

    for t in tasks:
        diff = t["difficulty"]
        d_bucket = by_diff.setdefault(diff, {"tasks": 0, "rollouts": 0, "v1_pass": 0, "v2_pass": 0})
        d_bucket["tasks"] += 1
        rows = by_task[t["task_id"]]
        passes = [r for r in rows if r["v2_passed"]]
        fails = [r for r in rows if not r["v2_passed"]]
        d_bucket["rollouts"] += len(rows)
        d_bucket["v1_pass"] += sum(1 for r in rows if r["v1_passed"])
        d_bucket["v2_pass"] += len(passes)

        if passes:
            tasks_sft += 1
        if passes and fails:
            tasks_mixed += 1
            dpo_pairs.append(
                {
                    "task_id": t["task_id"],
                    "difficulty": diff,
                    "prompt": prompts[t["task_id"]],
                    "chosen": passes[0]["raw_response"],
                    "rejected": fails[0]["raw_response"],
                    "rejected_reason": fails[0]["v2_error_code"],
                }
            )
        elif passes and not fails:
            tasks_all_pass += 1
        else:
            tasks_all_fail += 1

    (out_dir / "dpo_pairs.jsonl").write_text(
        ("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_pairs) + "\n") if dpo_pairs else "",
        encoding="utf-8",
    )

    # Keep diverse rejected samples (all v1 false positives + top diverse v2 failures up to 30)
    sample_rejected: list[dict[str, Any]] = []
    seen_codes: Counter[str] = Counter()
    # Prioritize v1-false-positives first so grader can inspect real leaks v2 caught
    ordered_rejected = sorted(rejected, key=lambda r: (0 if r["v1_passed"] else 1, r["task_id"], r["rollout_idx"]))
    for rej in ordered_rejected:
        code = rej["v2_error_code"]
        if rej["v1_passed"] or seen_codes[code] < 3:
            sample_rejected.append(rej)
            seen_codes[code] += 1
        if len(sample_rejected) >= 30:
            break

    (out_dir / "rejected_samples.jsonl").write_text(
        ("\n".join(json.dumps(x, ensure_ascii=False) for x in sample_rejected) + "\n") if sample_rejected else "",
        encoding="utf-8",
    )

    fail_reason_counts = Counter(r["v2_error_code"] for r in rejected)
    stats = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "temperature": args.temperature,
        "base_seed": args.seed,
        "difficulty_mode": args.difficulty,
        "tasks_total": len(tasks),
        "k_per_task": args.k,
        "rollouts_total": len(raw_rows),
        "api_errors": sum(1 for r in raw_rows if not r["api_ok"]),
        "v1_passed": sum(1 for r in raw_rows if r["v1_passed"]),
        "v2_passed": sum(1 for r in raw_rows if r["v2_passed"]),
        "v1_false_positives_caught_by_v2": len(v1_false_positives),
        "v2_pass_rate": round(sum(1 for r in raw_rows if r["v2_passed"]) / max(1, len(raw_rows)), 4),
        "accepted_after_dedupe": len(accepted),
        "dedupe_removed": dedupe_removed,
        "tasks_with_at_least_one_pass": tasks_sft,
        "tasks_with_both_pass_and_fail": tasks_mixed,
        "tasks_all_pass": tasks_all_pass,
        "tasks_all_fail": tasks_all_fail,
        "dpo_pairs_count": len(dpo_pairs),
        "rejected_total": len(rejected),
        "rejected_samples_saved": len(sample_rejected),
        "fail_reasons_breakdown": dict(fail_reason_counts.most_common()),
        "by_difficulty": by_diff,
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in raw_rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in raw_rows),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

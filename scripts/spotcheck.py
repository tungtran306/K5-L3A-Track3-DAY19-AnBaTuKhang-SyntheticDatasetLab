"""Independent spot-check & recomputation script verifying stats.json and verifier consistency."""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.env import ScheduleEnv
from src.verifier import canonical_signature, verify_v2


def main() -> None:
    data_dir = ROOT / "data"
    tasks = {t["task_id"]: t for t in map(json.loads, (data_dir / "tasks.jsonl").read_text(encoding="utf-8").splitlines()) if t}
    raw = [json.loads(line) for line in (data_dir / "raw_rollouts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    accepted = [json.loads(line) for line in (data_dir / "accepted.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))

    # 1. Re-verify every accepted sample cleanly from scratch
    reverified_ok = 0
    seen: set[tuple[str, str]] = set()
    for row in accepted:
        task = tasks[row["task_id"]]
        verdict = verify_v2(task, row["response"])
        assert verdict["passed"], f"Accepted row failed re-verification: {row['task_id']} {verdict}"
        sig = canonical_signature(verdict["assignments"])
        assert (row["task_id"], sig) not in seen, f"Duplicate canonical schedule in accepted: {row['task_id']}"
        seen.add((row["task_id"], sig))
        reverified_ok += 1

    # 2. Verify every task in tasks.jsonl actually has a valid reference_solution
    env = ScheduleEnv()
    solvable_tasks = 0
    for task in tasks.values():
        env.load_task(task)
        sol = env.reference_solution()
        assert verify_v2(task, json.dumps({"actions": sol}))["passed"]
        solvable_tasks += 1

    # 3. Sample 15 accepted + 15 rejected rows deterministically for human audit inspection
    rng = random.Random(19)
    acc_sample = rng.sample(accepted, min(15, len(accepted)))
    rej_rows = [r for r in raw if not r["v2_passed"]]
    rej_sample = rng.sample(rej_rows, min(15, len(rej_rows)))

    assert stats["rollouts_total"] == len(raw)
    assert stats["accepted_after_dedupe"] == len(accepted)
    assert stats["v2_passed"] == sum(1 for r in raw if r["v2_passed"])

    print(f"Tasks verified solvable by reference_solution: {solvable_tasks}/{len(tasks)}")
    print(f"Accepted rows independently re-verified & unique: {reverified_ok}/{len(accepted)}")
    print(f"Sample audit ready: {len(acc_sample)} PASS + {len(rej_sample)} FAIL inspected")
    for r in rej_sample[:5]:
        print(f"  [FAIL sample] {r['task_id']} r{r['rollout_idx']} v1={r['v1_passed']} v2={r['v2_error_code']} -> {r['v2_reasons'][0]}")


if __name__ == "__main__":
    main()

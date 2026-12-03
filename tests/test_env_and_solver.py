"""Unit tests verifying determinism, step mechanics, and solvability across seeds."""
from __future__ import annotations

import json

from src.env import ScheduleEnv
from src.verifier import verify_v2


def test_reset_is_deterministic_and_solvable() -> None:
    env1, env2 = ScheduleEnv(), ScheduleEnv()
    for difficulty in ("easy", "medium", "hard"):
        for seed in range(15):
            s1 = env1.reset(seed=seed, difficulty=difficulty)
            s2 = env2.reset(seed=seed, difficulty=difficulty)
            assert s1 == s2
            assert env1.task == env2.task

            sol = env1.reference_solution()
            payload = json.dumps({"actions": sol})
            verdict = verify_v2(env1.task, payload)
            assert verdict["passed"], f"seed={seed} diff={difficulty} failed: {verdict['reasons']}"


def test_step_and_unassign_flow() -> None:
    env = ScheduleEnv()
    env.reset(seed=0, difficulty="easy")
    sol = env.reference_solution()
    first = sol[0]

    _, info = env.step(first)
    assert info == {"ok": True}
    assert first["meeting_id"] in env.state["assignments"]

    _, info = env.step({"type": "unassign", "meeting_id": first["meeting_id"]})
    assert info == {"ok": True}
    assert first["meeting_id"] not in env.state["assignments"]

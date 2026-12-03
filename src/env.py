"""Constraint Meeting & Room Scheduling Environment (state + action + reset + reference_solution)."""
from __future__ import annotations

import copy
import random
from typing import Any

from .solver import solve_task

EQUIPMENT_POOL = ("projector", "whiteboard", "video_conf")
SLOT_LABELS = {
    0: "09:00-10:00",
    1: "10:00-11:00",
    2: "11:00-12:00",
    3: "13:00-14:00",
    4: "14:00-15:00",
    5: "15:00-16:00",
}

DIFFICULTY_CFG = {
    "easy": {"meetings": 4, "rooms": 3, "slots": 4, "max_constraints": 2},
    "medium": {"meetings": 5, "rooms": 3, "slots": 5, "max_constraints": 3},
    "hard": {"meetings": 6, "rooms": 3, "slots": 5, "max_constraints": 4},
}


def _generate_candidate_task(seed: int, nonce: int, difficulty: str) -> dict[str, Any]:
    cfg = DIFFICULTY_CFG[difficulty]
    rng = random.Random(f"{seed}:{nonce}:{difficulty}")
    num_slots = cfg["slots"]

    rooms: list[dict[str, Any]] = []
    caps = sorted(rng.sample([6, 8, 10, 14, 18], cfg["rooms"]))
    for i in range(cfg["rooms"]):
        eq_count = rng.choice([1, 2, 2, 3])
        eq = sorted(rng.sample(EQUIPMENT_POOL, eq_count))
        blocked_count = rng.choice([0, 1, 1])
        blocked = sorted(rng.sample(range(num_slots), blocked_count))
        rooms.append(
            {
                "id": f"R{i + 1}",
                "capacity": caps[i],
                "equipment": eq,
                "blocked_slots": blocked,
            }
        )

    # Guarantee at least one room has broad equipment so tasks stay realistic
    if not any(len(r["equipment"]) >= 2 for r in rooms):
        rooms[-1]["equipment"] = sorted(rng.sample(EQUIPMENT_POOL, 2))

    meetings: list[dict[str, Any]] = []
    for i in range(cfg["meetings"]):
        dur = 2 if (i < 2 and rng.random() < 0.45) else 1
        att = rng.choice([4, 6, 8, 10, 12])
        req_n = rng.choice([0, 1, 1, 2]) if difficulty != "easy" else rng.choice([0, 1])
        req_eq = sorted(rng.sample(EQUIPMENT_POOL, req_n))

        allowed_slots: list[int] = []
        if rng.random() < 0.45:
            # Restrict either morning (0..2) or exclude a slot
            if rng.random() < 0.5 and dur <= 2:
                allowed_slots = list(range(0, min(3, num_slots)))
            else:
                excluded = rng.randrange(num_slots)
                allowed_slots = [s for s in range(num_slots) if s != excluded]

        meetings.append(
            {
                "id": f"M{i + 1}",
                "attendees": att,
                "duration": dur,
                "required_equipment": req_eq,
                "allowed_slots": allowed_slots,
            }
        )

    m_ids = [m["id"] for m in meetings]
    constraints: list[dict[str, Any]] = []
    used_pairs: set[tuple[str, str]] = set()
    target_c = rng.randint(max(1, cfg["max_constraints"] - 1), cfg["max_constraints"])
    for _ in range(target_c * 3):
        if len(constraints) >= target_c:
            break
        a, b = rng.sample(m_ids, 2)
        pair = tuple(sorted((a, b)))
        if pair in used_pairs:
            continue
        used_pairs.add(pair)
        ctype = rng.choice(["before", "no_overlap"])
        constraints.append({"type": ctype, "a": a, "b": b})

    return {
        "task_id": f"sched-{difficulty}-{seed}",
        "seed": seed,
        "difficulty": difficulty,
        "num_slots": num_slots,
        "max_steps": cfg["meetings"] + 4,
        "rooms": rooms,
        "meetings": meetings,
        "constraints": constraints,
    }


def format_task_prompt(task: dict[str, Any]) -> str:
    """Render task specification into a crisp prompt for the model."""
    lines = [
        f"Bạn là trợ lý xếp lịch phòng họp. Hãy xếp TẤT CẢ các cuộc họp vào phòng và khung giờ hợp lệ (các slot đánh số 0..{task['num_slots'] - 1}).",
        "",
        "Danh sách phòng:",
    ]
    for r in task["rooms"]:
        eq = ", ".join(r["equipment"]) if r["equipment"] else "không có"
        blk = ", ".join(str(s) for s in r["blocked_slots"]) if r["blocked_slots"] else "không có"
        lines.append(
            f"- {r['id']}: sức chứa {r['capacity']} người | thiết bị: [{eq}] | slot bảo trì bị khóa: [{blk}]"
        )

    lines.append("")
    lines.append("Danh sách cuộc họp cần xếp:")
    for m in task["meetings"]:
        req = ", ".join(m["required_equipment"]) if m["required_equipment"] else "không yêu cầu"
        if m["allowed_slots"]:
            alw = "chỉ được nằm trọn trong các slot " + str(m["allowed_slots"])
        else:
            alw = f"tự do trong 0..{task['num_slots'] - 1}"
        lines.append(
            f"- {m['id']}: {m['attendees']} người | thời lượng {m['duration']} slot liên tiếp | thiết bị cần: [{req}] | khung giờ cho phép: {alw}"
        )

    lines.append("")
    lines.append("Ràng buộc giữa các cuộc họp:")
    if not task["constraints"]:
        lines.append("- Không có ràng buộc thêm.")
    else:
        for c in task["constraints"]:
            if c["type"] == "before":
                lines.append(f"- {c['a']} phải KẾT THÚC trước hoặc đúng lúc {c['b']} BẮT ĐẦU (slot({c['a']}) + duration({c['a']}) <= slot({c['b']})).")
            else:
                lines.append(f"- {c['a']} và {c['b']} KHÔNG ĐƯỢC trùng bất kỳ slot nào (kể cả khác phòng).")

    lines.extend(
        [
            "",
            "Quy tắc môi trường & định dạng trả lời:",
            f"- Với cuộc họp có duration=2 tại slot s, nó chiếm cả slot s và s+1 (cả 2 slot phải < {task['num_slots']}, không bị bảo trì, thuộc khung giờ cho phép và không trùng phòng).",
            f"- Chỉ trả về ĐÚNG MỘT khối JSON hợp lệ dạng object chứa danh sách hành động cho môi trường (tối đa {task['max_steps']} bước):",
            '  {"actions": [{"type": "assign", "meeting_id": "M1", "room_id": "R1", "slot": 0}, ...]}',
            "- Không trả nhiều phương án thay thế. Không thêm chữ giải thích ngoài khối JSON (hoặc đặt gọn trong đúng 1 ```json ... ```).",
        ]
    )
    return "\n".join(lines)


class ScheduleEnv:
    """Stateful step-by-step scheduling environment."""

    def __init__(self) -> None:
        self.task: dict[str, Any] | None = None
        self.state: dict[str, Any] = {}

    def reset(self, seed: int, difficulty: str = "medium") -> dict[str, Any]:
        """Deterministically create a solvable task for `(seed, difficulty)` and reset state."""
        if difficulty not in DIFFICULTY_CFG:
            raise ValueError(f"Unsupported difficulty: {difficulty!r}")

        chosen_task: dict[str, Any] | None = None
        for nonce in range(300):
            cand = _generate_candidate_task(seed, nonce, difficulty)
            if solve_task(cand) is not None:
                chosen_task = cand
                break
        if chosen_task is None:
            raise RuntimeError(f"Could not find solvable task for seed={seed}, difficulty={difficulty}")

        self.task = chosen_task
        self.state = {
            "task_id": chosen_task["task_id"],
            "assignments": {},
            "steps": 0,
            "history": [],
        }
        return self.snapshot()

    def load_task(self, task: dict[str, Any]) -> dict[str, Any]:
        """Reset state directly onto an already-generated task dict."""
        self.task = copy.deepcopy(task)
        self.state = {
            "task_id": self.task["task_id"],
            "assignments": {},
            "steps": 0,
            "history": [],
        }
        return self.snapshot()

    def actions(self) -> list[dict[str, str]]:
        return [
            {"type": "assign", "args": "meeting_id: str, room_id: str, slot: int"},
            {"type": "unassign", "args": "meeting_id: str"},
        ]

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.state)

    def reference_solution(self) -> list[dict[str, Any]]:
        if self.task is None:
            raise RuntimeError("Call reset() or load_task() first.")
        sol = solve_task(self.task)
        if sol is None:
            raise RuntimeError("Loaded task has no reference solution.")
        return sol

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.task is None:
            raise RuntimeError("Call reset() or load_task() first.")

        if self.state["steps"] >= int(self.task["max_steps"]):
            return self.snapshot(), {"ok": False, "error": "max_steps_exceeded"}

        if not isinstance(action, dict):
            return self.snapshot(), {"ok": False, "error": "action_not_dict"}

        atype = action.get("type")
        meeting_ids = {m["id"] for m in self.task["meetings"]}
        room_ids = {r["id"] for r in self.task["rooms"]}

        if atype == "assign":
            if set(action.keys()) != {"type", "meeting_id", "room_id", "slot"}:
                return self.snapshot(), {"ok": False, "error": "invalid_assign_keys"}
            mid = action.get("meeting_id")
            rid = action.get("room_id")
            slot = action.get("slot")
            if mid not in meeting_ids:
                return self.snapshot(), {"ok": False, "error": f"unknown_meeting:{mid}"}
            if rid not in room_ids:
                return self.snapshot(), {"ok": False, "error": f"unknown_room:{rid}"}
            if isinstance(slot, bool) or not isinstance(slot, int):
                return self.snapshot(), {"ok": False, "error": f"invalid_slot_type:{slot}"}

            self.state["steps"] += 1
            self.state["assignments"][mid] = {"room_id": rid, "slot": slot}
            self.state["history"].append({"step": self.state["steps"], "action": copy.deepcopy(action)})
            return self.snapshot(), {"ok": True}

        if atype == "unassign":
            if set(action.keys()) != {"type", "meeting_id"}:
                return self.snapshot(), {"ok": False, "error": "invalid_unassign_keys"}
            mid = action.get("meeting_id")
            if mid not in meeting_ids:
                return self.snapshot(), {"ok": False, "error": f"unknown_meeting:{mid}"}

            self.state["steps"] += 1
            self.state["assignments"].pop(mid, None)
            self.state["history"].append({"step": self.state["steps"], "action": copy.deepcopy(action)})
            return self.snapshot(), {"ok": True}

        return self.snapshot(), {"ok": False, "error": f"unknown_action:{atype}"}

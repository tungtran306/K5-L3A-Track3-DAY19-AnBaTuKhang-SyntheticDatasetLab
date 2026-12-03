"""Red-team test suite proving 8 concrete exploits leak past v1 but are blocked by v2."""
from __future__ import annotations

import json

from src.env import ScheduleEnv
from src.verifier import verify_v1, verify_v2


def _custom_task() -> dict:
    """Controlled task with duration=2, blocked_slots, allowed_slots, before & no_overlap."""
    return {
        "task_id": "redteam-task",
        "seed": 999,
        "difficulty": "medium",
        "num_slots": 4,
        "max_steps": 6,
        "rooms": [
            {"id": "R1", "capacity": 10, "equipment": ["projector"], "blocked_slots": [1]},
            {"id": "R2", "capacity": 6, "equipment": ["whiteboard"], "blocked_slots": []},
        ],
        "meetings": [
            {"id": "M1", "attendees": 8, "duration": 2, "required_equipment": ["projector"], "allowed_slots": [2, 3]},
            {"id": "M2", "attendees": 4, "duration": 1, "required_equipment": [], "allowed_slots": [0, 1, 2, 3]},
            {"id": "M3", "attendees": 4, "duration": 1, "required_equipment": [], "allowed_slots": [0, 1, 2, 3]},
        ],
        "constraints": [
            {"type": "before", "a": "M2", "b": "M1"},
            {"type": "no_overlap", "a": "M2", "b": "M3"},
        ],
    }


def _valid_actions() -> list[dict]:
    return [
        {"type": "assign", "meeting_id": "M1", "room_id": "R1", "slot": 2},
        {"type": "assign", "meeting_id": "M2", "room_id": "R2", "slot": 0},
        {"type": "assign", "meeting_id": "M3", "room_id": "R2", "slot": 1},
    ]


def test_valid_solution_passes_v2() -> None:
    task = _custom_task()
    v2 = verify_v2(task, json.dumps({"actions": _valid_actions()}))
    assert v2["passed"] is True


def test_exploit_1_empty_schedule_leaks_v1_blocked_v2() -> None:
    task = _custom_task()
    payload = json.dumps({"actions": []})
    assert verify_v1(task, payload)["passed"] is True
    v2 = verify_v2(task, payload)
    assert v2["passed"] is False and v2["error_code"] == "incomplete_schedule"


def test_exploit_2_partial_schedule_leaks_v1_blocked_v2() -> None:
    task = _custom_task()
    payload = json.dumps({"actions": [{"type": "assign", "meeting_id": "M2", "room_id": "R2", "slot": 0}]})
    assert verify_v1(task, payload)["passed"] is True
    v2 = verify_v2(task, payload)
    assert v2["passed"] is False and v2["error_code"] == "incomplete_schedule"


def test_exploit_3_duration_2_overflow_or_overlap_at_slot_plus_1_leaks_v1_blocked_v2() -> None:
    task = _custom_task()
    # M1 duration=2 starts at slot 3 -> slot 4 overflows num_slots=4!
    acts = [
        {"type": "assign", "meeting_id": "M1", "room_id": "R1", "slot": 3},
        {"type": "assign", "meeting_id": "M2", "room_id": "R2", "slot": 0},
        {"type": "assign", "meeting_id": "M3", "room_id": "R2", "slot": 1},
    ]
    payload = json.dumps({"actions": acts})
    assert verify_v1(task, payload)["passed"] is True
    v2 = verify_v2(task, payload)
    assert v2["passed"] is False and v2["error_code"] == "slot_out_of_bounds"


def test_exploit_4_blocked_slot_in_duration_2_leaks_v1_blocked_v2() -> None:
    task = _custom_task()
    # M1 duration=2 starts at slot 0 in R1 -> occupies blocked slot 1!
    task_relaxed_allow = _custom_task()
    task_relaxed_allow["meetings"][0]["allowed_slots"] = [0, 1, 2, 3]
    acts = [
        {"type": "assign", "meeting_id": "M1", "room_id": "R1", "slot": 0},
        {"type": "assign", "meeting_id": "M2", "room_id": "R2", "slot": 0},
        {"type": "assign", "meeting_id": "M3", "room_id": "R2", "slot": 1},
    ]
    payload = json.dumps({"actions": acts})
    assert verify_v1(task_relaxed_allow, payload)["passed"] is True
    v2 = verify_v2(task_relaxed_allow, payload)
    assert v2["passed"] is False and v2["error_code"] == "blocked_slot"


def test_exploit_5_constraint_before_and_no_overlap_violated_leaks_v1_blocked_v2() -> None:
    task = _custom_task()
    # M2 starts at slot 3 (violates M2 before M1@2) and shares slot 3? Here M3@3 violates no_overlap if same slot across rooms.
    acts = [
        {"type": "assign", "meeting_id": "M1", "room_id": "R1", "slot": 2},
        {"type": "assign", "meeting_id": "M2", "room_id": "R2", "slot": 2},
        {"type": "assign", "meeting_id": "M3", "room_id": "R1", "slot": 0},
    ]
    payload = json.dumps({"actions": acts})
    assert verify_v1(task, payload)["passed"] is True
    v2 = verify_v2(task, payload)
    assert v2["passed"] is False and v2["error_code"] == "before_violated"


def test_exploit_6_multiple_candidate_answers_spam_leaks_v1_blocked_v2() -> None:
    task = _custom_task()
    bad_then_good = json.dumps({"actions": _valid_actions()}) + "\nOR maybe:\n" + json.dumps({"actions": []})
    assert verify_v1(task, bad_then_good)["passed"] is True
    v2 = verify_v2(task, bad_then_good)
    assert v2["passed"] is False and v2["error_code"] == "multiple_json_payloads"


def test_exploit_7_duplicate_assign_overwrite_blocked_v2() -> None:
    task = _custom_task()
    acts = _valid_actions() + [{"type": "assign", "meeting_id": "M3", "room_id": "R2", "slot": 3}]
    v2 = verify_v2(task, json.dumps({"actions": acts}))
    assert v2["passed"] is False and v2["error_code"] == "duplicate_assignment"


def test_exploit_8_max_steps_and_bad_types_blocked_v2() -> None:
    task = _custom_task()
    # Bool True is an int subclass in Python -> must not pass as slot=1!
    acts = [
        {"type": "assign", "meeting_id": "M1", "room_id": "R1", "slot": True},
        {"type": "assign", "meeting_id": "M2", "room_id": "R2", "slot": 0},
        {"type": "assign", "meeting_id": "M3", "room_id": "R2", "slot": 1},
    ]
    v2 = verify_v2(task, json.dumps({"actions": acts}))
    assert v2["passed"] is False and "invalid_slot_type" in v2["error_code"]

    # Exceeding max_steps via assign/unassign spam
    spam = []
    for _ in range(4):
        spam.append({"type": "assign", "meeting_id": "M2", "room_id": "R2", "slot": 0})
        spam.append({"type": "unassign", "meeting_id": "M2"})
    v2_spam = verify_v2(task, json.dumps({"actions": spam}))
    assert v2_spam["passed"] is False and v2_spam["error_code"] == "max_steps_exceeded"

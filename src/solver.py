"""Exact backtracking CSP solver used as reference_solution() for ScheduleEnv."""
from __future__ import annotations

from typing import Any


def _slots_for(start: int, duration: int) -> range:
    return range(start, start + duration)


def _is_assignment_valid(
    task: dict[str, Any],
    assigned: dict[str, dict[str, Any]],
    meeting: dict[str, Any],
    room: dict[str, Any],
    slot: int,
) -> bool:
    num_slots = int(task["num_slots"])
    dur = int(meeting["duration"])
    if slot < 0 or slot + dur > num_slots:
        return False
    if int(room["capacity"]) < int(meeting["attendees"]):
        return False
    if not set(meeting.get("required_equipment", [])).issubset(room.get("equipment", [])):
        return False

    occupied = set(_slots_for(slot, dur))
    if occupied & set(room.get("blocked_slots", [])):
        return False

    allowed = meeting.get("allowed_slots") or []
    if allowed and not occupied.issubset(allowed):
        return False

    # Room overlap check against already assigned meetings
    for other_id, other_pos in assigned.items():
        if other_pos["room_id"] == room["id"]:
            other_m = next(m for m in task["meetings"] if m["id"] == other_id)
            other_slots = set(_slots_for(int(other_pos["slot"]), int(other_m["duration"])))
            if occupied & other_slots:
                return False

    # Inter-meeting constraints against already assigned meetings
    mid = meeting["id"]
    for c in task.get("constraints", []):
        ctype = c["type"]
        a, b = c["a"], c["b"]
        if ctype == "before":
            if mid == a and b in assigned:
                if slot + dur > int(assigned[b]["slot"]):
                    return False
            elif mid == b and a in assigned:
                a_m = next(m for m in task["meetings"] if m["id"] == a)
                if int(assigned[a]["slot"]) + int(a_m["duration"]) > slot:
                    return False
        elif ctype == "no_overlap":
            other_id = b if mid == a else (a if mid == b else None)
            if other_id and other_id in assigned:
                other_m = next(m for m in task["meetings"] if m["id"] == other_id)
                other_slots = set(_slots_for(int(assigned[other_id]["slot"]), int(other_m["duration"])))
                if occupied & other_slots:
                    return False

    return True


def solve_task(task: dict[str, Any], max_nodes: int = 20000) -> list[dict[str, Any]] | None:
    """Return a valid list of `assign` actions for `task`, or None if unsolvable."""
    meetings = sorted(
        task["meetings"],
        key=lambda m: (
            -int(m["duration"]),
            -len(m.get("required_equipment", [])),
            -int(m["attendees"]),
            m["id"],
        ),
    )
    rooms = task["rooms"]
    num_slots = int(task["num_slots"])
    assigned: dict[str, dict[str, Any]] = {}
    steps_explored = 0

    def backtrack(idx: int) -> bool:
        nonlocal steps_explored
        if idx == len(meetings):
            return True
        steps_explored += 1
        if steps_explored > max_nodes:
            return False

        meeting = meetings[idx]
        dur = int(meeting["duration"])
        for room in rooms:
            for slot in range(0, num_slots - dur + 1):
                if _is_assignment_valid(task, assigned, meeting, room, slot):
                    assigned[meeting["id"]] = {"room_id": room["id"], "slot": slot}
                    if backtrack(idx + 1):
                        return True
                    del assigned[meeting["id"]]
        return False

    if not backtrack(0):
        return None

    return [
        {
            "type": "assign",
            "meeting_id": m["id"],
            "room_id": assigned[m["id"]]["room_id"],
            "slot": assigned[m["id"]]["slot"],
        }
        for m in task["meetings"]
    ]

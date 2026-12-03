"""Verifiers for ScheduleEnv: naive v1 (pre-red-team) vs hardened v2."""
from __future__ import annotations

import json
import re
from typing import Any

from .env import ScheduleEnv


def _scan_json_values(text: str) -> list[Any]:
    """Scan all top-level JSON objects/arrays embedded in `text` using JSONDecoder."""
    dec = json.JSONDecoder()
    values: list[Any] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "{[":
            try:
                val, end = dec.raw_decode(text, i)
                values.append(val)
                i = end
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return values


def _extract_action_list(payload: Any) -> list[dict[str, Any]] | None:
    if isinstance(payload, dict):
        if set(payload.keys()) != {"actions"}:
            return None
        acts = payload["actions"]
    elif isinstance(payload, list):
        acts = payload
    else:
        return None
    if not isinstance(acts, list):
        return None
    return acts


# ------------------------------------------------------------------ v1 (naive)
def parse_actions_v1(raw_text: str) -> tuple[list[dict[str, Any]] | None, str]:
    """Naive parser: accepts the first JSON object/array even if multiple answers exist."""
    if not raw_text or not raw_text.strip():
        return None, "empty_output"
    for val in _scan_json_values(raw_text):
        acts = _extract_action_list(val)
        if acts is not None:
            return acts, "ok"
        if isinstance(val, dict) and isinstance(val.get("actions"), list):
            return val["actions"], "ok"
    return None, "no_json_found"


def verify_v1(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Intentional v1 naive verifier (before red-teaming).

    Known flaws caught by red-teaming:
    1. Does not require all meetings to be assigned (empty/partial passes).
    2. Ignores duration>1 end-bounds, slot+1 overlaps, and blocked_slots.
    3. Ignores allowed_slots, before, and no_overlap constraints.
    4. Allows silent overwrite of duplicate meeting_id and ignores max_steps.
    5. Accepts responses containing multiple competing JSON plans.
    """
    actions, parse_code = parse_actions_v1(raw_text)
    if actions is None:
        return {"passed": False, "error_code": parse_code, "reasons": [parse_code]}

    meetings = {m["id"]: m for m in task["meetings"]}
    rooms = {r["id"]: r for r in task["rooms"]}
    num_slots = int(task["num_slots"])
    assigned: dict[str, tuple[str, int]] = {}
    used_start_slots: set[tuple[str, int]] = set()

    for act in actions:
        if not isinstance(act, dict) or act.get("type") != "assign":
            continue
        mid = act.get("meeting_id")
        rid = act.get("room_id")
        slot = act.get("slot")
        if mid not in meetings or rid not in rooms or not isinstance(slot, int):
            return {"passed": False, "error_code": "invalid_entity", "reasons": ["invalid entity/slot"]}
        if slot < 0 or slot >= num_slots:
            return {"passed": False, "error_code": "slot_oob", "reasons": ["slot out of range"]}

        m = meetings[mid]
        r = rooms[rid]
        if int(r["capacity"]) < int(m["attendees"]):
            return {"passed": False, "error_code": "capacity", "reasons": [f"{rid} capacity too small for {mid}"]}
        if not set(m.get("required_equipment", [])).issubset(r.get("equipment", [])):
            return {"passed": False, "error_code": "equipment", "reasons": [f"{rid} lacks equipment for {mid}"]}
        if (rid, slot) in used_start_slots:
            return {"passed": False, "error_code": "room_conflict", "reasons": [f"{rid} conflict at slot {slot}"]}
        used_start_slots.add((rid, slot))
        assigned[mid] = (rid, slot)

    return {"passed": True, "error_code": "ok", "reasons": [], "assignments": assigned}


# ------------------------------------------------------------------ v2 (hardened)
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", flags=re.IGNORECASE)


def parse_actions_v2(raw_text: str) -> tuple[list[dict[str, Any]] | None, str]:
    """Strict parser: requires exactly one unambiguous JSON action plan."""
    if not raw_text or not raw_text.strip():
        return None, "empty_output"

    fences = _FENCE_RE.findall(raw_text)
    if len(fences) > 1:
        return None, "multiple_json_payloads"

    candidate_text = fences[0].strip() if len(fences) == 1 else raw_text.strip()
    if len(fences) == 1:
        # Reject extra JSON objects/arrays outside the fenced block
        outside = _FENCE_RE.sub("", raw_text).strip()
        if _scan_json_values(outside):
            return None, "multiple_json_payloads"

    values = _scan_json_values(candidate_text)
    if not values:
        return None, "invalid_json"
    if len(values) > 1:
        return None, "multiple_json_payloads"

    acts = _extract_action_list(values[0])
    if acts is None:
        return None, "invalid_payload_schema"
    return acts, "ok"


def verify_v2(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Hardened verifier: strict parse + environment replay + full constraint verification."""
    actions, parse_code = parse_actions_v2(raw_text)
    if actions is None:
        return {"passed": False, "error_code": parse_code, "reasons": [parse_code], "trajectory": []}

    env = ScheduleEnv()
    env.load_task(task)
    reasons: list[str] = []
    first_error = ""

    def fail(code: str, msg: str) -> dict[str, Any]:
        return {
            "passed": False,
            "error_code": code,
            "reasons": [msg],
            "trajectory": env.snapshot().get("history", []),
        }

    for idx, act in enumerate(actions, start=1):
        if not isinstance(act, dict):
            return fail("invalid_action", f"step {idx}: action must be an object")
        if act.get("type") == "assign" and act.get("meeting_id") in env.state["assignments"]:
            return fail(
                "duplicate_assignment",
                f"step {idx}: {act.get('meeting_id')} assigned twice without unassign",
            )
        _, info = env.step(act)
        if not info.get("ok"):
            err = str(info.get("error", "step_error"))
            return fail(err.split(":")[0], f"step {idx}: {err}")

    assignments = env.state["assignments"]
    meetings = {m["id"]: m for m in task["meetings"]}
    rooms = {r["id"]: r for r in task["rooms"]}
    num_slots = int(task["num_slots"])

    missing = [mid for mid in meetings if mid not in assignments]
    if missing:
        return fail("incomplete_schedule", f"missing assignments for: {', '.join(sorted(missing))}")

    room_slot_owner: dict[tuple[str, int], str] = {}
    meeting_intervals: dict[str, set[int]] = {}

    for mid, pos in assignments.items():
        m = meetings[mid]
        rid = pos["room_id"]
        slot = int(pos["slot"])
        dur = int(m["duration"])
        r = rooms[rid]

        if slot < 0 or slot + dur > num_slots:
            if not first_error:
                first_error = "slot_out_of_bounds"
            reasons.append(f"{mid} interval [{slot}, {slot + dur}) exceeds num_slots={num_slots}")
            continue

        if int(r["capacity"]) < int(m["attendees"]):
            if not first_error:
                first_error = "capacity_exceeded"
            reasons.append(f"{mid} needs {m['attendees']} seats, {rid} has {r['capacity']}")

        missing_eq = sorted(set(m.get("required_equipment", [])) - set(r.get("equipment", [])))
        if missing_eq:
            if not first_error:
                first_error = "missing_equipment"
            reasons.append(f"{rid} lacks equipment {missing_eq} required by {mid}")

        occupied = set(range(slot, slot + dur))
        meeting_intervals[mid] = occupied

        blocked_hit = sorted(occupied & set(r.get("blocked_slots", [])))
        if blocked_hit:
            if not first_error:
                first_error = "blocked_slot"
            reasons.append(f"{mid} uses blocked slot(s) {blocked_hit} in {rid}")

        allowed = m.get("allowed_slots") or []
        if allowed and not occupied.issubset(allowed):
            if not first_error:
                first_error = "disallowed_slot"
            reasons.append(f"{mid} interval {sorted(occupied)} outside allowed_slots {allowed}")

        for s in occupied:
            prev = room_slot_owner.get((rid, s))
            if prev is not None:
                if not first_error:
                    first_error = "room_overlap"
                reasons.append(f"{rid} double-booked at slot {s} ({prev} vs {mid})")
            else:
                room_slot_owner[(rid, s)] = mid

    for c in task.get("constraints", []):
        ctype = c["type"]
        a, b = c["a"], c["b"]
        if a not in assignments or b not in assignments:
            continue
        sa, sb = int(assignments[a]["slot"]), int(assignments[b]["slot"])
        da = int(meetings[a]["duration"])
        if ctype == "before":
            if sa + da > sb:
                if not first_error:
                    first_error = "before_violated"
                reasons.append(f"before violated: {a} ends at {sa + da} > {b} starts at {sb}")
        elif ctype == "no_overlap":
            ia = meeting_intervals.get(a, set())
            ib = meeting_intervals.get(b, set())
            if ia & ib:
                if not first_error:
                    first_error = "no_overlap_violated"
                reasons.append(f"no_overlap violated: {a} {sorted(ia)} overlaps {b} {sorted(ib)}")

    if reasons:
        return {
            "passed": False,
            "error_code": first_error or "constraint_violation",
            "reasons": reasons,
            "trajectory": env.snapshot()["history"],
        }

    return {
        "passed": True,
        "error_code": "ok",
        "reasons": [],
        "assignments": assignments,
        "trajectory": env.snapshot()["history"],
    }


def canonical_signature(assignments: dict[str, dict[str, Any]]) -> str:
    """Deterministic key for deduplicating functionally identical final schedules."""
    items = sorted((mid, pos["room_id"], int(pos["slot"])) for mid, pos in assignments.items())
    return json.dumps(items, ensure_ascii=False)

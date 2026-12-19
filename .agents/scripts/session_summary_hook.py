#!/usr/bin/env python3
"""Antigravity lifecycle hook for lean, long-term IS2 research tracking.

Design:
- Zero extra LLM turns during normal conversation (saves tokens).
- Triggered only when the user wraps up a session (e.g., "จบงาน", "สรุปวันนี้",
  "สรุป session", "wrap up").
- Maintains a two-tier structure under <project>/session-logs/:
  1. RESEARCH_STATE.md        — single living summary (<= 80 lines, updated in place)
  2. YYYY-MM-DD/              — daily folder containing:
       - README.md            — daily table of contents linking all topic sub-files
       - 01_<topic-slug>.md   — focused sub-file per topic/milestone worked on that day
       - 02_<topic-slug>.md   — ...
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
AGENTS_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = AGENTS_DIR.parent
LOGS_DIR = PROJECT_ROOT / "session-logs"
STATE_DIR = LOGS_DIR / ".state"
RESEARCH_STATE_PATH = LOGS_DIR / "RESEARCH_STATE.md"

WRAP_UP_PATTERN = re.compile(
    r"(จบงาน|ปิดงาน|สรุป\s*session|สรุปเซสชัน|สรุปวันนี้|บันทึกสรุป|wrap[\s-]*up|end\s+session|session\s+summary)",
    flags=re.IGNORECASE,
)


def emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", raw or "")
    return cleaned or "unknown"


def local_now() -> datetime:
    return datetime.now().astimezone()


def daily_folder_path(now: Optional[datetime] = None) -> Path:
    dt = now or local_now()
    return LOGS_DIR / dt.strftime("%Y-%m-%d")


def list_topic_subfiles(day_dir: Path) -> List[Path]:
    if not day_dir.is_dir():
        return []
    return sorted(
        p for p in day_dir.glob("*.md") if p.is_file() and p.name.upper() != "README.MD"
    )


def load_state(conversation_id: str) -> Dict[str, Any]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cid = safe_id(conversation_id)
    state_file = STATE_DIR / f"{cid}.json"
    if state_file.exists():
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    now = local_now()
    state = {
        "conversationId": conversation_id,
        "shortId": cid[:8],
        "createdAt": now.isoformat(timespec="seconds"),
        "lastPromptedUserStep": -1,
    }
    save_state(conversation_id, state)
    return state


def save_state(conversation_id: str, state: Dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cid = safe_id(conversation_id)
    state_file = STATE_DIR / f"{cid}.json"
    state_file.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def parse_iso_timestamp(ts: str) -> Optional[float]:
    if not ts:
        return None
    try:
        normalized = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def get_latest_user_step(transcript_path: str) -> Tuple[Optional[int], Optional[float]]:
    if not transcript_path:
        return None, None
    path = Path(transcript_path)
    if not path.exists():
        return None, None

    latest_idx: Optional[int] = None
    latest_ts: Optional[float] = None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except Exception:
                    continue
                if entry.get("type") == "USER_INPUT":
                    idx = entry.get("step_index")
                    if isinstance(idx, int):
                        latest_idx = idx
                    latest_ts = parse_iso_timestamp(entry.get("created_at", ""))
    except Exception:
        return None, None
    return latest_idx, latest_ts


def is_wrap_up_message(text: str) -> bool:
    if not text:
        return False
    return bool(WRAP_UP_PATTERN.search(text))


def updated_since(path: Path, since_ts: Optional[float]) -> bool:
    if not path.exists() or since_ts is None:
        return False
    try:
        return path.stat().st_mtime >= since_ts
    except Exception:
        return False


def daily_logs_updated_since(day_dir: Path, since_ts: Optional[float]) -> bool:
    readme = day_dir / "README.md"
    if not updated_since(readme, since_ts):
        return False
    return any(updated_since(sub, since_ts) for sub in list_topic_subfiles(day_dir))


def build_summary_instructions(short_id: str, day_dir: Path, now_str: str) -> str:
    existing_subs = list_topic_subfiles(day_dir)
    if existing_subs:
        existing_str = ", ".join(p.name for p in existing_subs)
        next_num = len(existing_subs) + 1
    else:
        existing_str = "(ยังไม่มี)"
        next_num = 1

    return (
        "อัปเดตบันทึกงานวิจัย IS2 ให้ครบทั้ง 2 ส่วน:\n"
        f"1. `{RESEARCH_STATE_PATH}` (1 ไฟล์เดียว — แก้ทับของเดิม ห้ามยาวเกิน 80 บรรทัด):\n"
        "   - เก็บเฉพาะภาพรวมสถานะล่าสุด: เป้าหมาย, ข้อตัดสินใจที่ยืนยันแล้ว, ผลทดลองล่าสุด, และ Next Steps\n"
        f"2. โฟลเดอร์รายวัน `{day_dir}/` (ไฟล์ย่อยแยกตามหัวข้อ — ไม่จำกัดความยาว):\n"
        f"   - ไฟล์ย่อยที่มีอยู่แล้ววันนี้: {existing_str}\n"
        f"   - ย่อยเนื้อหาที่ทำ/คุยใน session `{short_id}` (เวลา {now_str}) ออกเป็นไฟล์ย่อยตามหัวข้อที่ชัดเจน "
        f"(ตั้งชื่อเรียงลำดับต่อจากเดิม เช่น `{next_num:02d}_<topic-slug>.md`, หรืออัปเดตไฟล์หัวข้อเดิมของวันนี้ถ้าเป็นเรื่องเดียวกัน)\n"
        f"   - อัปเดต `{day_dir / 'README.md'}` เป็นสารบัญของวันนั้นพร้อมตารางลิงก์ไปยังไฟล์ย่อยทุกไฟล์และสรุปสั้น 1 บรรทัดต่อไฟล์"
    )


def handle_session_start(data: Dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    conversation_id = data.get("conversationId", "")
    load_state(conversation_id)
    now = local_now()
    day_dir = daily_folder_path(now)

    msg = (
        "[IS2 Research Tracking Active]\n"
        f"- สถานะงานวิจัยล่าสุด (อ่านไฟล์นี้ไฟล์เดียวเมื่อต้องต่อยอดบริบทเดิม): {RESEARCH_STATE_PATH}\n"
        f"- โฟลเดอร์บันทึกรายวันของวันนี้: {day_dir}/ (มี README.md สารบัญ + ไฟล์ย่อย 01_<topic>.md, 02_<topic>.md, ...)\n"
        "- ระหว่างคุยปกติไม่ต้องอัปเดตไฟล์สรุป (เพื่อประหยัดโทเค็น)\n"
        "- เมื่อผู้ใช้พิมพ์คำปิดงาน เช่น 'จบงาน', 'สรุปวันนี้', 'สรุป session', 'wrap up' ให้อัปเดต "
        f"RESEARCH_STATE.md (<= 80 บรรทัด, แก้ทับของเดิม) และเพิ่ม/อัปเดตไฟล์ย่อยตามหัวข้อใน {day_dir}/ + {day_dir.name}/README.md ทันทีในรอบนั้น"
    )
    emit({"injectSteps": [{"systemMessage": {"systemMessage": msg}}]})


def handle_stop(data: Dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    termination_reason = data.get("terminationReason", "")
    continuation_active = bool(data.get("continuationActive", False))
    fully_idle = data.get("fullyIdle", True)
    last_user_input = data.get("lastUserInput", "")

    # Fast path: zero extra turns on normal conversation, errors, cancellations, or loops.
    if (
        (termination_reason and termination_reason != "NO_TOOL_CALL")
        or not fully_idle
        or continuation_active
        or not is_wrap_up_message(last_user_input)
    ):
        emit({"decision": "allow"})
        return

    conversation_id = data.get("conversationId", "")
    transcript_path = data.get("transcriptPath", "")
    state = load_state(conversation_id)

    latest_user_step, latest_user_ts = get_latest_user_step(transcript_path)
    if latest_user_step is not None and state.get("lastPromptedUserStep") == latest_user_step:
        emit({"decision": "allow"})
        return

    now = local_now()
    day_dir = daily_folder_path(now)

    # If the agent already updated RESEARCH_STATE.md + daily README.md + >=1 topic subfile,
    # allow stop with 0 extra continuation turns.
    if updated_since(RESEARCH_STATE_PATH, latest_user_ts) and daily_logs_updated_since(
        day_dir, latest_user_ts
    ):
        if latest_user_step is not None:
            state["lastPromptedUserStep"] = latest_user_step
            save_state(conversation_id, state)
        emit({"decision": "allow"})
        return

    if latest_user_step is not None:
        state["lastPromptedUserStep"] = latest_user_step
        save_state(conversation_id, state)

    instructions = build_summary_instructions(
        short_id=state["shortId"],
        day_dir=day_dir,
        now_str=now.strftime("%Y-%m-%d %H:%M"),
    )
    reason = (
        "[IS2 Wrap-Up Safety Net] ผู้ใช้สั่งปิดงาน/สรุป session แต่ยังอัปเดตบันทึกไม่ครบ\n\n"
        f"{instructions}\n\n"
        "เมื่อบันทึกครบแล้ว ให้ตอบยืนยันสั้น ๆ พร้อมลิงก์ไปยัง RESEARCH_STATE.md และไฟล์ย่อยที่สร้าง/อัปเดต"
    )
    emit({"decision": "continue", "reason": reason})


def main() -> None:
    raw = sys.stdin.read().strip()
    if not raw:
        emit({})
        return
    try:
        data = json.loads(raw)
    except Exception:
        emit({})
        return

    event = data.get("hookEventName", "")
    if event == "SessionStart":
        handle_session_start(data)
    elif event == "Stop":
        handle_stop(data)
    else:
        emit({})


if __name__ == "__main__":
    main()

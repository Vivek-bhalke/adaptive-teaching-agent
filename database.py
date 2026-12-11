"""
SQLite Persistence Layer for the Adaptive Teaching Agent.
Manages isolated student profiles, SMART goals, personalized learning plans,
assessments, learning-focused progress records, and HITL teacher review items.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "teaching_agent.db"


def get_db_path() -> Path:
    custom = os.getenv("TEACHING_DB_PATH")
    return Path(custom) if custom else DEFAULT_DB_PATH


@contextmanager
def get_conn():
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(seed: bool = True) -> None:
    """Create tables if they do not exist and optionally seed the 3 student personas."""
    with get_conn() as conn:
        cur = conn.cursor()

        cur.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                proficiency TEXT NOT NULL,
                strengths TEXT NOT NULL,
                weaknesses TEXT NOT NULL,
                teaching_preference TEXT NOT NULL,
                available_hours_per_week REAL NOT NULL,
                overall_mastery INTEGER NOT NULL,
                topic_mastery TEXT NOT NULL,
                identified_gaps TEXT NOT NULL,
                chat_history TEXT NOT NULL,
                recent_feedback TEXT NOT NULL,
                active_topic TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS smart_goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                specific_objective TEXT NOT NULL,
                measurable_metric TEXT NOT NULL,
                target_mastery_pct INTEGER NOT NULL,
                achievable_scope TEXT NOT NULL,
                relevant_context TEXT NOT NULL,
                target_date TEXT NOT NULL,
                available_hours_per_week REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id)
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS learning_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                goal_id INTEGER NOT NULL,
                plan_json TEXT NOT NULL,
                status TEXT NOT NULL,
                teacher_notes TEXT DEFAULT '',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id),
                FOREIGN KEY (goal_id) REFERENCES smart_goals(id)
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                goal_id INTEGER,
                topic TEXT NOT NULL,
                score_pct INTEGER NOT NULL,
                mastery_threshold INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                knowledge_gaps TEXT NOT NULL,
                feedback TEXT NOT NULL,
                requires_hitl_review INTEGER NOT NULL,
                hitl_status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id)
            )
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS hitl_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                title TEXT NOT NULL,
                details TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL,
                teacher_comment TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                resolved_at TEXT DEFAULT '',
                FOREIGN KEY (student_id) REFERENCES students(id)
            )
        """)

    if seed:
        seed_default_students()


def _future_date(days: int) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def seed_default_students() -> None:
    """Seed three distinct student personas if they are not already present."""
    now = datetime.now(timezone.utc).isoformat()
    personas = [
        {
            "id": "aarav",
            "name": "Aarav Sharma",
            "proficiency": "Beginner",
            "strengths": [
                "Visual pattern recognition",
                "Asks thoughtful clarifying questions",
                "Strong everyday intuition"
            ],
            "weaknesses": [
                "Call stack mental model",
                "Base-case termination conditions",
                "Translating ideas into formal syntax"
            ],
            "teaching_preference": "Diagram / Visual",
            "available_hours_per_week": 6.0,
            "overall_mastery": 30,
            "topic_mastery": {
                "Recursion in Programming": 30,
                "Newton's Third Law of Motion": 35,
                "Photosynthesis & Cellular Respiration": 40,
                "Supply and Demand in Economics": 25
            },
            "identified_gaps": [
                "Base-case termination prevents infinite call stack growth",
                "How recursive stack frames unwind after hitting the base case"
            ],
            "chat_history": [],
            "recent_feedback": [
                {
                    "timestamp": now,
                    "focus": "Baseline Understanding",
                    "trend": "Starting",
                    "summary": "Aarav connects well with visual flows; focusing first on how recursive calls stack and unwind."
                }
            ],
            "active_topic": "Recursion in Programming",
            "goal": {
                "subject": "Computer Science",
                "topic": "Recursion in Programming",
                "specific_objective": "Explain and trace recursive functions with clear base cases and stack unwinding.",
                "measurable_metric": "Achieve >= 80% on the Recursion & Call Stack mastery assessment.",
                "target_mastery_pct": 80,
                "achievable_scope": "6 hrs/week focused on foundational tracing and base-case drills.",
                "relevant_context": "Prepares for foundational data structures (trees & divide-and-conquer).",
                "target_date": _future_date(14)
            }
        },
        {
            "id": "maya",
            "name": "Maya Lin",
            "proficiency": "Intermediate",
            "strengths": [
                "Comfortable with iterative loops and algebra",
                "Fast conceptual synthesis",
                "Good real-world reasoning"
            ],
            "weaknesses": [
                "Distinguishing action-reaction force pairs acting on separate bodies",
                "Evaluating recursive time complexity"
            ],
            "teaching_preference": "Analogy",
            "available_hours_per_week": 8.0,
            "overall_mastery": 55,
            "topic_mastery": {
                "Recursion in Programming": 60,
                "Newton's Third Law of Motion": 50,
                "Photosynthesis & Cellular Respiration": 65,
                "Supply and Demand in Economics": 55
            },
            "identified_gaps": [
                "Why equal and opposite forces do not cancel out when acting on different objects"
            ],
            "chat_history": [],
            "recent_feedback": [
                {
                    "timestamp": now,
                    "focus": "Conceptual Transfer",
                    "trend": "Improving",
                    "summary": "Maya grasps formulas quickly; strengthening intuitive models for multi-body force interactions."
                }
            ],
            "active_topic": "Newton's Third Law of Motion",
            "goal": {
                "subject": "Physics",
                "topic": "Newton's Third Law of Motion",
                "specific_objective": "Analyze action-reaction force pairs and net acceleration across interacting objects.",
                "measurable_metric": "Score >= 85% on Classical Mechanics force-pair scenarios.",
                "target_mastery_pct": 85,
                "achievable_scope": "8 hrs/week combining analogy walkthroughs and free-body reasoning.",
                "relevant_context": "Core foundation for momentum conservation and dynamics.",
                "target_date": _future_date(21)
            }
        },
        {
            "id": "rohan",
            "name": "Rohan Verma",
            "proficiency": "Advanced",
            "strengths": [
                "Strong algorithmic rigor",
                "Rapid problem decomposition",
                "Quantitative modeling"
            ],
            "weaknesses": [
                "Supply-shock equilibrium dynamics under inelastic demand",
                "Linking macroeconomic shifts to price elasticity"
            ],
            "teaching_preference": "Practice-First",
            "available_hours_per_week": 10.0,
            "overall_mastery": 72,
            "topic_mastery": {
                "Recursion in Programming": 88,
                "Newton's Third Law of Motion": 80,
                "Photosynthesis & Cellular Respiration": 70,
                "Supply and Demand in Economics": 52
            },
            "identified_gaps": [
                "Distinguishing movement along a curve vs. shift of the supply curve"
            ],
            "chat_history": [],
            "recent_feedback": [
                {
                    "timestamp": now,
                    "focus": "Applied Mastery",
                    "trend": "Steady",
                    "summary": "Rohan thrives on practice-first problems; targeting supply-shock curve shifts with applied market cases."
                }
            ],
            "active_topic": "Supply and Demand in Economics",
            "goal": {
                "subject": "Economics",
                "topic": "Supply and Demand in Economics",
                "specific_objective": "Predict equilibrium price and quantity changes under simultaneous supply/demand shocks.",
                "measurable_metric": "Achieve >= 90% on Applied Market Equilibrium diagnostics.",
                "target_mastery_pct": 90,
                "achievable_scope": "10 hrs/week solving applied equilibrium shifts and elasticity scenarios.",
                "relevant_context": "Prepares for quantitative microeconomics & pricing strategy.",
                "target_date": _future_date(10)
            }
        }
    ]

    with get_conn() as conn:
        cur = conn.cursor()
        for p in personas:
            cur.execute("SELECT id FROM students WHERE id = ?", (p["id"],))
            if cur.fetchone() is None:
                cur.execute(
                    """
                    INSERT INTO students (
                        id, name, proficiency, strengths, weaknesses,
                        teaching_preference, available_hours_per_week,
                        overall_mastery, topic_mastery, identified_gaps,
                        chat_history, recent_feedback, active_topic, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["id"],
                        p["name"],
                        p["proficiency"],
                        json.dumps(p["strengths"]),
                        json.dumps(p["weaknesses"]),
                        p["teaching_preference"],
                        p["available_hours_per_week"],
                        p["overall_mastery"],
                        json.dumps(p["topic_mastery"]),
                        json.dumps(p["identified_gaps"]),
                        json.dumps(p["chat_history"]),
                        json.dumps(p["recent_feedback"]),
                        p["active_topic"],
                        now,
                    ),
                )

                g = p["goal"]
                cur.execute(
                    """
                    INSERT INTO smart_goals (
                        student_id, subject, topic, specific_objective,
                        measurable_metric, target_mastery_pct, achievable_scope,
                        relevant_context, target_date, available_hours_per_week,
                        status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["id"],
                        g["subject"],
                        g["topic"],
                        g["specific_objective"],
                        g["measurable_metric"],
                        g["target_mastery_pct"],
                        g["achievable_scope"],
                        g["relevant_context"],
                        g["target_date"],
                        p["available_hours_per_week"],
                        "ACTIVE",
                        now,
                        now,
                    ),
                )


def _deserialize_student(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "proficiency": row["proficiency"],
        "strengths": json.loads(row["strengths"]),
        "weaknesses": json.loads(row["weaknesses"]),
        "teaching_preference": row["teaching_preference"],
        "available_hours_per_week": row["available_hours_per_week"],
        "overall_mastery": row["overall_mastery"],
        "topic_mastery": json.loads(row["topic_mastery"]),
        "identified_gaps": json.loads(row["identified_gaps"]),
        "chat_history": json.loads(row["chat_history"]),
        "recent_feedback": json.loads(row["recent_feedback"]),
        "active_topic": row["active_topic"],
        "updated_at": row["updated_at"],
    }


def list_students() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM students ORDER BY id").fetchall()
        return [_deserialize_student(r) for r in rows]


def get_student(student_id: str) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        if not row:
            raise KeyError(f"Student '{student_id}' not found.")
        return _deserialize_student(row)


def update_student_fields(student_id: str, **fields: Any) -> dict[str, Any]:
    json_fields = {"strengths", "weaknesses", "topic_mastery", "identified_gaps", "chat_history", "recent_feedback"}
    updates = []
    params = []
    for k, v in fields.items():
        updates.append(f"{k} = ?")
        params.append(json.dumps(v) if k in json_fields else v)
    updates.append("updated_at = ?")
    params.append(datetime.now(timezone.utc).isoformat())
    params.append(student_id)

    with get_conn() as conn:
        conn.execute(f"UPDATE students SET {', '.join(updates)} WHERE id = ?", params)
    return get_student(student_id)


def get_active_goal(student_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM smart_goals WHERE student_id = ? ORDER BY id DESC LIMIT 1",
            (student_id,),
        ).fetchone()
        return dict(row) if row else None


def save_smart_goal(student_id: str, goal_data: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO smart_goals (
                student_id, subject, topic, specific_objective,
                measurable_metric, target_mastery_pct, achievable_scope,
                relevant_context, target_date, available_hours_per_week,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                goal_data["subject"],
                goal_data["topic"],
                goal_data["specific_objective"],
                goal_data["measurable_metric"],
                int(goal_data["target_mastery_pct"]),
                goal_data["achievable_scope"],
                goal_data["relevant_context"],
                goal_data["target_date"],
                float(goal_data["available_hours_per_week"]),
                goal_data.get("status", "ACTIVE"),
                now,
                now,
            ),
        )
        goal_id = cur.lastrowid
        row = cur.execute("SELECT * FROM smart_goals WHERE id = ?", (goal_id,)).fetchone()
        return dict(row)


def update_goal_schedule_params(
    goal_id: int,
    target_date: str | None = None,
    available_hours_per_week: float | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    updates = []
    params: list[Any] = []
    if target_date is not None:
        updates.append("target_date = ?")
        params.append(target_date)
    if available_hours_per_week is not None:
        updates.append("available_hours_per_week = ?")
        params.append(float(available_hours_per_week))
    if status is not None:
        updates.append("status = ?")
        params.append(status)
    updates.append("updated_at = ?")
    params.append(datetime.now(timezone.utc).isoformat())
    params.append(goal_id)

    with get_conn() as conn:
        conn.execute(f"UPDATE smart_goals SET {', '.join(updates)} WHERE id = ?", params)
        row = conn.execute("SELECT * FROM smart_goals WHERE id = ?", (goal_id,)).fetchone()
        if not row:
            raise KeyError(f"Goal '{goal_id}' not found.")
        return dict(row)


def save_learning_plan(
    student_id: str,
    goal_id: int,
    plan_dict: dict[str, Any],
    status: str = "PENDING_APPROVAL",
    teacher_notes: str = "",
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM learning_plans WHERE student_id = ? AND goal_id = ?",
            (student_id, goal_id),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE learning_plans
                SET plan_json = ?, status = ?, teacher_notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (json.dumps(plan_dict), status, teacher_notes, now, existing["id"]),
            )
            plan_id = existing["id"]
        else:
            cur = conn.execute(
                """
                INSERT INTO learning_plans (student_id, goal_id, plan_json, status, teacher_notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (student_id, goal_id, json.dumps(plan_dict), status, teacher_notes, now),
            )
            plan_id = cur.lastrowid

        row = conn.execute("SELECT * FROM learning_plans WHERE id = ?", (plan_id,)).fetchone()
        res = dict(row)
        res["plan"] = json.loads(res.pop("plan_json"))
        return res


def get_latest_learning_plan(student_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM learning_plans WHERE student_id = ? ORDER BY id DESC LIMIT 1",
            (student_id,),
        ).fetchone()
        if not row:
            return None
        res = dict(row)
        res["plan"] = json.loads(res.pop("plan_json"))
        return res


def record_assessment(
    student_id: str,
    goal_id: int | None,
    topic: str,
    score_pct: int,
    mastery_threshold: int,
    passed: bool,
    knowledge_gaps: list[str],
    feedback: str,
    requires_hitl_review: bool,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    hitl_status = "PENDING_TEACHER_REVIEW" if requires_hitl_review else "NONE"
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO assessments (
                student_id, goal_id, topic, score_pct, mastery_threshold,
                passed, knowledge_gaps, feedback, requires_hitl_review,
                hitl_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                goal_id,
                topic,
                score_pct,
                mastery_threshold,
                int(passed),
                json.dumps(knowledge_gaps),
                feedback,
                int(requires_hitl_review),
                hitl_status,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM assessments WHERE id = ?", (cur.lastrowid,)).fetchone()
        res = dict(row)
        res["passed"] = bool(res["passed"])
        res["requires_hitl_review"] = bool(res["requires_hitl_review"])
        res["knowledge_gaps"] = json.loads(res["knowledge_gaps"])
        return res


def get_student_assessments(student_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM assessments WHERE student_id = ? ORDER BY id DESC",
            (student_id,),
        ).fetchall()
        out = []
        for row in rows:
            res = dict(row)
            res["passed"] = bool(res["passed"])
            res["requires_hitl_review"] = bool(res["requires_hitl_review"])
            res["knowledge_gaps"] = json.loads(res["knowledge_gaps"])
            out.append(res)
        return out


def create_hitl_item(
    student_id: str,
    action_type: str,
    title: str,
    details: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT * FROM hitl_queue WHERE student_id = ? AND action_type = ? AND status = 'PENDING' ORDER BY id DESC LIMIT 1",
            (student_id, action_type),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE hitl_queue SET title = ?, details = ?, payload_json = ?, created_at = ? WHERE id = ?",
                (title, details, json.dumps(payload or {}), now, existing["id"]),
            )
            row = conn.execute("SELECT * FROM hitl_queue WHERE id = ?", (existing["id"],)).fetchone()
        else:
            cur = conn.execute(
                """
                INSERT INTO hitl_queue (student_id, action_type, title, details, payload_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (student_id, action_type, title, details, json.dumps(payload or {}), now),
            )
            row = conn.execute("SELECT * FROM hitl_queue WHERE id = ?", (cur.lastrowid,)).fetchone()
        res = dict(row)
        res["payload"] = json.loads(res.pop("payload_json"))
        return res


def list_hitl_items(student_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM hitl_queue WHERE 1=1"
    params: list[Any] = []
    if student_id:
        query += " AND student_id = ?"
        params.append(student_id)
    if status:
        query += " AND status = ?"
        params.append(status)
    query += " ORDER BY id DESC"

    with get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
        out = []
        for row in rows:
            res = dict(row)
            res["payload"] = json.loads(res.pop("payload_json"))
            out.append(res)
        return out


def resolve_hitl_item(item_id: int, decision: str, teacher_comment: str = "") -> dict[str, Any]:
    """
    decision: 'APPROVED', 'REJECTED', or 'INTERVENED'
    Updates linked learning plan or assessment statuses cleanly.
    """
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM hitl_queue WHERE id = ?", (item_id,)).fetchone()
        if not row:
            raise KeyError(f"HITL item '{item_id}' not found.")

        conn.execute(
            "UPDATE hitl_queue SET status = ?, teacher_comment = ?, resolved_at = ? WHERE id = ?",
            (decision, teacher_comment, now, item_id),
        )
        student_id = row["student_id"]
        action_type = row["action_type"]
        payload = json.loads(row["payload_json"])

        if action_type in ("PLAN_APPROVAL", "GOAL_RECALCULATION_REVIEW") and "goal_id" in payload:
            plan_status = "APPROVED" if decision == "APPROVED" else "REVISION_REQUESTED"
            conn.execute(
                "UPDATE learning_plans SET status = ?, teacher_notes = ?, updated_at = ? WHERE student_id = ? AND goal_id = ?",
                (plan_status, teacher_comment, now, student_id, payload["goal_id"]),
            )
        elif action_type == "LOW_MASTERY_INTERVENTION":
            conn.execute(
                "UPDATE assessments SET hitl_status = ? WHERE student_id = ? AND hitl_status = 'PENDING_TEACHER_REVIEW'",
                (decision, student_id),
            )

        updated = conn.execute("SELECT * FROM hitl_queue WHERE id = ?", (item_id,)).fetchone()
        res = dict(updated)
        res["payload"] = json.loads(res.pop("payload_json"))
        return res

"""
SQLite Persistence Layer for the Personalized Adaptive Teaching Agent.
Manages:
- Multi-student registration, secure PBKDF2 password authentication, and Teacher/Admin accounts
- Preserved demo personas (Aarav Sharma, Maya Lin, Rohan Verma) + newly registered students
- Isolated per-student chat history, custom topics, topic roadmaps, SMART goals,
  personalized learning plans, assessments, recommendations, and HITL review items.
"""

import hashlib
import hmac
import json
import os
import re
import secrets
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


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random per-user salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000).hex()
    return f"{salt_hex}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not password or "$" not in (stored_hash or ""):
        return False
    salt_hex, expected_digest = stored_hash.split("$", 1)
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000).hex()
    return hmac.compare_digest(candidate, expected_digest)


def _generate_unique_student_id(conn: sqlite3.Connection, name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:14] or "learner"
    for _ in range(20):
        candidate = f"stu-{slug}-{secrets.token_hex(2)}"
        exists = conn.execute("SELECT 1 FROM students WHERE id = ?", (candidate,)).fetchone()
        if not exists:
            return candidate
    return f"stu-{secrets.token_hex(4)}"


def init_db(seed: bool = True) -> None:
    """Create tables if needed, migrate columns on existing DBs, and seed defaults."""
    with get_conn() as conn:
        cur = conn.cursor()

        cur.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE,
                password_hash TEXT NOT NULL DEFAULT '',
                role TEXT NOT NULL DEFAULT 'student',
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
                custom_topics TEXT NOT NULL DEFAULT '[]',
                topic_roadmaps TEXT NOT NULL DEFAULT '{}',
                recommendations TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL
            )
        """)

        # Migrate older databases safely without losing existing student rows
        existing_cols = {
            r["name"] for r in cur.execute("PRAGMA table_info(students)").fetchall()
        }
        migrations = [
            ("email", "ALTER TABLE students ADD COLUMN email TEXT"),
            ("password_hash", "ALTER TABLE students ADD COLUMN password_hash TEXT NOT NULL DEFAULT ''"),
            ("role", "ALTER TABLE students ADD COLUMN role TEXT NOT NULL DEFAULT 'student'"),
            ("custom_topics", "ALTER TABLE students ADD COLUMN custom_topics TEXT NOT NULL DEFAULT '[]'"),
            ("topic_roadmaps", "ALTER TABLE students ADD COLUMN topic_roadmaps TEXT NOT NULL DEFAULT '{}'"),
            ("recommendations", "ALTER TABLE students ADD COLUMN recommendations TEXT NOT NULL DEFAULT '[]'"),
        ]
        for col_name, ddl in migrations:
            if col_name not in existing_cols:
                cur.execute(ddl)
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_students_email ON students(email) WHERE email IS NOT NULL")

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
    """Seed the 3 preserved demo student personas + Teacher/Admin account if missing."""
    now = datetime.now(timezone.utc).isoformat()
    demo_pw = os.getenv("DEMO_STUDENT_PASSWORD", "demo123")
    teacher_pw = os.getenv("TEACHER_ADMIN_PASSWORD", "teacher123")

    personas = [
        {
            "id": "aarav",
            "name": "Aarav Sharma",
            "email": "aarav@demo.edu",
            "password": demo_pw,
            "role": "student",
            "proficiency": "Beginner",
            "strengths": [
                "Visual pattern recognition",
                "Asks thoughtful clarifying questions",
                "Strong everyday intuition",
            ],
            "weaknesses": [
                "Call stack mental model",
                "Base-case termination conditions",
                "Translating ideas into formal syntax",
            ],
            "teaching_preference": "Diagram / Visual",
            "available_hours_per_week": 6.0,
            "overall_mastery": 30,
            "topic_mastery": {
                "Recursion in Programming": 30,
                "Newton's Third Law of Motion": 35,
                "Photosynthesis & Cellular Respiration": 40,
                "Supply and Demand in Economics": 25,
            },
            "identified_gaps": [
                "Base-case termination prevents infinite call stack growth",
                "How recursive stack frames unwind after hitting the base case",
            ],
            "chat_history": [],
            "recent_feedback": [
                {
                    "timestamp": now,
                    "focus": "Baseline Understanding",
                    "trend": "Starting",
                    "summary": "Aarav connects well with visual flows; focusing first on how recursive calls stack and unwind.",
                }
            ],
            "active_topic": "Recursion in Programming",
            "recommendations": [
                "Start with visual call-stack diagrams on base-case termination before tracing multi-branch recursion."
            ],
            "goal": {
                "subject": "Computer Science",
                "topic": "Recursion in Programming",
                "specific_objective": "Explain and trace recursive functions with clear base cases and stack unwinding.",
                "measurable_metric": "Achieve >= 80% on the Recursion & Call Stack mastery assessment.",
                "target_mastery_pct": 80,
                "achievable_scope": "6 hrs/week focused on foundational tracing and base-case drills.",
                "relevant_context": "Prepares for foundational data structures (trees & divide-and-conquer).",
                "target_date": _future_date(14),
            },
        },
        {
            "id": "maya",
            "name": "Maya Lin",
            "email": "maya@demo.edu",
            "password": demo_pw,
            "role": "student",
            "proficiency": "Intermediate",
            "strengths": [
                "Comfortable with iterative loops and algebra",
                "Fast conceptual synthesis",
                "Good real-world reasoning",
            ],
            "weaknesses": [
                "Distinguishing action-reaction force pairs acting on separate bodies",
                "Evaluating recursive time complexity",
            ],
            "teaching_preference": "Analogy",
            "available_hours_per_week": 8.0,
            "overall_mastery": 55,
            "topic_mastery": {
                "Recursion in Programming": 60,
                "Newton's Third Law of Motion": 50,
                "Photosynthesis & Cellular Respiration": 65,
                "Supply and Demand in Economics": 55,
            },
            "identified_gaps": [
                "Why equal and opposite forces do not cancel out when acting on different objects",
            ],
            "chat_history": [],
            "recent_feedback": [
                {
                    "timestamp": now,
                    "focus": "Conceptual Transfer",
                    "trend": "Improving",
                    "summary": "Maya grasps formulas quickly; strengthening intuitive models for multi-body force interactions.",
                }
            ],
            "active_topic": "Newton's Third Law of Motion",
            "recommendations": [
                "Practice drawing separate free-body diagrams for each object in an interaction pair."
            ],
            "goal": {
                "subject": "Physics",
                "topic": "Newton's Third Law of Motion",
                "specific_objective": "Analyze action-reaction force pairs and net acceleration across interacting objects.",
                "measurable_metric": "Score >= 85% on Classical Mechanics force-pair scenarios.",
                "target_mastery_pct": 85,
                "achievable_scope": "8 hrs/week combining analogy walkthroughs and free-body reasoning.",
                "relevant_context": "Core foundation for momentum conservation and dynamics.",
                "target_date": _future_date(21),
            },
        },
        {
            "id": "rohan",
            "name": "Rohan Verma",
            "email": "rohan@demo.edu",
            "password": demo_pw,
            "role": "student",
            "proficiency": "Advanced",
            "strengths": [
                "Strong algorithmic rigor",
                "Rapid problem decomposition",
                "Quantitative modeling",
            ],
            "weaknesses": [
                "Supply-shock equilibrium dynamics under inelastic demand",
                "Linking macroeconomic shifts to price elasticity",
            ],
            "teaching_preference": "Practice-First",
            "available_hours_per_week": 10.0,
            "overall_mastery": 72,
            "topic_mastery": {
                "Recursion in Programming": 88,
                "Newton's Third Law of Motion": 80,
                "Photosynthesis & Cellular Respiration": 70,
                "Supply and Demand in Economics": 52,
            },
            "identified_gaps": [
                "Distinguishing movement along a curve vs. shift of the supply curve",
            ],
            "chat_history": [],
            "recent_feedback": [
                {
                    "timestamp": now,
                    "focus": "Applied Mastery",
                    "trend": "Steady",
                    "summary": "Rohan thrives on practice-first problems; targeting supply-shock curve shifts with applied market cases.",
                }
            ],
            "active_topic": "Supply and Demand in Economics",
            "recommendations": [
                "Tackle applied supply-shock scenarios comparing elastic vs. inelastic demand responses."
            ],
            "goal": {
                "subject": "Economics",
                "topic": "Supply and Demand in Economics",
                "specific_objective": "Predict equilibrium price and quantity changes under simultaneous supply/demand shocks.",
                "measurable_metric": "Achieve >= 90% on Applied Market Equilibrium diagnostics.",
                "target_mastery_pct": 90,
                "achievable_scope": "10 hrs/week solving applied equilibrium shifts and elasticity scenarios.",
                "relevant_context": "Prepares for quantitative microeconomics & pricing strategy.",
                "target_date": _future_date(10),
            },
        },
        {
            "id": "teacher",
            "name": "Prof. Ananya Rao",
            "email": "teacher@demo.edu",
            "password": teacher_pw,
            "role": "teacher",
            "proficiency": "Advanced",
            "strengths": ["Curriculum design", "Diagnostic intervention"],
            "weaknesses": [],
            "teaching_preference": "Crisp Bullets",
            "available_hours_per_week": 20.0,
            "overall_mastery": 100,
            "topic_mastery": {},
            "identified_gaps": [],
            "chat_history": [],
            "recent_feedback": [],
            "active_topic": "Recursion in Programming",
            "recommendations": [],
            "goal": None,
        },
    ]

    with get_conn() as conn:
        cur = conn.cursor()
        for p in personas:
            row = cur.execute("SELECT id, email, password_hash FROM students WHERE id = ?", (p["id"],)).fetchone()
            if row is None:
                cur.execute(
                    """
                    INSERT INTO students (
                        id, name, email, password_hash, role, proficiency, strengths, weaknesses,
                        teaching_preference, available_hours_per_week,
                        overall_mastery, topic_mastery, identified_gaps,
                        chat_history, recent_feedback, active_topic,
                        custom_topics, topic_roadmaps, recommendations, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["id"],
                        p["name"],
                        p["email"],
                        hash_password(p["password"]),
                        p["role"],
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
                        json.dumps([]),
                        json.dumps({}),
                        json.dumps(p["recommendations"]),
                        now,
                    ),
                )

                g = p["goal"]
                if g:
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
            else:
                # Backfill email/password/role for migrated pre-existing demo rows
                if not row["email"] or not row["password_hash"]:
                    cur.execute(
                        "UPDATE students SET email = ?, password_hash = ?, role = ? WHERE id = ?",
                        (p["email"], hash_password(p["password"]), p["role"], p["id"]),
                    )


def _deserialize_student(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"] or "",
        "role": row["role"] or "student",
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
        "custom_topics": json.loads(row["custom_topics"] or "[]"),
        "topic_roadmaps": json.loads(row["topic_roadmaps"] or "{}"),
        "recommendations": json.loads(row["recommendations"] or "[]"),
        "updated_at": row["updated_at"],
    }


def register_student(
    name: str,
    email: str,
    password: str,
    proficiency: str = "Beginner",
    teaching_preference: str = "Analogy",
    available_hours_per_week: float = 6.0,
    initial_topic: str = "Recursion in Programming",
) -> dict[str, Any]:
    """
    Register a new student with unique auto-generated student ID, salted password hash,
    and an initial SMART goal in SQLite.
    """
    clean_name = (name or "").strip()
    clean_email = (email or "").strip().lower()
    if len(clean_name) < 2:
        raise ValueError("Please enter a valid full name (at least 2 characters).")
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", clean_email):
        raise ValueError("Please enter a valid email address.")
    if not password or len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")
    if proficiency not in ("Beginner", "Intermediate", "Advanced"):
        proficiency = "Beginner"

    baseline_mastery = {"Beginner": 20, "Intermediate": 45, "Advanced": 70}[proficiency]
    target_mastery = {"Beginner": 80, "Intermediate": 85, "Advanced": 90}[proficiency]
    now = datetime.now(timezone.utc).isoformat()

    with get_conn() as conn:
        dup = conn.execute("SELECT id FROM students WHERE lower(email) = ?", (clean_email,)).fetchone()
        if dup:
            raise ValueError(f"An account with email '{clean_email}' already exists.")

        student_id = _generate_unique_student_id(conn, clean_name)
        topic = (initial_topic or "Recursion in Programming").strip()

        conn.execute(
            """
            INSERT INTO students (
                id, name, email, password_hash, role, proficiency, strengths, weaknesses,
                teaching_preference, available_hours_per_week,
                overall_mastery, topic_mastery, identified_gaps,
                chat_history, recent_feedback, active_topic,
                custom_topics, topic_roadmaps, recommendations, updated_at
            ) VALUES (?, ?, ?, ?, 'student', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                clean_name,
                clean_email,
                hash_password(password),
                proficiency,
                json.dumps(["Motivated self-directed learner"]),
                json.dumps([f"Building foundational mastery in {topic}"]),
                teaching_preference,
                float(available_hours_per_week),
                baseline_mastery,
                json.dumps({topic: baseline_mastery}),
                json.dumps([f"Baseline assessment pending for {topic}"]),
                json.dumps([]),
                json.dumps([
                    {
                        "timestamp": now,
                        "focus": "Account Created",
                        "trend": "Starting",
                        "summary": f"Welcome {clean_name}! Profile initialized at {proficiency} level with {teaching_preference} preference.",
                    }
                ]),
                topic,
                json.dumps([] if topic in ("Recursion in Programming", "Newton's Third Law of Motion", "Photosynthesis & Cellular Respiration", "Supply and Demand in Economics") else [topic]),
                json.dumps({}),
                json.dumps([f"Begin with core principles of {topic} using {teaching_preference} explanations."]),
                now,
            ),
        )

        conn.execute(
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
                "Computer Science" if topic == "Recursion in Programming" else "Personalized Study",
                topic,
                f"Develop strong {proficiency}-level mastery of {topic} and apply key concepts accurately.",
                f"Achieve >= {target_mastery}% on the {topic} mastery assessment.",
                target_mastery,
                f"{float(available_hours_per_week)} hrs/week personalized study plan.",
                f"Registered learner goal tailored to {proficiency} level.",
                _future_date(14),
                float(available_hours_per_week),
                "ACTIVE",
                now,
                now,
            ),
        )

    return get_student(student_id)


def authenticate_user(identifier: str, password: str, required_role: str | None = None) -> tuple[bool, dict[str, Any] | None, str]:
    """
    Authenticate a student or teacher by email OR unique ID and password.
    Returns (success, user_dict_without_hash, message).
    """
    ident = (identifier or "").strip().lower()
    if not ident or not password:
        return False, None, "Please enter both email/ID and password."

    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM students WHERE lower(email) = ? OR lower(id) = ?",
            (ident, ident),
        ).fetchone()
        if not row:
            return False, None, f"No account found matching '{identifier}'."
        if required_role and (row["role"] or "student") != required_role:
            return False, None, f"Account '{row['name']}' does not have '{required_role}' access."
        if not verify_password(password, row["password_hash"]):
            return False, None, "Incorrect password. Please try again."
        user = _deserialize_student(row)
        return True, user, f"Authenticated as {user['name']} ({user['role']})."


def list_students(include_teachers: bool = False) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if include_teachers:
            rows = conn.execute("SELECT * FROM students ORDER BY id").fetchall()
        else:
            rows = conn.execute("SELECT * FROM students WHERE role = 'student' ORDER BY id").fetchall()
        return [_deserialize_student(r) for r in rows]


def get_student(student_id: str) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        if not row:
            raise KeyError(f"Student '{student_id}' not found.")
        return _deserialize_student(row)


def update_student_fields(student_id: str, **fields: Any) -> dict[str, Any]:
    json_fields = {
        "strengths",
        "weaknesses",
        "topic_mastery",
        "identified_gaps",
        "chat_history",
        "recent_feedback",
        "custom_topics",
        "topic_roadmaps",
        "recommendations",
    }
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

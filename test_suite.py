"""
Comprehensive Automated Unit & Integration Test Suite for the
Personalized Adaptive Teaching Agent (V3).
Tests:
1. Preserved demo personas (Aarav, Maya, Rohan) + Teacher/Admin account
2. Multi-student registration, unique ID generation, secure login, and Teacher/Admin roster
3. Persistence across logout & re-login + strict per-student isolation
4. Unlimited custom topic selection, suggestions, learning levels, and dynamic roadmaps
5. Curriculum RAG retrieval + honest fallback notice when no catalog match exists
6. All 5 teaching styles on custom & predefined topics
7. SMART goal validation, custom topic learning plans, & schedule recalculation
8. Assessment -> Gap/Strength/Weakness ID -> Adaptive Remediation -> Recommendations -> HITL
9. FastAPI REST API & Gradio frontend mount verification
"""

import os
import re
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

# Point tests to an isolated temporary SQLite database before importing app/database
_TEMP_DIR = tempfile.TemporaryDirectory()
os.environ["TEACHING_DB_PATH"] = str(Path(_TEMP_DIR.name) / "test_teaching_agent_v3.db")

from fastapi.testclient import TestClient

from app import app as mounted_app
from app import fastapi_app
from curriculum_rag import get_curriculum_map, retrieve_curriculum_context, suggest_topics
from database import (
    authenticate_user,
    get_active_goal,
    get_latest_learning_plan,
    get_student,
    init_db,
    list_students,
    register_student,
    resolve_hitl_item,
)
from orchestrator import (
    run_custom_topic_orchestration,
    run_goal_planning_orchestration,
    run_teaching_orchestration,
)
from planner import validate_smart_goal
from teacher_engine import ALL_TEACHING_STYLES


class TeachingAgentV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db(seed=True)
        cls.api_client = TestClient(fastapi_app)
        cls.mounted_client = TestClient(mounted_app)

    @classmethod
    def tearDownClass(cls):
        _TEMP_DIR.cleanup()

    def test_01_preserved_demo_personas_and_teacher_account(self):
        students = list_students()
        ids = {s["id"] for s in students}
        self.assertTrue({"aarav", "maya", "rohan"}.issubset(ids))

        aarav = get_student("aarav")
        self.assertEqual(aarav["name"], "Aarav Sharma")
        self.assertEqual(aarav["proficiency"], "Beginner")
        self.assertNotIn("password_hash", aarav)

        # Verify preserved demo login & Teacher/Admin login
        ok_s, s_user, _ = authenticate_user("aarav@demo.edu", "demo123", required_role="student")
        self.assertTrue(ok_s)
        self.assertEqual(s_user["id"], "aarav")

        ok_t, t_user, _ = authenticate_user("teacher@demo.edu", "teacher123", required_role="teacher")
        self.assertTrue(ok_t)
        self.assertEqual(t_user["role"], "teacher")

        # Reject wrong password & wrong role
        bad_pw, _, _ = authenticate_user("aarav@demo.edu", "wrongpw")
        self.assertFalse(bad_pw)
        bad_role, _, _ = authenticate_user("aarav@demo.edu", "demo123", required_role="teacher")
        self.assertFalse(bad_role)

    def test_02_student_registration_login_and_persistence(self):
        reg_resp = self.api_client.post(
            "/api/auth/register",
            json={
                "name": "Priya Patel",
                "email": "priya.patel@example.com",
                "password": "securepass",
                "proficiency": "Intermediate",
                "teaching_preference": "Examples",
                "available_hours_per_week": 9.0,
                "initial_topic": "SQL Joins & Indexing",
            },
        )
        self.assertEqual(reg_resp.status_code, 200)
        created = reg_resp.json()["student"]
        priya_id = created["id"]
        self.assertTrue(priya_id.startswith("stu-priya-patel-") or priya_id.startswith("stu-"))
        self.assertNotIn("password_hash", created)

        # Duplicate email rejected
        dup_resp = self.api_client.post(
            "/api/auth/register",
            json={
                "name": "Priya Duplicate",
                "email": "priya.patel@example.com",
                "password": "securepass",
                "proficiency": "Beginner",
                "teaching_preference": "Analogy",
            },
        )
        self.assertEqual(dup_resp.status_code, 400)

        # Newly registered student appears automatically in student list & admin roster
        all_ids = {s["id"] for s in self.api_client.get("/api/students").json()["students"]}
        self.assertIn(priya_id, all_ids)
        admin_ids = {s["id"] for s in self.api_client.get("/api/admin/students").json()["students"]}
        self.assertIn(priya_id, admin_ids)

        # Login with newly registered credentials
        login_resp = self.api_client.post(
            "/api/auth/login",
            json={"identifier": "priya.patel@example.com", "password": "securepass", "required_role": "student"},
        )
        self.assertEqual(login_resp.status_code, 200)
        self.assertEqual(login_resp.json()["user"]["id"], priya_id)

    def test_03_rag_hit_vs_honest_fallback_and_topic_suggestions(self):
        # Topic suggestions while typing
        sugg = suggest_topics("quantum")
        self.assertTrue(any("Quantum" in s for s in sugg))

        # Predefined topic -> RAG available
        rag_hit = retrieve_curriculum_context(
            topic="Recursion in Programming",
            goal_text="Trace base cases and stack unwinding",
            knowledge_gaps=["Base-case termination"],
            proficiency="Beginner",
            use_embeddings=True,
        )
        self.assertTrue(rag_hit["rag_available"])
        self.assertGreaterEqual(len(rag_hit["chunks"]), 1)
        self.assertEqual(rag_hit["fallback_notice"], "")

        # Out-of-catalog custom topic -> Honest fallback (no fake RAG chunks)
        rag_miss = retrieve_curriculum_context(
            topic="Kubernetes Pod Scheduling & Affinity",
            goal_text="Understand kube-scheduler filtering and scoring",
            proficiency="Intermediate",
            use_embeddings=True,
        )
        self.assertFalse(rag_miss["rag_available"])
        self.assertEqual(rag_miss["chunks"], [])
        self.assertIn("No pre-indexed curriculum documents", rag_miss["fallback_notice"])

    def test_04_custom_topic_roadmap_learning_levels_and_persistence(self):
        # Register a second student to test custom topic isolation across accounts
        kiran = register_student(
            name="Kiran Joshi",
            email="kiran@example.com",
            password="pass1234",
            proficiency="Beginner",
            teaching_preference="Analogy",
            available_hours_per_week=7.0,
        )

        # Run custom topic orchestration on an arbitrary custom topic at Advanced vs Beginner level
        res = run_custom_topic_orchestration(
            student_id=kiran["id"],
            custom_topic="Transformer Self-Attention Mechanism",
            proficiency="Intermediate",
            teaching_style="Diagram / Visual",
            use_embeddings=True,
        )
        updated = res["student"]
        roadmap = res["custom_roadmap"]
        self.assertEqual(updated["proficiency"], "Intermediate")
        self.assertIn(res["topic"], updated["custom_topics"])
        self.assertIn(res["topic"], updated["topic_roadmaps"])
        self.assertGreaterEqual(len(roadmap["subtopics"]), 4)
        self.assertFalse(res["rag_result"]["rag_available"])
        self.assertIsNotNone(res["plan_record"])
        self.assertGreaterEqual(len(res["plan_record"]["plan"]["weekly_schedule"]), 1)

        # Ensure Aarav's profile did NOT receive Kiran's custom topic
        aarav = get_student("aarav")
        self.assertNotIn(res["topic"], aarav["custom_topics"])

        # Re-authenticate Kiran (simulating logout & re-login) and verify full persistence
        ok, re_kiran, _ = authenticate_user("kiran@example.com", "pass1234")
        self.assertTrue(ok)
        self.assertIn(res["topic"], re_kiran["custom_topics"])
        self.assertIn(res["topic"], re_kiran["topic_roadmaps"])
        self.assertIsNotNone(get_active_goal(re_kiran["id"]))
        self.assertIsNotNone(get_latest_learning_plan(re_kiran["id"]))

    def test_05_smart_goal_validation_and_plan_recalculation(self):
        bad = validate_smart_goal(
            subject="Computer Science",
            topic="Recursion in Programming",
            specific_objective="Learn",
            measurable_metric="Pass",
            target_mastery_pct=80,
            target_date_str=(date.today() - timedelta(days=1)).isoformat(),
            available_hours_per_week=5,
        )
        self.assertFalse(bad["valid"])

        future_21 = (date.today() + timedelta(days=21)).isoformat()
        res1 = run_goal_planning_orchestration(
            student_id="maya",
            goal_input={
                "subject": "Physics",
                "topic": "Newton's Third Law of Motion",
                "specific_objective": "Master action-reaction force pairs on separate interacting bodies.",
                "measurable_metric": "Score >= 85% on Physics mechanics mastery assessment.",
                "target_mastery_pct": 85,
                "target_date": future_21,
                "available_hours_per_week": 7.0,
            },
            use_embeddings=False,
        )
        self.assertTrue(res1["goal_validation"]["valid"])
        self.assertEqual(res1["plan_record"]["plan"]["days_remaining"], 21)

        future_7 = (date.today() + timedelta(days=7)).isoformat()
        res2 = run_goal_planning_orchestration(
            student_id="maya",
            recalc_params={"target_date": future_7, "available_hours_per_week": 21.0},
            use_embeddings=False,
        )
        plan2 = res2["plan_record"]["plan"]
        self.assertEqual(plan2["days_remaining"], 7)
        self.assertEqual(plan2["daily_study_hours"], 3.0)
        resolved = resolve_hitl_item(res2["hitl_item"]["id"], "APPROVED", "Approved sprint for Maya.")
        self.assertEqual(resolved["status"], "APPROVED")

    def test_06_five_teaching_styles_on_custom_topic_and_learning_feedback(self):
        # Test all 5 styles on a custom topic via REST API
        comp_resp = self.api_client.post(
            "/api/teach/compare-styles",
            json={"student_id": "aarav", "topic": "Gradient Descent Optimization", "use_embeddings": False},
        )
        self.assertEqual(comp_resp.status_code, 200)
        payload = comp_resp.json()
        self.assertFalse(payload["rag_available"])
        styles = payload["styles"]
        self.assertIn("```", styles["diagram_visual"])
        self.assertIn("-", styles["crisp_bullets"])
        self.assertNotEqual(styles["analogy"], styles["examples"])
        self.assertNotEqual(styles["practice_first"], styles["crisp_bullets"])

        # Test tutoring orchestration & strength/weakness/recommendation extraction
        res = run_teaching_orchestration(
            student_id="aarav",
            topic="Recursion in Programming",
            teaching_style="Diagram / Visual",
            student_input="Recursion calls itself and stops when it hits a base case so the stack does not overflow.",
            use_embeddings=True,
        )
        t_eval = res["teaching_eval"]
        self.assertEqual(t_eval["active_teaching_style"], "Diagram / Visual")
        fb_lower = t_eval["learning_focused_feedback"].lower()
        self.assertIsNone(re.search(r"\b(streak|streaks|xp|leaderboard|badges)\b", fb_lower))
        self.assertGreaterEqual(len(res["student"]["recommendations"]), 1)

    def test_07_custom_topic_assessment_gaps_remediation_and_hitl(self):
        # Ensure custom topic assessment -> gaps -> adaptive teaching -> progress update -> HITL works
        gen_resp = self.api_client.post(
            "/api/assess/generate",
            json={"student_id": "rohan", "topic": "Bayesian Inference Basics", "use_embeddings": False},
        )
        self.assertEqual(gen_resp.status_code, 200)
        questions = gen_resp.json()["assessment"]["questions"]
        self.assertEqual(len(questions), 3)

        before_maya = get_student("maya")["overall_mastery"]
        sub_resp = self.api_client.post(
            "/api/assess/submit",
            json={
                "student_id": "rohan",
                "topic": "Bayesian Inference Basics",
                "questions": questions,
                "answers": [
                    "Prior and posterior mean the same thing.",
                    "Not sure how likelihood updates the prior.",
                    "I forgot Bayes theorem denominator.",
                ],
                "use_embeddings": False,
            },
        )
        self.assertEqual(sub_resp.status_code, 200)
        data = sub_resp.json()
        self.assertLess(data["assessment_eval"]["score_pct"], 90)
        self.assertGreaterEqual(len(data["assessment_eval"]["knowledge_gaps"]), 1)
        self.assertTrue(data["hitl_triggered"])
        self.assertEqual(get_student("maya")["overall_mastery"], before_maya)

    def test_08_gradio_mount_and_suggestion_endpoint(self):
        self.assertEqual(self.mounted_client.get("/").status_code, 200)
        self.assertEqual(self.api_client.get("/api/health").status_code, 200)
        sugg = self.api_client.get("/api/topics/suggest", params={"q": "sql"})
        self.assertEqual(sugg.status_code, 200)
        self.assertTrue(any("SQL" in s for s in sugg.json()["suggestions"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

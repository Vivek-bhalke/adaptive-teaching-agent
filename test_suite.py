"""
Comprehensive Automated Unit & Integration Test Suite for the
Personalized Adaptive Teaching Agent (V2).
Tests:
1. Multi-student persona seeding, isolation, and SQLite persistence
2. SMART goal validation & automatic learning plan recalculation
3. Curriculum mapping & RAG retrieval (including Gemini embeddings)
4. LangGraph agent orchestration & 5 distinct teaching styles
5. Assessment -> Evaluation -> Knowledge Gap ID -> Adaptive Teaching -> Progress Update
6. Human-in-the-Loop (HITL) approval & low-mastery intervention flow
7. FastAPI REST API & Gradio frontend mount verification
"""

import os
import re
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

# Point tests to an isolated temporary SQLite database before importing app/database
_TEMP_DIR = tempfile.TemporaryDirectory()
os.environ["TEACHING_DB_PATH"] = str(Path(_TEMP_DIR.name) / "test_teaching_agent.db")

from fastapi.testclient import TestClient

from app import fastapi_app, app as mounted_app
from curriculum_rag import get_curriculum_map, retrieve_curriculum_context
from database import (
    get_active_goal,
    get_latest_learning_plan,
    get_student,
    init_db,
    list_hitl_items,
    list_students,
    resolve_hitl_item,
)
from orchestrator import (
    run_assessment_orchestration,
    run_goal_planning_orchestration,
    run_teaching_orchestration,
)
from planner import validate_smart_goal
from teacher_engine import ALL_TEACHING_STYLES


class TeachingAgentIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db(seed=True)
        cls.api_client = TestClient(fastapi_app)
        cls.mounted_client = TestClient(mounted_app)

    @classmethod
    def tearDownClass(cls):
        _TEMP_DIR.cleanup()

    def test_01_three_distinct_students_and_isolation(self):
        students = list_students()
        self.assertEqual(len(students), 3)
        ids = {s["id"] for s in students}
        self.assertEqual(ids, {"aarav", "maya", "rohan"})

        aarav = get_student("aarav")
        maya = get_student("maya")
        rohan = get_student("rohan")

        self.assertEqual(aarav["proficiency"], "Beginner")
        self.assertEqual(maya["proficiency"], "Intermediate")
        self.assertEqual(rohan["proficiency"], "Advanced")
        self.assertNotEqual(aarav["teaching_preference"], maya["teaching_preference"])
        self.assertNotEqual(maya["teaching_preference"], rohan["teaching_preference"])

        # Each student has an active SMART goal
        for sid in ("aarav", "maya", "rohan"):
            goal = get_active_goal(sid)
            self.assertIsNotNone(goal)
            self.assertGreaterEqual(goal["target_mastery_pct"], 80)

    def test_02_smart_goal_validation_and_plan_recalculation(self):
        # Invalid SMART goal (past target date & short objective)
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
        self.assertGreaterEqual(len(bad["errors"]), 2)

        # Create valid SMART goal for Maya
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
        plan1 = res1["plan_record"]["plan"]
        self.assertEqual(plan1["days_remaining"], 21)
        self.assertEqual(plan1["available_hours_per_week"], 7.0)
        self.assertTrue(res1["hitl_triggered"])

        # Recalculate when target date and study hours change (e.g. compressed to 7 days & 21 hrs/wk)
        future_7 = (date.today() + timedelta(days=7)).isoformat()
        res2 = run_goal_planning_orchestration(
            student_id="maya",
            recalc_params={"target_date": future_7, "available_hours_per_week": 21.0},
            use_embeddings=False,
        )
        plan2 = res2["plan_record"]["plan"]
        self.assertEqual(plan2["days_remaining"], 7)
        self.assertEqual(plan2["available_hours_per_week"], 21.0)
        self.assertEqual(plan2["daily_study_hours"], 3.0)
        self.assertIn("Intensive", plan2["pacing_status"])

        # Verify HITL approval resolves the plan status
        hitl_id = res2["hitl_item"]["id"]
        resolved = resolve_hitl_item(hitl_id, "APPROVED", "Approved intensive 7-day sprint for Maya.")
        self.assertEqual(resolved["status"], "APPROVED")
        latest_plan = get_latest_learning_plan("maya")
        self.assertEqual(latest_plan["status"], "APPROVED")

    def test_03_curriculum_mapping_and_rag_retrieval(self):
        cmap = get_curriculum_map(subject="Computer Science", topic="Recursion in Programming")
        self.assertGreaterEqual(cmap["total_objectives"], 3)

        rag = retrieve_curriculum_context(
            topic="Recursion in Programming",
            goal_text="Trace call stack frames and base cases",
            knowledge_gaps=["Base-case termination prevents infinite call stack growth"],
            proficiency="Beginner",
            top_k=2,
            use_embeddings=True,
        )
        self.assertEqual(rag["mapped_subject"], "Computer Science")
        self.assertEqual(len(rag["chunks"]), 2)
        self.assertEqual(rag["chunks"][0]["topic"], "Recursion in Programming")

    def test_04_teaching_orchestration_isolation_and_learning_feedback(self):
        before_maya = get_student("maya")["overall_mastery"]
        before_rohan = get_student("rohan")["overall_mastery"]

        res = run_teaching_orchestration(
            student_id="aarav",
            topic="Recursion in Programming",
            teaching_style="Diagram / Visual",
            student_input="Recursion is a function calling itself, and a base case stops it so the call stack doesn't overflow.",
            use_embeddings=True,
        )
        t_eval = res["teaching_eval"]
        self.assertEqual(t_eval["active_teaching_style"], "Diagram / Visual")
        self.assertIn("```", t_eval["teacher_response"])
        # Ensure no addictive points/streaks in learning-focused feedback
        fb_lower = t_eval["learning_focused_feedback"].lower()
        self.assertIsNone(re.search(r"\b(streak|streaks|xp|leaderboard|badges)\b", fb_lower))

        # Ensure Aarav's chat persisted and Maya/Rohan were NOT modified
        aarav_after = get_student("aarav")
        self.assertGreaterEqual(len(aarav_after["chat_history"]), 2)
        self.assertEqual(get_student("maya")["overall_mastery"], before_maya)
        self.assertEqual(get_student("rohan")["overall_mastery"], before_rohan)

    def test_05_five_teaching_styles_api_and_genuine_differences(self):
        resp = self.api_client.post(
            "/api/teach/compare-styles",
            json={"student_id": "aarav", "topic": "Recursion in Programming", "use_embeddings": True},
        )
        self.assertEqual(resp.status_code, 200)
        styles = resp.json()["styles"]
        self.assertIn("```", styles["diagram_visual"])
        self.assertIn("-", styles["crisp_bullets"])
        self.assertNotEqual(styles["analogy"], styles["examples"])
        self.assertNotEqual(styles["practice_first"], styles["crisp_bullets"])

    def test_06_assessment_gap_id_adaptive_remediation_and_hitl(self):
        # Generate questions via API
        gen_resp = self.api_client.post(
            "/api/assess/generate",
            json={"student_id": "rohan", "topic": "Supply and Demand in Economics", "use_embeddings": True},
        )
        self.assertEqual(gen_resp.status_code, 200)
        questions = gen_resp.json()["assessment"]["questions"]
        self.assertEqual(len(questions), 3)

        before_aarav_mastery = get_student("aarav")["topic_mastery"]["Supply and Demand in Economics"]

        # Submit intentionally weak answers for Rohan to trigger Knowledge Gap ID, Adaptive Teaching, Progress Update, and HITL Intervention
        sub_resp = self.api_client.post(
            "/api/assess/submit",
            json={
                "student_id": "rohan",
                "topic": "Supply and Demand in Economics",
                "questions": questions,
                "answers": [
                    "I think price changes always shift the whole supply curve.",
                    "Not sure what causes a shortage vs surplus.",
                    "I don't know how elasticity changes the price spike."
                ],
                "use_embeddings": True,
            },
        )
        self.assertEqual(sub_resp.status_code, 200)
        data = sub_resp.json()
        self.assertLess(data["assessment_eval"]["score_pct"], 90)
        self.assertGreaterEqual(len(data["assessment_eval"]["knowledge_gaps"]), 1)
        self.assertTrue(len(data["remediation"]["teacher_response"]) > 30)
        self.assertTrue(data["hitl_triggered"])

        # Verify Aarav's Economics mastery was untouched (strict isolation)
        self.assertEqual(get_student("aarav")["topic_mastery"]["Supply and Demand in Economics"], before_aarav_mastery)

        # Verify HITL item exists and can be resolved with teacher intervention
        pending = self.api_client.get("/api/hitl/pending", params={"student_id": "rohan"}).json()["items"]
        self.assertGreaterEqual(len(pending), 1)
        item_id = pending[0]["id"]
        res_hitl = self.api_client.post(
            f"/api/hitl/{item_id}/resolve",
            json={"decision": "INTERVENED", "teacher_comment": "Walk through supply curve shifts vs movements with real oil shock numbers."},
        )
        self.assertEqual(res_hitl.status_code, 200)
        self.assertEqual(res_hitl.json()["item"]["status"], "INTERVENED")

    def test_07_gradio_frontend_and_rest_api_endpoints(self):
        # Gradio mounted root
        r_ui = self.mounted_client.get("/")
        self.assertEqual(r_ui.status_code, 200)

        # REST health & students & preference update
        self.assertEqual(self.api_client.get("/api/health").json()["students_count"], 3)
        pref_r = self.api_client.put(
            "/api/students/aarav/preference",
            json={"teaching_preference": ALL_TEACHING_STYLES[0], "active_topic": "Recursion in Programming"},
        )
        self.assertEqual(pref_r.status_code, 200)
        self.assertEqual(pref_r.json()["student"]["teaching_preference"], ALL_TEACHING_STYLES[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
Unified FastAPI Backend + Gradio 6 Frontend for the Personalized Adaptive Teaching Agent (V3).
Supports:
- Complete Multi-Student Registration, PBKDF2 Authentication, Preserved Demo Personas & Teacher/Admin Mode
- Unlimited Custom Topic Selection (searchable input, live suggestions, "Enter Your Own Topic", Beginner/Intermediate/Advanced)
- Dynamic Custom Topic Roadmaps, Curriculum RAG (with honest fallback notice), 5 Teaching Styles
- SMART Goals & Auto-Recalculating Daily/Weekly Learning Plans
- Assessment -> Evaluation -> Knowledge Gap & Strength/Weakness ID -> Adaptive Remediation -> Recommendations -> Progress Update
- LangGraph Agent Orchestration & Human-in-the-Loop (HITL) Teacher Console
"""

import os
from datetime import date, timedelta
from typing import Any

import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from curriculum_rag import (
    PREDEFINED_TOPICS,
    SUBJECT_TOPIC_MAP,
    get_curriculum_map,
    retrieve_curriculum_context,
    suggest_topics,
)
from database import (
    authenticate_user,
    get_active_goal,
    get_latest_learning_plan,
    get_student,
    get_student_assessments,
    init_db,
    list_hitl_items,
    list_students,
    register_student,
    resolve_hitl_item,
    save_learning_plan,
    update_student_fields,
)
from orchestrator import (
    run_assessment_orchestration,
    run_custom_topic_orchestration,
    run_goal_planning_orchestration,
    run_teaching_orchestration,
)
from planner import format_learning_plan_markdown, generate_learning_plan
from teacher_engine import (
    ALL_TEACHING_STYLES,
    demonstrate_all_five_styles,
    generate_assessment_questions,
    start_topic_session,
)

CUSTOM_TOPIC_OPTION = "Enter Your Own Topic"

# Initialize SQLite database & seed default personas + baseline plans
init_db(seed=True)
for _s in list_students():
    if get_latest_learning_plan(_s["id"]) is None:
        _g = get_active_goal(_s["id"])
        if _g:
            _plan = generate_learning_plan(_s, _g)
            save_learning_plan(_s["id"], _g["id"], _plan, status="APPROVED", teacher_notes="Baseline seeded plan")


# -----------------------------------------------------------------------------
# FASTAPI BACKEND API
# -----------------------------------------------------------------------------

fastapi_app = FastAPI(
    title="Personalized Adaptive Teaching Agent API",
    description="Multi-student registration/login, unlimited custom topics, SMART goals, Curriculum RAG, 5 teaching styles, assessments, and HITL.",
    version="3.0.0",
)


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    proficiency: str = "Beginner"
    teaching_preference: str = "Analogy"
    available_hours_per_week: float = Field(default=6.0, gt=0, le=60)
    initial_topic: str = "Recursion in Programming"


class LoginRequest(BaseModel):
    identifier: str
    password: str
    required_role: str | None = None


class PreferenceUpdateRequest(BaseModel):
    teaching_preference: str
    active_topic: str | None = None
    proficiency: str | None = None


class CustomTopicRequest(BaseModel):
    student_id: str
    custom_topic: str
    proficiency: str | None = None
    teaching_style: str | None = None
    use_embeddings: bool = True


class GoalCreateRequest(BaseModel):
    student_id: str
    subject: str
    topic: str
    specific_objective: str
    measurable_metric: str
    target_mastery_pct: int = Field(ge=50, le=100)
    target_date: str
    available_hours_per_week: float = Field(gt=0, le=60)
    relevant_context: str = ""


class GoalRecalculateRequest(BaseModel):
    student_id: str
    target_date: str | None = None
    available_hours_per_week: float | None = None


class CurriculumRetrieveRequest(BaseModel):
    topic: str
    goal_text: str = ""
    knowledge_gaps: list[str] = []
    proficiency: str = "Beginner"
    top_k: int = 3
    use_embeddings: bool = True


class TeachRequest(BaseModel):
    student_id: str
    topic: str | None = None
    teaching_style: str | None = None
    student_input: str
    use_embeddings: bool = True


class CompareStylesRequest(BaseModel):
    student_id: str
    topic: str
    use_embeddings: bool = True


class AssessGenerateRequest(BaseModel):
    student_id: str
    topic: str
    use_embeddings: bool = True


class AssessSubmitRequest(BaseModel):
    student_id: str
    topic: str
    questions: list[dict[str, Any]]
    answers: list[str]
    use_embeddings: bool = True


class HITLResolveRequest(BaseModel):
    decision: str  # APPROVED, REJECTED, INTERVENED
    teacher_comment: str = ""


@fastapi_app.get("/api/health")
def api_health():
    return {"status": "ok", "students_count": len(list_students())}


@fastapi_app.post("/api/auth/register")
def api_register(req: RegisterRequest):
    if req.teaching_preference not in ALL_TEACHING_STYLES:
        raise HTTPException(status_code=400, detail=f"Invalid style. Choose from {ALL_TEACHING_STYLES}")
    try:
        student = register_student(
            name=req.name,
            email=req.email,
            password=req.password,
            proficiency=req.proficiency,
            teaching_preference=req.teaching_preference,
            available_hours_per_week=req.available_hours_per_week,
            initial_topic=req.initial_topic,
        )
        goal = get_active_goal(student["id"])
        plan_rec = None
        if goal:
            plan_dict = generate_learning_plan(student, goal)
            plan_rec = save_learning_plan(student["id"], goal["id"], plan_dict, status="PENDING_APPROVAL")
        return {"student": student, "goal": goal, "learning_plan": plan_rec}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@fastapi_app.post("/api/auth/login")
def api_login(req: LoginRequest):
    ok, user, msg = authenticate_user(req.identifier, req.password, required_role=req.required_role)
    if not ok:
        raise HTTPException(status_code=401, detail=msg)
    return {"authenticated": True, "message": msg, "user": user}


@fastapi_app.get("/api/students")
def api_list_students():
    return {"students": list_students()}


@fastapi_app.get("/api/admin/students")
def api_admin_students():
    rows = []
    for s in list_students():
        goal = get_active_goal(s["id"])
        pending_hitl = len(list_hitl_items(student_id=s["id"], status="PENDING"))
        rows.append({
            "id": s["id"],
            "name": s["name"],
            "email": s["email"],
            "proficiency": s["proficiency"],
            "teaching_preference": s["teaching_preference"],
            "active_topic": s["active_topic"],
            "custom_topics_count": len(s.get("custom_topics", [])),
            "overall_mastery": s["overall_mastery"],
            "goal_target_pct": goal["target_mastery_pct"] if goal else None,
            "pending_hitl": pending_hitl,
        })
    return {"students": rows}


@fastapi_app.get("/api/students/{student_id}")
def api_get_student(student_id: str):
    try:
        student = get_student(student_id)
        goal = get_active_goal(student_id)
        plan = get_latest_learning_plan(student_id)
        assessments = get_student_assessments(student_id)
        hitl = list_hitl_items(student_id=student_id)
        return {
            "student": student,
            "active_goal": goal,
            "learning_plan": plan,
            "assessments": assessments,
            "hitl_items": hitl,
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.put("/api/students/{student_id}/preference")
def api_update_preference(student_id: str, req: PreferenceUpdateRequest):
    if req.teaching_preference not in ALL_TEACHING_STYLES:
        raise HTTPException(status_code=400, detail=f"Invalid style. Choose from {ALL_TEACHING_STYLES}")
    try:
        fields: dict[str, Any] = {"teaching_preference": req.teaching_preference}
        if req.active_topic:
            fields["active_topic"] = req.active_topic
        if req.proficiency in ("Beginner", "Intermediate", "Advanced"):
            fields["proficiency"] = req.proficiency
        updated = update_student_fields(student_id, **fields)
        return {"student": updated}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.get("/api/topics/suggest")
def api_suggest_topics(q: str = "", student_id: str | None = None):
    extra: list[str] = []
    if student_id:
        try:
            extra = get_student(student_id).get("custom_topics", [])
        except KeyError:
            extra = []
    return {"suggestions": suggest_topics(q, extra_topics=extra)}


@fastapi_app.post("/api/topics/custom")
def api_custom_topic(req: CustomTopicRequest):
    if not req.custom_topic or not req.custom_topic.strip():
        raise HTTPException(status_code=400, detail="custom_topic cannot be empty.")
    try:
        res = run_custom_topic_orchestration(
            student_id=req.student_id,
            custom_topic=req.custom_topic.strip(),
            proficiency=req.proficiency,
            teaching_style=req.teaching_style,
            use_embeddings=req.use_embeddings,
        )
        return {
            "student": res["student"],
            "topic": res["topic"],
            "roadmap": res["custom_roadmap"],
            "goal": res["goal"],
            "learning_plan": res["plan_record"],
            "rag_available": res["rag_result"].get("rag_available", False),
            "fallback_notice": res["rag_result"].get("fallback_notice", ""),
            "rag_chunks": res["rag_result"]["chunks"],
            "hitl_item": res.get("hitl_item"),
            "trace": res.get("trace", []),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.post("/api/goals")
def api_create_goal(req: GoalCreateRequest):
    try:
        res = run_goal_planning_orchestration(
            student_id=req.student_id,
            goal_input=req.model_dump(exclude={"student_id"}),
            use_embeddings=True,
        )
        if not res.get("goal_validation", {}).get("valid"):
            raise HTTPException(status_code=400, detail=res["goal_validation"]["errors"])
        return {
            "goal": res["goal"],
            "learning_plan": res["plan_record"],
            "validation": res["goal_validation"],
            "hitl_item": res.get("hitl_item"),
            "trace": res.get("trace", []),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.put("/api/goals/recalculate")
def api_recalculate_goal(req: GoalRecalculateRequest):
    try:
        res = run_goal_planning_orchestration(
            student_id=req.student_id,
            recalc_params={
                "target_date": req.target_date,
                "available_hours_per_week": req.available_hours_per_week,
            },
            use_embeddings=True,
        )
        if not res.get("goal_validation", {}).get("valid"):
            raise HTTPException(status_code=400, detail=res["goal_validation"]["errors"])
        return {
            "goal": res["goal"],
            "learning_plan": res["plan_record"],
            "hitl_item": res.get("hitl_item"),
            "trace": res.get("trace", []),
        }
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@fastapi_app.get("/api/curriculum/map")
def api_curriculum_map(subject: str | None = None, topic: str | None = None, student_id: str | None = None):
    roadmap = None
    if student_id and topic:
        try:
            roadmap = get_student(student_id).get("topic_roadmaps", {}).get(topic)
        except KeyError:
            roadmap = None
    return get_curriculum_map(subject=subject, topic=topic, custom_roadmap=roadmap)


@fastapi_app.post("/api/curriculum/retrieve")
def api_curriculum_retrieve(req: CurriculumRetrieveRequest):
    return retrieve_curriculum_context(
        topic=req.topic,
        goal_text=req.goal_text,
        knowledge_gaps=req.knowledge_gaps,
        proficiency=req.proficiency,
        top_k=req.top_k,
        use_embeddings=req.use_embeddings,
    )


@fastapi_app.post("/api/teach")
def api_teach(req: TeachRequest):
    try:
        student = get_student(req.student_id)
        res = run_teaching_orchestration(
            student_id=req.student_id,
            topic=req.topic or student["active_topic"],
            teaching_style=req.teaching_style or student["teaching_preference"],
            student_input=req.student_input,
            use_embeddings=req.use_embeddings,
        )
        return {
            "student": res["student"],
            "teaching_eval": res["teaching_eval"],
            "rag_available": res["rag_result"].get("rag_available", False),
            "fallback_notice": res["rag_result"].get("fallback_notice", ""),
            "rag_chunks": res["rag_result"]["chunks"],
            "hitl_triggered": res.get("hitl_triggered", False),
            "hitl_item": res.get("hitl_item"),
            "trace": res.get("trace", []),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.post("/api/teach/compare-styles")
def api_compare_styles(req: CompareStylesRequest):
    try:
        student = get_student(req.student_id)
        goal = get_active_goal(req.student_id)
        roadmap = student.get("topic_roadmaps", {}).get(req.topic)
        rag = retrieve_curriculum_context(
            topic=req.topic,
            goal_text=goal["specific_objective"] if goal else req.topic,
            knowledge_gaps=student.get("identified_gaps", []),
            proficiency=student["proficiency"],
            top_k=3,
            use_embeddings=req.use_embeddings,
        )
        comp = demonstrate_all_five_styles(
            topic=req.topic,
            student=student,
            goal=goal,
            rag_chunks=rag["chunks"],
            fallback_notice=rag.get("fallback_notice", ""),
            custom_roadmap=roadmap,
        )
        return {
            "topic": req.topic,
            "student_id": req.student_id,
            "styles": comp.model_dump(),
            "rag_available": rag.get("rag_available", False),
            "fallback_notice": rag.get("fallback_notice", ""),
            "rag_chunks": rag["chunks"],
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.post("/api/assess/generate")
def api_assess_generate(req: AssessGenerateRequest):
    try:
        student = get_student(req.student_id)
        goal = get_active_goal(req.student_id)
        roadmap = student.get("topic_roadmaps", {}).get(req.topic)
        rag = retrieve_curriculum_context(
            topic=req.topic,
            goal_text=goal["specific_objective"] if goal else req.topic,
            knowledge_gaps=student.get("identified_gaps", []),
            proficiency=student["proficiency"],
            top_k=3,
            use_embeddings=req.use_embeddings,
        )
        qset = generate_assessment_questions(
            req.topic,
            student,
            goal,
            rag["chunks"],
            fallback_notice=rag.get("fallback_notice", ""),
            custom_roadmap=roadmap,
        )
        return {
            "assessment": qset.model_dump(),
            "rag_available": rag.get("rag_available", False),
            "fallback_notice": rag.get("fallback_notice", ""),
            "rag_chunks": rag["chunks"],
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.post("/api/assess/submit")
def api_assess_submit(req: AssessSubmitRequest):
    try:
        res = run_assessment_orchestration(
            student_id=req.student_id,
            topic=req.topic,
            questions=req.questions,
            answers=req.answers,
            use_embeddings=req.use_embeddings,
        )
        return {
            "student": res["student"],
            "assessment_eval": res["assessment_eval"],
            "assessment_record": res["assessment_record"],
            "remediation": res["remediation_eval"],
            "rag_available": res["rag_result"].get("rag_available", False),
            "fallback_notice": res["rag_result"].get("fallback_notice", ""),
            "rag_chunks": res["rag_result"]["chunks"],
            "hitl_triggered": res.get("hitl_triggered", False),
            "hitl_item": res.get("hitl_item"),
            "trace": res.get("trace", []),
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.get("/api/hitl/pending")
def api_hitl_pending(student_id: str | None = None):
    return {"items": list_hitl_items(student_id=student_id, status="PENDING")}


@fastapi_app.post("/api/hitl/{item_id}/resolve")
def api_hitl_resolve(item_id: int, req: HITLResolveRequest):
    if req.decision not in ("APPROVED", "REJECTED", "INTERVENED"):
        raise HTTPException(status_code=400, detail="decision must be APPROVED, REJECTED, or INTERVENED")
    try:
        resolved = resolve_hitl_item(item_id, req.decision, req.teacher_comment)
        return {"item": resolved}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# -----------------------------------------------------------------------------
# GRADIO FRONTEND HELPERS & RENDERERS
# -----------------------------------------------------------------------------

SAMPLE_SCENARIOS = {
    "Recursion in Programming": {
        "correct": "It's a function that calls itself, and it must have a base case to prevent an infinite loop.",
        "partial": "A recursive function is simply a function that repeatedly calls itself to solve a subproblem.",
        "wrong": "Recursion is when a for-loop runs 100 times in memory to allocate RAM.",
        "confused": "I honestly have no clue, these words sound like confusing technobabble to me. What does this mean?",
    },
    "Newton's Third Law of Motion": {
        "correct": "For every action force, there is an equal and opposite reaction force acting simultaneously on the other interacting object.",
        "partial": "Every action has an equal opposite reaction.",
        "wrong": "If you push a heavy truck and it doesn't move, your force is weaker than the truck's force.",
        "confused": "Wait, if the forces are equal and opposite, why does anything ever move? I'm totally lost.",
    },
    "Photosynthesis & Cellular Respiration": {
        "correct": "Plants use sunlight, water, and CO2 to make glucose and oxygen in chloroplasts; cellular respiration in mitochondria breaks down glucose into ATP.",
        "partial": "Photosynthesis is how plants use sunlight to make food and release oxygen.",
        "wrong": "Plants only do photosynthesis during the day and animals do respiration, so plants never respire.",
        "confused": "I get confused between chloroplasts, mitochondria, and ATP. Which one does what?",
    },
    "Supply and Demand in Economics": {
        "correct": "A negative supply shock shifts the supply curve left, creating a shortage at the old price and raising equilibrium price while lowering quantity.",
        "partial": "When supply drops, prices go up.",
        "wrong": "If price goes up, the supply curve shifts right because movement along the curve is the same as a shift.",
        "confused": "Does a supply shock move along the curve or shift the whole curve? My brain flips them.",
    },
}

STYLE_ICONS = {
    "Analogy": "🎭",
    "Diagram / Visual": "📊",
    "Crisp Bullets": "📝",
    "Examples": "💡",
    "Practice-First": "🧪",
}


def _student_choices() -> list[tuple[str, str]]:
    return [(f"{s['name']} ({s['proficiency']} | ID: {s['id']})", s["id"]) for s in list_students()]


def _topic_choices_for_student(student: dict[str, Any] | None) -> list[str]:
    choices = list(PREDEFINED_TOPICS)
    if student:
        for ct in student.get("custom_topics", []):
            if ct and ct not in choices:
                choices.append(ct)
        if student.get("active_topic") and student["active_topic"] not in choices:
            choices.append(student["active_topic"])
    choices.append(CUSTOM_TOPIC_OPTION)
    return choices


def _format_roadmap_markdown(topic: str, student: dict[str, Any]) -> str:
    roadmap = student.get("topic_roadmaps", {}).get(topic)
    if not roadmap:
        cmap = get_curriculum_map(topic=topic)
        if cmap.get("catalog_matched"):
            lines = [f"#### 🗺️ Indexed Curriculum Roadmap: **{topic}**"]
            for u in cmap["mapped_units"]:
                lines.append(f"- **{u['subject']} > {u['unit']}**")
                for o in u["objectives"]:
                    lines.append(f"  - `{o['chunk_id']}` ({o['difficulty']}): {o['learning_objective']}")
            return "\n".join(lines)
        return f"#### 🧭 Custom Topic: **{topic}**\nClick **Generate Roadmap & Learn Topic** to create a structured {student['proficiency']}-level roadmap, subtopics, and SMART goal."

    rag_note = (
        "✅ **RAG Status:** Grounded in retrieved curriculum documents."
        if roadmap.get("rag_available")
        else f"ℹ️ **RAG Fallback Notice:** {roadmap.get('fallback_notice') or 'No indexed catalog match; generated via calibrated AI domain synthesis.'}"
    )
    subtopics_md = "\n".join(
        [
            f"{idx+1}. **{sub}** — *{roadmap['learning_objectives'][idx] if idx < len(roadmap.get('learning_objectives', [])) else 'Core mastery'}*"
            for idx, sub in enumerate(roadmap.get("subtopics", []))
        ]
    )
    exercises_md = "\n".join([f"- {ex}" for ex in roadmap.get("practice_exercises", [])])
    return (
        f"#### 🧭 Learning Roadmap: **{roadmap['normalized_topic']}** *({roadmap['subject_domain']} | {roadmap['proficiency']} Level)*\n"
        f"{rag_note}\n\n"
        f"{roadmap['core_summary']}\n\n"
        f"**Progressive Subtopics & Objectives:**\n{subtopics_md}\n\n"
        f"**Recommended Practice Exercises:**\n{exercises_md}"
    )


def render_auth_status_banner(auth_state: dict[str, Any]) -> str:
    role = auth_state.get("role", "demo")
    uid = auth_state.get("user_id")
    if role == "logged_out" or not uid:
        return (
            "<div style='background:#fef3c7; border:1px solid #f59e0b; border-radius:8px; padding:10px 14px; font-size:13px; color:#92400e;'>"
            "🔒 <b>Logged Out</b> — Please sign in with your Student credentials, Register a new student account, or sign in as Teacher/Admin (`teacher@demo.edu` / `teacher123`)."
            "</div>"
        )
    if role == "teacher":
        u = get_student(uid)
        return (
            f"<div style='background:#ecfdf5; border:1px solid #10b981; border-radius:8px; padding:10px 14px; font-size:13px; color:#065f46;'>"
            f"👩‍🏫 <b>Teacher / Admin Session:</b> {u['name']} (<code>{u['email']}</code>) — Full multi-student selection, roster oversight, and HITL controls unlocked."
            f"</div>"
        )
    if role == "student":
        u = get_student(uid)
        return (
            f"<div style='background:#eff6ff; border:1px solid #3b82f6; border-radius:8px; padding:10px 14px; font-size:13px; color:#1e40af;'>"
            f"🎓 <b>Individual Student Session:</b> {u['name']} (<code>{u['id']}</code> | <code>{u['email']}</code>) — Workspace isolated to your personal profile & progress."
            f"</div>"
        )
    return (
        "<div style='background:#f1f5f9; border:1px solid #94a3b8; border-radius:8px; padding:10px 14px; font-size:13px; color:#334155;'>"
        "🏫 <b>Demo & Multi-Student Mode:</b> Preserved demo personas (`Aarav Sharma`, `Maya Lin`, `Rohan Verma`) + newly registered students active. Use <b>Account & Auth</b> above for individual student or Teacher/Admin login."
        "</div>"
    )


def render_student_banner(student_id: str | None) -> str:
    if not student_id:
        return (
            "<div style='background:#f8fafc; border:1.5px dashed #cbd5e1; border-radius:12px; padding:20px; text-align:center; color:#475569;'>"
            "<b>No active student session.</b> Sign in or register above to load your personalized learning profile."
            "</div>"
        )
    s = get_student(student_id)
    goal = get_active_goal(student_id)
    plan = get_latest_learning_plan(student_id)
    pending_hitl = len(list_hitl_items(student_id=student_id, status="PENDING"))

    topic = s["active_topic"]
    topic_pct = int(s["topic_mastery"].get(topic, s["overall_mastery"]))
    goal_target = goal["target_mastery_pct"] if goal else 80
    goal_text = goal["specific_objective"] if goal else "No goal configured"
    goal_date = goal["target_date"] if goal else "N/A"
    plan_status = plan["status"] if plan else "NOT_GENERATED"
    gaps_html = "".join([f"<li>{g}</li>" for g in s["identified_gaps"]]) or "<li>No active knowledge gaps recorded</li>"
    recent_fb = s["recent_feedback"][-1]["summary"] if s.get("recent_feedback") else "Ready to begin."
    trend = s["recent_feedback"][-1]["trend"] if s.get("recent_feedback") else "Starting"
    recs = s.get("recommendations", [])
    rec_text = recs[-1] if recs else "Explore your active topic."
    custom_count = len(s.get("custom_topics", []))

    return f"""
    <div style="background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%); border: 1.5px solid #bfdbfe; border-radius: 12px; padding: 16px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
            <div>
                <span style="font-size:18px; font-weight:800; color:#0f172a;">👤 {s['name']}</span>
                <span style="background:#334155; color:white; padding:2px 8px; border-radius:10px; font-size:11px; font-weight:700; margin-left:6px;">ID: {s['id']}</span>
                <span style="background:#1d4ed8; color:white; padding:2px 10px; border-radius:14px; font-size:12px; font-weight:700; margin-left:6px;">{s['proficiency']}</span>
                <span style="background:#0f766e; color:white; padding:2px 10px; border-radius:14px; font-size:12px; font-weight:700; margin-left:6px;">{STYLE_ICONS.get(s['teaching_preference'], '')} Pref: {s['teaching_preference']}</span>
            </div>
            <div style="font-size:12px; font-weight:700; color:#334155;">
                Active Topic: <code>{topic}</code> &nbsp;|&nbsp; Custom Topics: <code>{custom_count}</code> &nbsp;|&nbsp; Plan: <code>{plan_status}</code> &nbsp;|&nbsp; Pending HITL: <span style="color:{'#dc2626' if pending_hitl else '#059669'};">{pending_hitl}</span>
            </div>
        </div>
        <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; font-size:12.5px;">
            <div style="background:white; border:1px solid #e2e8f0; border-radius:8px; padding:10px;">
                <div style="font-weight:700; color:#475569; text-transform:uppercase; font-size:11px;">Strengths & Weaknesses</div>
                <div style="margin-top:4px;"><b>Strengths:</b> {', '.join(s['strengths'])}</div>
                <div style="margin-top:3px;"><b>Weaknesses:</b> {', '.join(s['weaknesses'])}</div>
            </div>
            <div style="background:white; border:1px solid #e2e8f0; border-radius:8px; padding:10px;">
                <div style="font-weight:700; color:#475569; text-transform:uppercase; font-size:11px;">Active SMART Goal (By {goal_date})</div>
                <div style="margin-top:4px;">{goal_text}</div>
                <div style="margin-top:4px;"><b>Topic Mastery:</b> {topic_pct}% / {goal_target}% target &bull; <b>Overall:</b> {s['overall_mastery']}% ({s['available_hours_per_week']} hrs/wk)</div>
            </div>
            <div style="background:white; border:1px solid #e2e8f0; border-radius:8px; padding:10px;">
                <div style="font-weight:700; color:#475569; text-transform:uppercase; font-size:11px;">Gaps, Feedback ({trend}) & Next Step</div>
                <ul style="margin:4px 0 4px 16px; padding:0;">{gaps_html}</ul>
                <div style="color:#0f766e;"><b>Feedback:</b> {recent_fb}</div>
                <div style="color:#1d4ed8; margin-top:2px;"><b>Recommended Next:</b> {rec_text}</div>
            </div>
        </div>
    </div>
    """


def render_inspector_card(
    student: dict[str, Any],
    state: str,
    style_name: str,
    strategy: str,
    rationale: str,
    grasped: str,
    gap: str,
    confidence: float,
    mastery: int,
    target_mastery: int,
    trend: str,
    learning_feedback: str,
    rag_chunks: list[dict[str, Any]] | None = None,
    rag_available: bool = True,
    fallback_notice: str = "",
    trace: list[str] | None = None,
    hitl_item: dict[str, Any] | None = None,
) -> str:
    colors = {
        "CORRECT": {"bg": "#ecfdf5", "border": "#10b981", "text": "#065f46", "badge": "#059669", "icon": "✅"},
        "PARTIALLY_CORRECT": {"bg": "#fffbeb", "border": "#f59e0b", "text": "#92400e", "badge": "#d97706", "icon": "⚠️"},
        "WRONG": {"bg": "#fff1f2", "border": "#f43f5e", "text": "#9f1239", "badge": "#e11d48", "icon": "❌"},
        "CONFUSED": {"bg": "#eff6ff", "border": "#3b82f6", "text": "#1e40af", "badge": "#2563eb", "icon": "❓"},
        "IDLE": {"bg": "#f8fafc", "border": "#cbd5e1", "text": "#475569", "badge": "#64748b", "icon": "💡"},
    }
    st = colors.get(state, colors["IDLE"])
    style_icon = STYLE_ICONS.get(style_name, "📚")

    if rag_chunks and rag_available:
        items = "".join([
            f"<li><b>[{c['chunk_id']}]</b> {c['learning_objective']} <i>(score: {c.get('similarity_score', 0)})</i></li>"
            for c in rag_chunks
        ])
        rag_html = f"<div style='font-size:11px; color:#059669; font-weight:700;'>✅ Grounded in Local Curriculum RAG</div><ul style='margin:4px 0 0 16px; padding:0; font-size:12px;'>{items}</ul>"
    elif fallback_notice:
        rag_html = f"<div style='font-size:11.5px; color:#b45309;'><b>ℹ️ Honest Non-RAG Fallback:</b> {fallback_notice}</div>"
    else:
        rag_html = "<div style='font-size:12px; color:#64748b;'>Curriculum RAG runs automatically on every turn.</div>"

    trace_html = "<br>".join(trace or []) if trace else "Waiting for orchestration turn."
    hitl_banner = ""
    if hitl_item:
        hitl_banner = (
            f"<div style='background:#fef2f2; border:1px solid #ef4444; color:#991b1b; padding:8px 10px; "
            f"border-radius:8px; margin-bottom:10px; font-size:12px;'>"
            f"<b>🛑 HITL Teacher Review Flagged (#{hitl_item['id']}):</b> {hitl_item['title']}</div>"
        )

    return f"""
    <div style="background-color: {st['bg']}; border: 2px solid {st['border']}; border-radius: 12px; padding: 16px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 18px;">{st['icon']}</span>
                <span style="background-color: {st['badge']}; color: white; padding: 3px 10px; border-radius: 20px; font-weight: 700; font-size: 12px;">{state}</span>
                <span style="background: #e2e8f0; color: #1e293b; padding: 3px 8px; border-radius: 12px; font-size: 11px; font-weight: 700;">Trend: {trend}</span>
            </div>
            <span style="color: {st['text']}; font-size: 12px; font-weight: 600;">Confidence: {int(confidence * 100)}%</span>
        </div>

        {hitl_banner}

        <div style="background: white; border: 1px solid #cbd5e1; border-radius: 8px; padding: 8px 10px; margin-bottom: 10px; display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div style="font-size:10px; font-weight:700; color:#64748b; text-transform:uppercase;">Active Student & Enforced Style</div>
                <div style="font-size:13.5px; font-weight:700; color:#0f172a;">{student['name']} ({student['proficiency']}) &bull; {style_icon} {style_name}</div>
            </div>
            <span style="background:#f1f5f9; color:#334155; padding:2px 8px; border-radius:6px; font-size:11px; font-weight:600;">{strategy}</span>
        </div>

        <div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 9px; margin-bottom: 10px;">
            <div style="font-size: 10.5px; font-weight: 700; color: #0f766e; text-transform: uppercase;">Learning-Focused Feedback (Understanding & Mastery)</div>
            <div style="font-size: 12.5px; color: #1e293b; margin-top: 3px;">{learning_feedback}</div>
        </div>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px;">
            <div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px;">
                <div style="font-size: 10.5px; font-weight: 700; color: #059669; text-transform: uppercase;">Grasped Insight</div>
                <div style="font-size: 12px; color: #1e293b; margin-top: 2px;">{grasped}</div>
            </div>
            <div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px;">
                <div style="font-size: 10.5px; font-weight: 700; color: #e11d48; text-transform: uppercase;">Identified Gap</div>
                <div style="font-size: 12px; color: #1e293b; margin-top: 2px;">{gap}</div>
            </div>
        </div>

        <div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; margin-bottom: 10px;">
            <div style="font-size: 10.5px; font-weight: 700; color: #1d4ed8; text-transform: uppercase;">Curriculum RAG & Domain Status</div>
            {rag_html}
        </div>

        <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; margin-bottom: 10px; font-size: 11px; color: #475569;">
            <div style="font-weight:700; text-transform:uppercase; margin-bottom:2px;">Agent Orchestration Trace</div>
            {trace_html}
        </div>

        <div>
            <div style="display: flex; justify-content: space-between; font-size: 11px; font-weight: 700; color: #475569; margin-bottom: 4px;">
                <span>CONCEPT MASTERY TOWARD SMART GOAL</span>
                <span>{mastery}% / {target_mastery}% target</span>
            </div>
            <div style="width: 100%; height: 8px; background-color: #e2e8f0; border-radius: 6px; overflow: hidden;">
                <div style="width: {mastery}%; height: 100%; background: linear-gradient(90deg, #3b82f6, #10b981); border-radius: 6px;"></div>
            </div>
        </div>
    </div>
    """


def _format_admin_roster_markdown(auth_state: dict[str, Any]) -> str:
    role = auth_state.get("role", "demo")
    if role == "student":
        return "🔒 **Teacher / Admin Access Required**: Sign in as Teacher/Admin (`teacher@demo.edu` / `teacher123`) in the Account bar to view and manage all students."

    students = list_students()
    lines = [
        "### 👥 Multi-Student Roster & Progress Overview (Teacher / Admin View)",
        "| Student ID | Name | Email | Level | Preferred Style | Active Topic | Custom Topics | Overall Mastery | Pending HITL |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for s in students:
        pending = len(list_hitl_items(student_id=s["id"], status="PENDING"))
        lines.append(
            f"| `{s['id']}` | {s['name']} | `{s['email']}` | {s['proficiency']} | {s['teaching_preference']} | "
            f"{s['active_topic']} | {len(s.get('custom_topics', []))} | **{s['overall_mastery']}%** | {pending} |"
        )
    return "\n".join(lines)


def _format_hitl_markdown(student_id: str | None, auth_state: dict[str, Any] | None = None) -> tuple[str, list[tuple[str, str]]]:
    role = (auth_state or {}).get("role", "demo")
    if role == "student":
        items = list_hitl_items(student_id=student_id)
        header = "### 📋 Your Learning Plan & Intervention Status *(Teacher/Admin login required to approve)*"
        choices: list[tuple[str, str]] = []
    else:
        items = list_hitl_items()
        header = "### 👩‍🏫 Teacher Human-in-the-Loop (HITL) Queue"
        choices = [
            (f"#{item['id']} [{item['status']}] {item['title']}", str(item["id"]))
            for item in items
        ]

    if not items:
        return "No HITL approval or intervention items in queue.", []

    lines = [header]
    for item in items:
        badge = "🟡 PENDING" if item["status"] == "PENDING" else f"✅ {item['status']}"
        highlight = " *(Active Student)*" if student_id and item["student_id"] == student_id else ""
        lines.append(
            f"- **#{item['id']} [{badge}]** — `{item['action_type']}` | Student: `{item['student_id']}`{highlight}\n"
            f"  - **{item['title']}**\n"
            f"  - {item['details']}"
            + (f"\n  - *Teacher Note:* {item['teacher_comment']}" if item.get("teacher_comment") else "")
        )
    return "\n".join(lines), choices


# -----------------------------------------------------------------------------
# GRADIO UI LAYOUT & EVENT HANDLERS
# -----------------------------------------------------------------------------

with gr.Blocks(title="Personalized Adaptive Teaching Agent (V3)") as demo:
    assessment_questions_state = gr.State([])
    auth_state = gr.State({"role": "demo", "user_id": "aarav"})

    gr.Markdown(
        """
        # 🎓 Personalized Adaptive Teaching Agent
        ### Multi-Student Registration & Login &bull; Unlimited Custom Topics &bull; Curriculum RAG &bull; 5 Teaching Styles &bull; SMART Goals &bull; Teacher HITL
        """
    )

    auth_banner_html = gr.HTML(value=render_auth_status_banner({"role": "demo", "user_id": "aarav"}))

    with gr.Accordion("🔐 Student Registration, Login & Teacher/Admin Access", open=False):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("#### 🆕 Register New Student")
                reg_name = gr.Textbox(label="Full Name", placeholder="e.g., Priya Patel")
                reg_email = gr.Textbox(label="Email Address", placeholder="e.g., priya@student.edu")
                reg_password = gr.Textbox(label="Password", type="password", placeholder="At least 4 characters")
                with gr.Row():
                    reg_level = gr.Radio(["Beginner", "Intermediate", "Advanced"], value="Beginner", label="Learning Level")
                    reg_style = gr.Dropdown(ALL_TEACHING_STYLES, value="Analogy", label="Preferred Teaching Style")
                reg_hours = gr.Slider(1, 35, value=6, step=0.5, label="Weekly Study Hours")
                reg_topic = gr.Textbox(label="Starter Topic (Predefined or Any Custom Topic)", value="Recursion in Programming")
                reg_btn = gr.Button("✨ Register & Create Student Account", variant="primary")
                reg_status_md = gr.Markdown("")

            with gr.Column(scale=1):
                gr.Markdown("#### 🔑 Student / Teacher Login")
                login_identifier = gr.Textbox(
                    label="Email or Student ID",
                    placeholder="e.g., aarav@demo.edu, stu-priya-..., or teacher@demo.edu",
                )
                login_password = gr.Textbox(
                    label="Password",
                    type="password",
                    placeholder="Demo students: demo123 | Teacher/Admin: teacher123",
                )
                with gr.Row():
                    student_login_btn = gr.Button("🎓 Student Login", variant="primary")
                    teacher_login_btn = gr.Button("👩‍🏫 Teacher / Admin Login", variant="secondary")
                    logout_btn = gr.Button("🚪 Logout", variant="stop")
                login_status_md = gr.Markdown(
                    "*Preserved Demo Credentials:* `aarav@demo.edu`, `maya@demo.edu`, `rohan@demo.edu` (pw: `demo123`) | Teacher/Admin: `teacher@demo.edu` (pw: `teacher123`)"
                )

    with gr.Row():
        student_selector = gr.Dropdown(
            choices=_student_choices(),
            value="aarav",
            label="Student Selection System (Demo & All Registered Students)",
            scale=4,
        )
        refresh_profile_btn = gr.Button("🔄 Refresh Profile & Progress", scale=1)

    student_banner_html = gr.HTML(value=render_student_banner("aarav"))

    with gr.Tabs():
        # ==================== TAB 1: ADAPTIVE TUTORING, CUSTOM TOPICS & 5 STYLES ====================
        with gr.Tab("1. Adaptive Tutoring, Custom Topics & 5 Styles"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown("#### 📚 Topic & Learning Level Selection (Predefined OR Any Custom Topic)")
                    with gr.Row():
                        topic_dropdown = gr.Dropdown(
                            choices=PREDEFINED_TOPICS + [CUSTOM_TOPIC_OPTION],
                            value="Recursion in Programming",
                            label="Select Topic (or 'Enter Your Own Topic')",
                            scale=3,
                        )
                        level_selector = gr.Radio(
                            choices=["Beginner", "Intermediate", "Advanced"],
                            value="Beginner",
                            label="Learning Level",
                            scale=2,
                        )

                    with gr.Row():
                        custom_topic_input = gr.Textbox(
                            label="Searchable Custom Topic Input (Type ANY subject, course, chapter, or concept)",
                            placeholder="e.g., Quantum Entanglement, SQL Joins, Transformer Attention, CRISPR...",
                            scale=4,
                        )
                        init_custom_btn = gr.Button("🧭 Generate Roadmap & Learn Topic", variant="primary", scale=2)

                    topic_suggestions_radio = gr.Radio(
                        choices=suggest_topics(""),
                        value=None,
                        label="Live Topic Suggestions (Click any suggestion or keep typing your own)",
                    )

                    with gr.Row():
                        start_btn = gr.Button("🔄 Start / Reset Current Topic Session", variant="secondary")

                    style_selector = gr.Radio(
                        choices=ALL_TEACHING_STYLES,
                        value="Diagram / Visual",
                        label="Student Preferred Teaching Style",
                        info="Changing this updates the student's preference and shapes explanations immediately.",
                    )

                    chatbot = gr.Chatbot(label="Isolated Student Tutoring Conversation", height=360)

                    student_input = gr.Textbox(
                        label="Student Response",
                        placeholder="Type your response or use the 1-click scenarios below...",
                        lines=2,
                    )

                    with gr.Row():
                        send_btn = gr.Button("📤 Submit Response", variant="primary", scale=2)
                        reexplain_btn = gr.Button("🎨 Re-explain in Current Style", variant="secondary", scale=2)
                        compare_styles_btn = gr.Button("✨ Compare All 5 Styles on Topic", variant="secondary", scale=2)

                    gr.Markdown("#### ⚡ 1-Click Comprehension State Demonstrators")
                    with gr.Row():
                        btn_correct = gr.Button("✅ Correct", size="sm")
                        btn_partial = gr.Button("⚠️ Partially Correct", size="sm")
                        btn_wrong = gr.Button("❌ Wrong", size="sm")
                        btn_confused = gr.Button("❓ Confused", size="sm")

                with gr.Column(scale=4):
                    gr.Markdown("### 🔍 Live Pedagogical, RAG & Orchestration Inspector")
                    _init_s = get_student("aarav")
                    _init_g = get_active_goal("aarav")
                    inspector_html = gr.HTML(
                        value=render_inspector_card(
                            student=_init_s,
                            state="IDLE",
                            style_name=_init_s["teaching_preference"],
                            strategy="Baseline Readiness",
                            rationale="Loaded Aarav's profile.",
                            grasped="Visual pattern recognition",
                            gap=", ".join(_init_s["identified_gaps"]),
                            confidence=1.0,
                            mastery=int(_init_s["topic_mastery"].get(_init_s["active_topic"], 30)),
                            target_mastery=_init_g["target_mastery_pct"] if _init_g else 80,
                            trend="Starting",
                            learning_feedback="Ready to begin a personalized session.",
                        )
                    )
                    with gr.Accordion("🗺️ Active Topic Learning Roadmap & Subtopics", open=True):
                        roadmap_md = gr.Markdown(_format_roadmap_markdown(_init_s["active_topic"], _init_s))

            with gr.Accordion("📚 All 5 Teaching Styles Comparison (Same Topic)", open=False) as compare_accordion:
                compare_styles_md = gr.Markdown("Click **Compare All 5 Styles on Topic** above to generate all 5 styles side-by-side.")

        # ==================== TAB 2: SMART GOALS & LEARNING PLAN ====================
        with gr.Tab("2. SMART Goals & Learning Plan"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🎯 Create / Update Student SMART Goal")
                    goal_subject = gr.Textbox(
                        value="Computer Science",
                        label="Subject / Domain (Relevant)",
                    )
                    goal_topic = gr.Dropdown(
                        choices=PREDEFINED_TOPICS,
                        value="Recursion in Programming",
                        allow_custom_value=True,
                        label="Curriculum or Custom Topic",
                    )
                    goal_specific = gr.Textbox(
                        label="Specific Objective (S)",
                        value="Explain and trace recursive functions with clear base cases and stack unwinding.",
                        lines=2,
                    )
                    goal_measurable = gr.Textbox(
                        label="Measurable Criterion (M)",
                        value="Achieve >= 80% on the Recursion & Call Stack mastery assessment.",
                    )
                    with gr.Row():
                        goal_target_pct = gr.Slider(50, 100, value=80, step=5, label="Target Mastery % (M)")
                        goal_hours = gr.Slider(1, 35, value=6, step=0.5, label="Available Study Hours / Week (A)")
                    goal_date = gr.Textbox(
                        label="Target Completion Date (T, YYYY-MM-DD)",
                        value=(date.today() + timedelta(days=14)).isoformat(),
                    )
                    goal_relevant = gr.Textbox(
                        label="Relevance Context (R)",
                        value="Builds core problem-solving skills for trees and algorithmic recursion.",
                    )
                    with gr.Row():
                        save_goal_btn = gr.Button("💾 Save SMART Goal & Generate Plan", variant="primary")
                        recalc_btn = gr.Button("🔁 Recalculate Schedule (Date / Hours Changed)", variant="secondary")
                    goal_validation_md = gr.Markdown("")

                with gr.Column(scale=1):
                    plan_md = gr.Markdown("Loading learning plan...")
                    curriculum_map_md = gr.Markdown("")

        # ==================== TAB 3: ASSESSMENT & ADAPTIVE REMEDIATION ====================
        with gr.Tab("3. Assessment, Gaps & Adaptive Remediation"):
            gr.Markdown(
                """
                ### 📝 Mastery Assessment Flow (Predefined & Custom Topics)
                **Assessment → Evaluation vs. SMART Goal Threshold → Knowledge Gap & Strength/Weakness ID → Curriculum RAG (or Honest Fallback) + Adaptive Teaching → Progress & Recommendation Update**
                """
            )
            with gr.Row():
                assess_topic = gr.Dropdown(
                    choices=PREDEFINED_TOPICS,
                    value="Recursion in Programming",
                    allow_custom_value=True,
                    label="Assessment Topic (Predefined or Custom)",
                    scale=3,
                )
                gen_assess_btn = gr.Button("📝 Generate 3-Question Assessment", variant="primary", scale=2)

            questions_md = gr.Markdown("Click **Generate 3-Question Assessment** to create questions calibrated to the active student's SMART goal and learning level.")

            ans1 = gr.Textbox(label="Answer to Question 1", lines=2, placeholder="Enter your answer for Q1...")
            ans2 = gr.Textbox(label="Answer to Question 2", lines=2, placeholder="Enter your answer for Q2...")
            ans3 = gr.Textbox(label="Answer to Question 3", lines=2, placeholder="Enter your answer for Q3...")

            submit_assess_btn = gr.Button("🚀 Submit Assessment & Trigger Adaptive Remediation", variant="primary")

            with gr.Row():
                assess_result_md = gr.Markdown("")
                remediation_md = gr.Markdown("")

        # ==================== TAB 4: TEACHER / ADMIN & HITL CONSOLE ====================
        with gr.Tab("4. Teacher / Admin & HITL Console"):
            gr.Markdown(
                """
                ### 👩‍🏫 Teacher / Admin Multi-Student Management & Human-in-the-Loop (HITL)
                Manage multiple student personas (demo + newly registered), approve generated/recalculated learning plans, and intervene when mastery lags behind SMART goals.
                """
            )
            admin_roster_md = gr.Markdown(_format_admin_roster_markdown({"role": "demo", "user_id": "aarav"}))
            hitl_queue_md = gr.Markdown("")
            with gr.Row():
                hitl_item_dropdown = gr.Dropdown(choices=[], label="Select HITL Item to Resolve", scale=3)
                refresh_hitl_btn = gr.Button("🔄 Refresh Roster & HITL Queue", scale=1)
            teacher_comment_box = gr.Textbox(
                label="Teacher Approval Note / Intervention Directive (passed to the Teaching Agent)",
                placeholder="e.g., Approved! Focus on base-case tracing before tree recursion.",
                lines=2,
            )
            with gr.Row():
                approve_hitl_btn = gr.Button("✅ Approve", variant="primary")
                intervene_hitl_btn = gr.Button("🛠️ Apply Teacher Intervention", variant="secondary")
                reject_hitl_btn = gr.Button("❌ Request Revision", variant="stop")
            hitl_status_md = gr.Markdown("")

    # -------------------- UI LOGIC CALLBACKS --------------------

    def _active_topic_from_controls(dropdown_val: str, custom_text: str) -> str:
        if dropdown_val == CUSTOM_TOPIC_OPTION or (custom_text and custom_text.strip() and dropdown_val == CUSTOM_TOPIC_OPTION):
            return custom_text.strip() or PREDEFINED_TOPICS[0]
        if custom_text and custom_text.strip() and custom_text.strip() != dropdown_val and dropdown_val == CUSTOM_TOPIC_OPTION:
            return custom_text.strip()
        return dropdown_val

    def load_student_workspace(student_id: str | None, auth_info: dict[str, Any]):
        if not student_id or auth_info.get("role") == "logged_out":
            hitl_md, hitl_choices = _format_hitl_markdown(None, auth_info)
            return (
                render_auth_status_banner(auth_info),
                render_student_banner(None),
                gr.update(choices=PREDEFINED_TOPICS + [CUSTOM_TOPIC_OPTION], value=PREDEFINED_TOPICS[0]),
                "",
                "Beginner",
                ALL_TEACHING_STYLES[0],
                [],
                "<div>Sign in or register above to inspect session metrics.</div>",
                "Sign in to view or generate a topic roadmap.",
                "Computer Science",
                gr.update(choices=PREDEFINED_TOPICS, value=PREDEFINED_TOPICS[0]),
                "",
                "",
                80,
                6.0,
                (date.today() + timedelta(days=14)).isoformat(),
                "",
                "Sign in to view your personalized learning plan.",
                "",
                gr.update(choices=PREDEFINED_TOPICS, value=PREDEFINED_TOPICS[0]),
                _format_admin_roster_markdown(auth_info),
                hitl_md,
                gr.update(choices=hitl_choices, value=None),
            )

        s = get_student(student_id)
        g = get_active_goal(student_id)
        plan_rec = get_latest_learning_plan(student_id)
        topic_choices = _topic_choices_for_student(s)
        topic = s["active_topic"] if s["active_topic"] in topic_choices else topic_choices[0]
        style = s["teaching_preference"] if s["teaching_preference"] in ALL_TEACHING_STYLES else ALL_TEACHING_STYLES[0]
        level = s["proficiency"] if s["proficiency"] in ("Beginner", "Intermediate", "Advanced") else "Beginner"

        rag = retrieve_curriculum_context(
            topic=topic,
            goal_text=g["specific_objective"] if g else topic,
            knowledge_gaps=s.get("identified_gaps", []),
            proficiency=level,
            top_k=2,
            use_embeddings=False,
        )

        chat = s.get("chat_history", [])
        if not chat:
            opening = (
                f"📚 **Welcome, {s['name']}!** ({level} | Style: **{style}**)\n\n"
                f"Active SMART goal: *{g['specific_objective'] if g else topic}*.\n"
                f"What is your current understanding of **{topic}**?"
            )
            chat = [{"role": "assistant", "content": opening}]

        topic_pct = int(s["topic_mastery"].get(topic, s["overall_mastery"]))
        target_pct = g["target_mastery_pct"] if g else 80
        recent_fb = s["recent_feedback"][-1]["summary"] if s.get("recent_feedback") else "Session ready."
        trend = s["recent_feedback"][-1]["trend"] if s.get("recent_feedback") else "Starting"

        inspector = render_inspector_card(
            student=s,
            state="IDLE",
            style_name=style,
            strategy="Profile Context Restored",
            rationale=f"Isolated context loaded for {s['name']}.",
            grasped=", ".join(s["strengths"]),
            gap=", ".join(s["identified_gaps"]) or "None",
            confidence=1.0,
            mastery=topic_pct,
            target_mastery=target_pct,
            trend=trend,
            learning_feedback=recent_fb,
            rag_chunks=rag["chunks"],
            rag_available=rag.get("rag_available", False),
            fallback_notice=rag.get("fallback_notice", ""),
        )

        g_subj = g["subject"] if g else SUBJECT_TOPIC_MAP.get(topic, "Personalized Study")
        g_top = g["topic"] if g else topic
        g_spec = g["specific_objective"] if g else ""
        g_meas = g["measurable_metric"] if g else ""
        g_pct = g["target_mastery_pct"] if g else 80
        g_hrs = g["available_hours_per_week"] if g else s["available_hours_per_week"]
        g_date = g["target_date"] if g else (date.today() + timedelta(days=14)).isoformat()
        g_rel = g["relevant_context"] if g else ""
        p_md = format_learning_plan_markdown(plan_rec) if plan_rec else "No learning plan generated yet."

        custom_rm = s.get("topic_roadmaps", {}).get(g_top)
        cmap = get_curriculum_map(subject=g_subj, topic=g_top, custom_roadmap=custom_rm)
        cmap_lines = ["#### 🗺️ Mapped Curriculum Objectives"]
        if cmap["mapped_units"]:
            for u in cmap["mapped_units"]:
                cmap_lines.append(f"- **{u['subject']} > {u['unit']}**")
                for o in u["objectives"]:
                    cmap_lines.append(f"  - `{o['chunk_id']}` ({o['difficulty']}): {o['learning_objective']}")
        else:
            cmap_lines.append(f"- Custom topic `{g_top}`: generate a topic roadmap in Tab 1 to populate custom subtopics & objectives.")

        all_topic_opts = [t for t in topic_choices if t != CUSTOM_TOPIC_OPTION]
        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None

        return (
            render_auth_status_banner(auth_info),
            render_student_banner(student_id),
            gr.update(choices=topic_choices, value=topic),
            "" if topic in PREDEFINED_TOPICS else topic,
            level,
            style,
            chat,
            inspector,
            _format_roadmap_markdown(topic, s),
            g_subj,
            gr.update(choices=all_topic_opts, value=g_top if g_top in all_topic_opts else all_topic_opts[0]),
            g_spec,
            g_meas,
            g_pct,
            g_hrs,
            g_date,
            g_rel,
            p_md,
            "\n".join(cmap_lines),
            gr.update(choices=all_topic_opts, value=topic if topic in all_topic_opts else all_topic_opts[0]),
            _format_admin_roster_markdown(auth_info),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_register_student(name, email, password, level, style, hours, starter_topic, auth_info):
        try:
            new_s = register_student(
                name=name,
                email=email,
                password=password,
                proficiency=level,
                teaching_preference=style,
                available_hours_per_week=float(hours),
                initial_topic=starter_topic or PREDEFINED_TOPICS[0],
            )
            goal = get_active_goal(new_s["id"])
            if goal:
                plan_dict = generate_learning_plan(new_s, goal)
                save_learning_plan(new_s["id"], goal["id"], plan_dict, status="PENDING_APPROVAL")

            new_auth = {"role": "student", "user_id": new_s["id"]}
            msg = f"✅ Registered **{new_s['name']}**! Unique Student ID: `{new_s['id']}` (Logged in securely)."
            ws = load_student_workspace(new_s["id"], new_auth)
            return (
                new_auth,
                gr.update(choices=_student_choices(), value=new_s["id"], interactive=False),
                msg,
                "",
                "",
                "",
                *ws,
            )
        except Exception as exc:
            return (
                auth_info,
                gr.update(),
                f"❌ Registration error: {exc}",
                gr.update(),
                gr.update(),
                gr.update(),
                *([gr.update()] * 23),
            )

    def handle_login(identifier, password, required_role, auth_info):
        ok, user, msg = authenticate_user(identifier, password, required_role=required_role)
        if not ok or user is None:
            return auth_info, gr.update(), f"❌ {msg}", *([gr.update()] * 23)

        if user["role"] == "teacher":
            new_auth = {"role": "teacher", "user_id": user["id"]}
            students = list_students()
            first_sid = students[0]["id"] if students else "aarav"
            ws = load_student_workspace(first_sid, new_auth)
            return (
                new_auth,
                gr.update(choices=_student_choices(), value=first_sid, interactive=True),
                f"✅ {msg} All student controls & HITL unlocked.",
                *ws,
            )

        new_auth = {"role": "student", "user_id": user["id"]}
        ws = load_student_workspace(user["id"], new_auth)
        return (
            new_auth,
            gr.update(choices=_student_choices(), value=user["id"], interactive=False),
            f"✅ {msg}",
            *ws,
        )

    def handle_logout():
        new_auth = {"role": "logged_out", "user_id": None}
        ws = load_student_workspace(None, new_auth)
        return (
            new_auth,
            gr.update(choices=_student_choices(), value=None, interactive=True),
            "🔒 Logged out cleanly. Log in or register to resume your saved progress.",
            *ws,
        )

    def handle_topic_dropdown_input(student_id: str, dropdown_val: str):
        if not student_id or dropdown_val == CUSTOM_TOPIC_OPTION:
            return gr.update(), gr.update(), gr.update(), gr.update()
        s = update_student_fields(student_id, active_topic=dropdown_val)
        return render_student_banner(student_id), _format_roadmap_markdown(dropdown_val, s), dropdown_val, ""

    def handle_custom_topic_typing(query: str, student_id: str | None):
        extra = []
        if student_id:
            try:
                extra = get_student(student_id).get("custom_topics", [])
            except KeyError:
                extra = []
        matches = suggest_topics(query, extra_topics=extra, limit=8)
        dropdown_upd = gr.update(value=CUSTOM_TOPIC_OPTION) if (query and query.strip()) else gr.update()
        return gr.update(choices=matches, value=None), dropdown_upd

    def handle_suggestion_pick(picked: str | None):
        if not picked:
            return gr.update(), gr.update()
        return picked, CUSTOM_TOPIC_OPTION

    def handle_initialize_custom_or_selected_topic(student_id: str, dropdown_val: str, custom_text: str, level: str, style: str, auth_info: dict[str, Any]):
        if not student_id or auth_info.get("role") == "logged_out":
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        target_topic = custom_text.strip() if (custom_text and custom_text.strip()) else (dropdown_val if dropdown_val != CUSTOM_TOPIC_OPTION else "")
        if not target_topic:
            return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

        res = run_custom_topic_orchestration(
            student_id=student_id,
            custom_topic=target_topic,
            proficiency=level,
            teaching_style=style,
            use_embeddings=True,
        )
        s = res["student"]
        g = res["goal"]
        rag = res["rag_result"]
        roadmap_md_txt = _format_roadmap_markdown(res["topic"], s)
        topic_choices = _topic_choices_for_student(s)
        all_topic_opts = [t for t in topic_choices if t != CUSTOM_TOPIC_OPTION]

        inspector = render_inspector_card(
            student=s,
            state="IDLE",
            style_name=style,
            strategy=f"Custom Topic Roadmap ({level})",
            rationale=f"Generated {len(res['custom_roadmap']['subtopics'])} subtopics and SMART goal for '{res['topic']}'.",
            grasped=", ".join(s["strengths"]),
            gap=", ".join(s["identified_gaps"]) or "Initial baseline",
            confidence=1.0,
            mastery=int(s["topic_mastery"].get(res["topic"], 20)),
            target_mastery=g["target_mastery_pct"] if g else 80,
            trend="Starting",
            learning_feedback="Roadmap & SMART goal initialized. Answer the opening prompt below!",
            rag_chunks=rag["chunks"],
            rag_available=rag.get("rag_available", False),
            fallback_notice=rag.get("fallback_notice", ""),
            trace=res.get("trace", []),
            hitl_item=res.get("hitl_item"),
        )
        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        p_md = format_learning_plan_markdown(res["plan_record"])
        return (
            render_student_banner(student_id),
            gr.update(choices=topic_choices, value=res["topic"]),
            s["chat_history"],
            inspector,
            roadmap_md_txt,
            gr.update(choices=all_topic_opts, value=res["topic"]),
            gr.update(choices=all_topic_opts, value=res["topic"]),
            p_md,
            _format_admin_roster_markdown(auth_info),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_start_topic(student_id: str, dropdown_val: str, custom_text: str, level: str, style: str):
        if not student_id:
            return gr.update(), gr.update(), gr.update(), gr.update()
        topic = custom_text.strip() if (dropdown_val == CUSTOM_TOPIC_OPTION and custom_text.strip()) else (
            custom_text.strip() if (custom_text.strip() and dropdown_val not in PREDEFINED_TOPICS) else dropdown_val
        )
        if topic == CUSTOM_TOPIC_OPTION:
            topic = PREDEFINED_TOPICS[0]
        update_student_fields(student_id, active_topic=topic, teaching_preference=style, proficiency=level)
        s = get_student(student_id)
        g = get_active_goal(student_id)
        roadmap = s.get("topic_roadmaps", {}).get(topic)
        rag = retrieve_curriculum_context(
            topic=topic,
            goal_text=g["specific_objective"] if g else topic,
            knowledge_gaps=s.get("identified_gaps", []),
            proficiency=level,
            top_k=3,
        )
        opening = start_topic_session(
            topic,
            teaching_style=style,
            student=s,
            goal=g,
            rag_chunks=rag["chunks"],
            fallback_notice=rag.get("fallback_notice", ""),
            custom_roadmap=roadmap,
        )
        chat = [{"role": "assistant", "content": f"📚 **Session Reset for {s['name']}** — Topic: **{topic}** | Level: **{level}** | Style: **{style}**\n\n{opening}"}]
        update_student_fields(student_id, chat_history=chat)

        inspector = render_inspector_card(
            student=s,
            state="IDLE",
            style_name=style,
            strategy=f"Personalized Opening ({style})",
            rationale=f"Initialized {topic} at {level} level.",
            grasped=", ".join(s["strengths"]),
            gap=", ".join(s["identified_gaps"]) or "Baseline assessment",
            confidence=1.0,
            mastery=int(s["topic_mastery"].get(topic, s["overall_mastery"])),
            target_mastery=g["target_mastery_pct"] if g else 80,
            trend="Starting",
            learning_feedback="Share your initial intuition below so I can tailor the next step.",
            rag_chunks=rag["chunks"],
            rag_available=rag.get("rag_available", False),
            fallback_notice=rag.get("fallback_notice", ""),
        )
        return render_student_banner(student_id), chat, inspector, _format_roadmap_markdown(topic, s)

    def handle_style_change(student_id: str, style: str):
        if student_id and style in ALL_TEACHING_STYLES:
            update_student_fields(student_id, teaching_preference=style)
        return render_student_banner(student_id)

    def handle_level_change(student_id: str, level: str):
        if student_id and level in ("Beginner", "Intermediate", "Advanced"):
            update_student_fields(student_id, proficiency=level)
        return render_student_banner(student_id)

    def handle_submit_turn(student_id: str, user_msg: str, dropdown_val: str, custom_text: str, style: str, auth_info: dict[str, Any]):
        if not student_id or not user_msg or not user_msg.strip():
            s = get_student(student_id) if student_id else None
            return render_student_banner(student_id), s.get("chat_history", []) if s else [], gr.update(), "", gr.update(), gr.update(), gr.update()

        topic = custom_text.strip() if (dropdown_val == CUSTOM_TOPIC_OPTION and custom_text.strip()) else dropdown_val
        if topic == CUSTOM_TOPIC_OPTION:
            topic = get_student(student_id)["active_topic"]

        res = run_teaching_orchestration(
            student_id=student_id,
            topic=topic,
            teaching_style=style,
            student_input=user_msg.strip(),
            use_embeddings=True,
        )
        s = res["student"]
        g = res["goal"]
        t_eval = res["teaching_eval"]
        rag = res["rag_result"]
        inspector = render_inspector_card(
            student=s,
            state=t_eval["state"],
            style_name=style,
            strategy=t_eval["strategy_name"],
            rationale=t_eval["pedagogical_rationale"],
            grasped=t_eval["what_student_grasped"],
            gap=t_eval["identified_gap"],
            confidence=t_eval["confidence"],
            mastery=res["updated_mastery"],
            target_mastery=g["target_mastery_pct"] if g else 80,
            trend=t_eval["understanding_trend"],
            learning_feedback=t_eval["learning_focused_feedback"],
            rag_chunks=rag["chunks"],
            rag_available=rag.get("rag_available", False),
            fallback_notice=rag.get("fallback_notice", ""),
            trace=res.get("trace", []),
            hitl_item=res.get("hitl_item"),
        )
        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            s["chat_history"],
            inspector,
            "",
            _format_admin_roster_markdown(auth_info),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_reexplain(student_id: str, dropdown_val: str, custom_text: str, style: str):
        if not student_id:
            return gr.update(), gr.update(), gr.update()
        s = get_student(student_id)
        topic = custom_text.strip() if (dropdown_val == CUSTOM_TOPIC_OPTION and custom_text.strip()) else dropdown_val
        if topic == CUSTOM_TOPIC_OPTION:
            topic = s["active_topic"]
        chat = s.get("chat_history", [])
        last_user = next((m["content"] for m in reversed(chat) if m["role"] == "user"), None)
        if not last_user:
            last_user = f"Please explain the core concepts of {topic} clearly in my preferred style."

        res = run_teaching_orchestration(
            student_id=student_id,
            topic=topic,
            teaching_style=style,
            student_input=f"[Re-explain request in {style} style] {last_user}",
            use_embeddings=True,
        )
        s = res["student"]
        g = res["goal"]
        t_eval = res["teaching_eval"]
        rag = res["rag_result"]
        inspector = render_inspector_card(
            student=s,
            state=t_eval["state"],
            style_name=style,
            strategy=f"{t_eval['strategy_name']} ({style})",
            rationale=t_eval["pedagogical_rationale"],
            grasped=t_eval["what_student_grasped"],
            gap=t_eval["identified_gap"],
            confidence=t_eval["confidence"],
            mastery=res["updated_mastery"],
            target_mastery=g["target_mastery_pct"] if g else 80,
            trend=t_eval["understanding_trend"],
            learning_feedback=t_eval["learning_focused_feedback"],
            rag_chunks=rag["chunks"],
            rag_available=rag.get("rag_available", False),
            fallback_notice=rag.get("fallback_notice", ""),
            trace=res.get("trace", []),
            hitl_item=res.get("hitl_item"),
        )
        return render_student_banner(student_id), s["chat_history"], inspector

    def handle_compare_all_styles(student_id: str, dropdown_val: str, custom_text: str):
        if not student_id:
            return "Please sign in first.", gr.update(open=True)
        s = get_student(student_id)
        topic = custom_text.strip() if (dropdown_val == CUSTOM_TOPIC_OPTION and custom_text.strip()) else dropdown_val
        if topic == CUSTOM_TOPIC_OPTION:
            topic = s["active_topic"]
        g = get_active_goal(student_id)
        roadmap = s.get("topic_roadmaps", {}).get(topic)
        rag = retrieve_curriculum_context(
            topic=topic,
            goal_text=g["specific_objective"] if g else topic,
            knowledge_gaps=s.get("identified_gaps", []),
            proficiency=s["proficiency"],
            top_k=3,
            use_embeddings=True,
        )
        comp = demonstrate_all_five_styles(
            topic=topic,
            student=s,
            goal=g,
            rag_chunks=rag["chunks"],
            fallback_notice=rag.get("fallback_notice", ""),
            custom_roadmap=roadmap,
        )
        rag_note = (
            "*Grounded in local Curriculum RAG*"
            if rag.get("rag_available")
            else f"*{rag.get('fallback_notice')}*"
        )
        md = (
            f"### ✨ All 5 Teaching Styles for **{topic}** *(Tailored to {s['name']} — {s['proficiency']})*\n"
            f"{rag_note}\n\n"
            f"---\n#### 1. 🎭 Analogy-Based\n{comp.analogy}\n\n"
            f"---\n#### 2. 📊 Diagram / Visual\n{comp.diagram_visual}\n\n"
            f"---\n#### 3. 📝 Crisp Bullets\n{comp.crisp_bullets}\n\n"
            f"---\n#### 4. 💡 Example-Based\n{comp.examples}\n\n"
            f"---\n#### 5. 🧪 Practice-First\n{comp.practice_first}\n"
        )
        return md, gr.update(open=True)

    def handle_save_goal(student_id, subj, top, spec, meas, pct, hrs, tdate, rel, auth_info):
        if not student_id:
            return gr.update(), "Sign in first.", gr.update(), gr.update(), gr.update(), gr.update()
        res = run_goal_planning_orchestration(
            student_id=student_id,
            goal_input={
                "subject": subj,
                "topic": top,
                "specific_objective": spec,
                "measurable_metric": meas,
                "target_mastery_pct": int(pct),
                "available_hours_per_week": float(hrs),
                "target_date": tdate.strip(),
                "relevant_context": rel,
            },
            use_embeddings=True,
        )
        val = res["goal_validation"]
        if not val["valid"]:
            err_md = "#### ❌ SMART Goal Validation Failed\n" + "\n".join([f"- {e}" for e in val["errors"]])
            return render_student_banner(student_id), err_md, gr.update(), gr.update(), gr.update(), gr.update()

        warn_md = ""
        if val["warnings"]:
            warn_md = "\n**Pacing Advisories:**\n" + "\n".join([f"- ⚠️ {w}" for w in val["warnings"]])

        val_md = f"#### ✅ SMART Goal Validated & Plan Generated{warn_md}\n\n*Trace:* `{' -> '.join(res.get('trace', []))}`"
        p_md = format_learning_plan_markdown(res["plan_record"])
        s = get_student(student_id)
        cmap = get_curriculum_map(subject=subj, topic=top, custom_roadmap=s.get("topic_roadmaps", {}).get(top))
        cmap_lines = ["#### 🗺️ Mapped Curriculum Objectives"]
        if cmap["mapped_units"]:
            for u in cmap["mapped_units"]:
                cmap_lines.append(f"- **{u['subject']} > {u['unit']}**")
                for o in u["objectives"]:
                    cmap_lines.append(f"  - `{o['chunk_id']}` ({o['difficulty']}): {o['learning_objective']}")
        else:
            cmap_lines.append(f"- Custom topic `{top}`: mapped directly to student's SMART goal.")

        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            val_md,
            p_md,
            "\n".join(cmap_lines),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_recalc_plan(student_id, hrs, tdate, auth_info):
        if not student_id:
            return gr.update(), "Sign in first.", gr.update(), gr.update(), gr.update()
        res = run_goal_planning_orchestration(
            student_id=student_id,
            recalc_params={"target_date": tdate.strip(), "available_hours_per_week": float(hrs)},
            use_embeddings=True,
        )
        val = res["goal_validation"]
        if not val["valid"]:
            err_md = "#### ❌ Recalculation Failed\n" + "\n".join([f"- {e}" for e in val["errors"]])
            return render_student_banner(student_id), err_md, gr.update(), gr.update(), gr.update()

        val_md = (
            f"#### 🔁 Schedule Automatically Recalculated\n"
            f"- Updated for **{tdate}** at **{hrs} hrs/week**.\n"
            f"- Queued for Teacher HITL Approval (`#{res['hitl_item']['id']}`)."
        )
        p_md = format_learning_plan_markdown(res["plan_record"])
        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            val_md,
            p_md,
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_generate_assessment(student_id: str, topic: str):
        if not student_id:
            return [], "Sign in first.", "", "", ""
        s = get_student(student_id)
        g = get_active_goal(student_id)
        roadmap = s.get("topic_roadmaps", {}).get(topic)
        rag = retrieve_curriculum_context(
            topic=topic,
            goal_text=g["specific_objective"] if g else topic,
            knowledge_gaps=s.get("identified_gaps", []),
            proficiency=s["proficiency"],
            top_k=3,
            use_embeddings=True,
        )
        qset = generate_assessment_questions(
            topic,
            s,
            g,
            rag["chunks"],
            fallback_notice=rag.get("fallback_notice", ""),
            custom_roadmap=roadmap,
        )
        q_dicts = [q.model_dump() for q in qset.questions]
        rag_note = (
            "*(Questions grounded in Curriculum RAG)*"
            if rag.get("rag_available")
            else f"*(Non-RAG Fallback: {rag.get('fallback_notice')})*"
        )
        lines = [
            f"### 📝 Assessment for **{s['name']}** ({s['proficiency']}) — {topic} *(Target Threshold: {g['target_mastery_pct'] if g else 80}%)*",
            rag_note,
            "",
        ]
        for q in q_dicts:
            lines.append(f"**Q{q['question_id']}** *({q['learning_objective']})*: {q['question_text']}\n")
        return q_dicts, "\n".join(lines), "", "", ""

    def handle_submit_assessment(student_id: str, topic: str, questions: list[dict[str, Any]], a1: str, a2: str, a3: str, auth_info: dict[str, Any]):
        if not student_id or not questions:
            return render_student_banner(student_id), "Please click **Generate 3-Question Assessment** first.", "", gr.update(), gr.update(), gr.update()

        res = run_assessment_orchestration(
            student_id=student_id,
            topic=topic,
            questions=questions,
            answers=[a1, a2, a3],
            use_embeddings=True,
        )
        a_eval = res["assessment_eval"]
        rec = res["assessment_record"]
        rem = res["remediation_eval"]
        s = res["student"]
        rag = res["rag_result"]

        status_txt = "✅ MET SMART GOAL THRESHOLD" if rec["passed"] else "📌 BELOW THRESHOLD — ADAPTIVE REMEDIATION TRIGGERED"
        gaps_md = "\n".join([f"- {g}" for g in a_eval["knowledge_gaps"]]) or "- No major gaps remaining."
        strengths_md = "\n".join([f"- {st}" for st in a_eval["strengths_observed"]]) or "- Keep practicing."
        breakdown_md = "\n".join([f"- {b}" for b in a_eval["question_breakdown"]])
        hitl_note = (
            f"\n\n🛑 **Teacher Intervention Triggered (HITL #{res['hitl_item']['id']}):** {a_eval['intervention_reason']}"
            if res.get("hitl_item")
            else ""
        )

        result_md = (
            f"### 📊 Assessment Evaluation — {s['name']}\n"
            f"- **Score:** `{a_eval['score_pct']}%` vs. SMART Goal Threshold `{rec['mastery_threshold']}%` ({status_txt})\n"
            f"- **Understanding Trend:** `{a_eval['understanding_trend']}`\n"
            f"- **Learning-Focused Feedback:** {a_eval['learning_focused_feedback']}\n"
            f"- **Updated Recommendation:** {a_eval['updated_recommendation']}\n\n"
            f"#### Strengths Observed\n{strengths_md}\n\n"
            f"#### Question Diagnostics\n{breakdown_md}\n\n"
            f"#### Identified Knowledge Gaps Passed to Teaching Agent\n{gaps_md}"
            f"{hitl_note}"
        )

        rag_label = (
            f"`{', '.join([c['chunk_id'] for c in rag['chunks']])}`"
            if rag.get("rag_available")
            else f"*Honest Fallback: {rag.get('fallback_notice')}*"
        )
        remed_md = (
            f"### 🎯 Targeted Adaptive Remediation ({s['teaching_preference']} Style)\n"
            f"*Reference: {rag_label}*\n\n"
            f"{rem['teacher_response']}"
        )

        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            result_md,
            remed_md,
            _format_admin_roster_markdown(auth_info),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_refresh_hitl(student_id: str | None, auth_info: dict[str, Any]):
        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return _format_admin_roster_markdown(auth_info), hitl_md, gr.update(choices=hitl_choices, value=hitl_val)

    def handle_resolve_hitl(student_id: str | None, item_id: str | int | None, decision: str, comment: str, auth_info: dict[str, Any]):
        if auth_info.get("role") == "student":
            return gr.update(), gr.update(), gr.update(), gr.update(), "🔒 Teacher/Admin login required to approve or resolve HITL items."
        if not item_id:
            return render_student_banner(student_id), gr.update(), gr.update(), gr.update(), "Select an HITL item first."
        resolved = resolve_hitl_item(int(item_id), decision, comment.strip())
        hitl_md, hitl_choices = _format_hitl_markdown(student_id, auth_info)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        plan_rec = get_latest_learning_plan(student_id) if student_id else None
        p_md = format_learning_plan_markdown(plan_rec) if plan_rec else ""
        return (
            render_student_banner(student_id),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
            p_md,
            f"✅ Item `#{resolved['id']}` marked as `{resolved['status']}`.",
        )

    def load_scenario(scenario_type: str, dropdown_val: str):
        topic = dropdown_val if dropdown_val in SAMPLE_SCENARIOS else "Recursion in Programming"
        return SAMPLE_SCENARIOS[topic].get(scenario_type, "")

    # -------------------- WIRING --------------------

    workspace_outputs = [
        auth_banner_html,
        student_banner_html,
        topic_dropdown,
        custom_topic_input,
        level_selector,
        style_selector,
        chatbot,
        inspector_html,
        roadmap_md,
        goal_subject,
        goal_topic,
        goal_specific,
        goal_measurable,
        goal_target_pct,
        goal_hours,
        goal_date,
        goal_relevant,
        plan_md,
        curriculum_map_md,
        assess_topic,
        admin_roster_md,
        hitl_queue_md,
        hitl_item_dropdown,
    ]

    reg_btn.click(
        fn=handle_register_student,
        inputs=[reg_name, reg_email, reg_password, reg_level, reg_style, reg_hours, reg_topic, auth_state],
        outputs=[auth_state, student_selector, reg_status_md, reg_name, reg_email, reg_password] + workspace_outputs,
    )
    student_login_btn.click(
        fn=lambda ident, pw, a: handle_login(ident, pw, "student", a),
        inputs=[login_identifier, login_password, auth_state],
        outputs=[auth_state, student_selector, login_status_md] + workspace_outputs,
    )
    teacher_login_btn.click(
        fn=lambda ident, pw, a: handle_login(ident, pw, "teacher", a),
        inputs=[login_identifier, login_password, auth_state],
        outputs=[auth_state, student_selector, login_status_md] + workspace_outputs,
    )
    logout_btn.click(
        fn=handle_logout,
        inputs=[],
        outputs=[auth_state, student_selector, login_status_md] + workspace_outputs,
    )

    student_selector.change(fn=load_student_workspace, inputs=[student_selector, auth_state], outputs=workspace_outputs)
    refresh_profile_btn.click(fn=load_student_workspace, inputs=[student_selector, auth_state], outputs=workspace_outputs)
    demo.load(fn=load_student_workspace, inputs=[student_selector, auth_state], outputs=workspace_outputs)

    topic_dropdown.input(
        fn=handle_topic_dropdown_input,
        inputs=[student_selector, topic_dropdown],
        outputs=[student_banner_html, roadmap_md, assess_topic, custom_topic_input],
    )
    custom_topic_input.input(
        fn=handle_custom_topic_typing,
        inputs=[custom_topic_input, student_selector],
        outputs=[topic_suggestions_radio, topic_dropdown],
    )
    topic_suggestions_radio.input(
        fn=handle_suggestion_pick,
        inputs=[topic_suggestions_radio],
        outputs=[custom_topic_input, topic_dropdown],
    )
    init_custom_btn.click(
        fn=handle_initialize_custom_or_selected_topic,
        inputs=[student_selector, topic_dropdown, custom_topic_input, level_selector, style_selector, auth_state],
        outputs=[
            student_banner_html,
            topic_dropdown,
            chatbot,
            inspector_html,
            roadmap_md,
            goal_topic,
            assess_topic,
            plan_md,
            admin_roster_md,
            hitl_queue_md,
            hitl_item_dropdown,
        ],
    )

    start_btn.click(
        fn=handle_start_topic,
        inputs=[student_selector, topic_dropdown, custom_topic_input, level_selector, style_selector],
        outputs=[student_banner_html, chatbot, inspector_html, roadmap_md],
    )
    level_selector.input(
        fn=handle_level_change,
        inputs=[student_selector, level_selector],
        outputs=[student_banner_html],
    )
    style_selector.input(
        fn=handle_style_change,
        inputs=[student_selector, style_selector],
        outputs=[student_banner_html],
    )
    send_btn.click(
        fn=handle_submit_turn,
        inputs=[student_selector, student_input, topic_dropdown, custom_topic_input, style_selector, auth_state],
        outputs=[student_banner_html, chatbot, inspector_html, student_input, admin_roster_md, hitl_queue_md, hitl_item_dropdown],
    )
    student_input.submit(
        fn=handle_submit_turn,
        inputs=[student_selector, student_input, topic_dropdown, custom_topic_input, style_selector, auth_state],
        outputs=[student_banner_html, chatbot, inspector_html, student_input, admin_roster_md, hitl_queue_md, hitl_item_dropdown],
    )
    reexplain_btn.click(
        fn=handle_reexplain,
        inputs=[student_selector, topic_dropdown, custom_topic_input, style_selector],
        outputs=[student_banner_html, chatbot, inspector_html],
    )
    compare_styles_btn.click(
        fn=handle_compare_all_styles,
        inputs=[student_selector, topic_dropdown, custom_topic_input],
        outputs=[compare_styles_md, compare_accordion],
    )

    btn_correct.click(fn=lambda t: load_scenario("correct", t), inputs=[topic_dropdown], outputs=[student_input])
    btn_partial.click(fn=lambda t: load_scenario("partial", t), inputs=[topic_dropdown], outputs=[student_input])
    btn_wrong.click(fn=lambda t: load_scenario("wrong", t), inputs=[topic_dropdown], outputs=[student_input])
    btn_confused.click(fn=lambda t: load_scenario("confused", t), inputs=[topic_dropdown], outputs=[student_input])

    goal_topic.input(
        fn=lambda t: SUBJECT_TOPIC_MAP.get(t, "Personalized Study"),
        inputs=[goal_topic],
        outputs=[goal_subject],
    )
    save_goal_btn.click(
        fn=handle_save_goal,
        inputs=[student_selector, goal_subject, goal_topic, goal_specific, goal_measurable, goal_target_pct, goal_hours, goal_date, goal_relevant, auth_state],
        outputs=[student_banner_html, goal_validation_md, plan_md, curriculum_map_md, hitl_queue_md, hitl_item_dropdown],
    )
    recalc_btn.click(
        fn=handle_recalc_plan,
        inputs=[student_selector, goal_hours, goal_date, auth_state],
        outputs=[student_banner_html, goal_validation_md, plan_md, hitl_queue_md, hitl_item_dropdown],
    )

    gen_assess_btn.click(
        fn=handle_generate_assessment,
        inputs=[student_selector, assess_topic],
        outputs=[assessment_questions_state, questions_md, ans1, ans2, ans3],
    )
    submit_assess_btn.click(
        fn=handle_submit_assessment,
        inputs=[student_selector, assess_topic, assessment_questions_state, ans1, ans2, ans3, auth_state],
        outputs=[student_banner_html, assess_result_md, remediation_md, admin_roster_md, hitl_queue_md, hitl_item_dropdown],
    )

    refresh_hitl_btn.click(
        fn=handle_refresh_hitl,
        inputs=[student_selector, auth_state],
        outputs=[admin_roster_md, hitl_queue_md, hitl_item_dropdown],
    )
    approve_hitl_btn.click(
        fn=lambda sid, iid, c, a: handle_resolve_hitl(sid, iid, "APPROVED", c, a),
        inputs=[student_selector, hitl_item_dropdown, teacher_comment_box, auth_state],
        outputs=[student_banner_html, hitl_queue_md, hitl_item_dropdown, plan_md, hitl_status_md],
    )
    intervene_hitl_btn.click(
        fn=lambda sid, iid, c, a: handle_resolve_hitl(sid, iid, "INTERVENED", c, a),
        inputs=[student_selector, hitl_item_dropdown, teacher_comment_box, auth_state],
        outputs=[student_banner_html, hitl_queue_md, hitl_item_dropdown, plan_md, hitl_status_md],
    )
    reject_hitl_btn.click(
        fn=lambda sid, iid, c, a: handle_resolve_hitl(sid, iid, "REJECTED", c, a),
        inputs=[student_selector, hitl_item_dropdown, teacher_comment_box, auth_state],
        outputs=[student_banner_html, hitl_queue_md, hitl_item_dropdown, plan_md, hitl_status_md],
    )


app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7861))
    uvicorn.run("app:app", host="0.0.0.0", port=port, proxy_headers=True, forwarded_allow_ips="*")

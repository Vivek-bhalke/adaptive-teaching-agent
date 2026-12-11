"""
Unified FastAPI Backend + Gradio 6 Frontend for the Personalized Adaptive Teaching Agent.
Supports:
- Multi-Student Personalization (3 isolated personas + SQLite persistence)
- SMART Goals & Auto-Recalculating Daily/Weekly Learning Plans
- LangGraph Agent Orchestration & Human-in-the-Loop (HITL) Teacher Controls
- 5 Distinct Teaching Styles + All-5-Styles Comparison Demo
- Learning-Focused Feedback (understanding & mastery only, zero points/streaks)
- Assessment -> Evaluation -> Knowledge Gap ID -> Adaptive Teaching -> Progress Update
- Curriculum Mapping & RAG Retrieval
"""

import os
from datetime import date, timedelta
from typing import Any

import gradio as gr
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from curriculum_rag import SUBJECT_TOPIC_MAP, get_curriculum_map, retrieve_curriculum_context
from database import (
    get_active_goal,
    get_latest_learning_plan,
    get_student,
    get_student_assessments,
    init_db,
    list_hitl_items,
    list_students,
    resolve_hitl_item,
    save_learning_plan,
    update_student_fields,
)
from orchestrator import (
    run_assessment_orchestration,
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

# Initialize database & seed personas on module import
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
    description="Multi-student personalized learning orchestration with SMART goals, Curriculum RAG, 5 teaching styles, assessments, and HITL.",
    version="2.0.0",
)


class PreferenceUpdateRequest(BaseModel):
    teaching_preference: str
    active_topic: str | None = None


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


@fastapi_app.get("/api/students")
def api_list_students():
    return {"students": list_students()}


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
        updated = update_student_fields(student_id, **fields)
        return {"student": updated}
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
def api_curriculum_map(subject: str | None = None, topic: str | None = None):
    return get_curriculum_map(subject=subject, topic=topic)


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
        )
        return {"topic": req.topic, "student_id": req.student_id, "styles": comp.model_dump(), "rag_chunks": rag["chunks"]}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@fastapi_app.post("/api/assess/generate")
def api_assess_generate(req: AssessGenerateRequest):
    try:
        student = get_student(req.student_id)
        goal = get_active_goal(req.student_id)
        rag = retrieve_curriculum_context(
            topic=req.topic,
            goal_text=goal["specific_objective"] if goal else req.topic,
            knowledge_gaps=student.get("identified_gaps", []),
            proficiency=student["proficiency"],
            top_k=3,
            use_embeddings=req.use_embeddings,
        )
        qset = generate_assessment_questions(req.topic, student, goal, rag["chunks"])
        return {"assessment": qset.model_dump(), "rag_chunks": rag["chunks"]}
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
        "correct": "Plants use sunlight, water, and CO2 in chloroplasts to make glucose and oxygen; cellular respiration in mitochondria breaks down glucose into ATP.",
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

TOPICS_LIST = list(SUBJECT_TOPIC_MAP.keys())


def _student_choices():
    return [(f"{s['name']} ({s['proficiency']})", s["id"]) for s in list_students()]


def render_student_banner(student_id: str) -> str:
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

    return f"""
    <div style="background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%); border: 1.5px solid #bfdbfe; border-radius: 12px; padding: 16px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
            <div>
                <span style="font-size:18px; font-weight:800; color:#0f172a;">👤 {s['name']}</span>
                <span style="background:#1d4ed8; color:white; padding:2px 10px; border-radius:14px; font-size:12px; font-weight:700; margin-left:8px;">{s['proficiency']}</span>
                <span style="background:#0f766e; color:white; padding:2px 10px; border-radius:14px; font-size:12px; font-weight:700; margin-left:6px;">{STYLE_ICONS.get(s['teaching_preference'], '')} Pref: {s['teaching_preference']}</span>
            </div>
            <div style="font-size:12px; font-weight:700; color:#334155;">
                Plan: <code>{plan_status}</code> &nbsp;|&nbsp; Pending HITL: <span style="color:{'#dc2626' if pending_hitl else '#059669'};">{pending_hitl}</span>
            </div>
        </div>
        <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; font-size:12.5px;">
            <div style="background:white; border:1px solid #e2e8f0; border-radius:8px; padding:10px;">
                <div style="font-weight:700; color:#475569; text-transform:uppercase; font-size:11px;">Strengths & Weaknesses</div>
                <div style="margin-top:4px;"><b>Strengths:</b> {', '.join(s['strengths'])}</div>
                <div style="margin-top:3px;"><b>Focus Areas:</b> {', '.join(s['weaknesses'])}</div>
            </div>
            <div style="background:white; border:1px solid #e2e8f0; border-radius:8px; padding:10px;">
                <div style="font-weight:700; color:#475569; text-transform:uppercase; font-size:11px;">Active SMART Goal (By {goal_date})</div>
                <div style="margin-top:4px;">{goal_text}</div>
                <div style="margin-top:4px;"><b>Mastery vs Goal:</b> {topic_pct}% / {goal_target}% target ({s['available_hours_per_week']} hrs/wk)</div>
            </div>
            <div style="background:white; border:1px solid #e2e8f0; border-radius:8px; padding:10px;">
                <div style="font-weight:700; color:#475569; text-transform:uppercase; font-size:11px;">Identified Gaps & Growth ({trend})</div>
                <ul style="margin:4px 0 4px 16px; padding:0;">{gaps_html}</ul>
                <div style="color:#0f766e;"><b>Learning Focus:</b> {recent_fb}</div>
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

    rag_html = ""
    if rag_chunks:
        items = "".join([
            f"<li><b>[{c['chunk_id']}]</b> {c['learning_objective']} <i>(score: {c.get('similarity_score', 0)})</i></li>"
            for c in rag_chunks
        ])
        rag_html = f"<ul style='margin:4px 0 0 16px; padding:0; font-size:12px;'>{items}</ul>"
    else:
        rag_html = "<div style='font-size:12px; color:#64748b;'>RAG retrieval runs automatically on every turn.</div>"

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
            <div style="font-size: 10.5px; font-weight: 700; color: #1d4ed8; text-transform: uppercase;">Curriculum RAG Chunks Used</div>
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


def _format_hitl_markdown(student_id: str) -> tuple[str, list[tuple[str, str]]]:
    all_items = list_hitl_items()
    if not all_items:
        return "No HITL approval or intervention items in queue.", []

    lines = ["### 👩‍🏫 Teacher Human-in-the-Loop (HITL) Queue"]
    choices: list[tuple[str, str]] = []
    for item in all_items:
        badge = "🟡 PENDING" if item["status"] == "PENDING" else f"✅ {item['status']}"
        highlight = " *(Active Student)*" if item["student_id"] == student_id else ""
        lines.append(
            f"- **#{item['id']} [{badge}]** — `{item['action_type']}` | Student: `{item['student_id']}`{highlight}\n"
            f"  - **{item['title']}**\n"
            f"  - {item['details']}"
            + (f"\n  - *Teacher Note:* {item['teacher_comment']}" if item.get("teacher_comment") else "")
        )
        choices.append((f"#{item['id']} [{item['status']}] {item['title']}", str(item["id"])))
    return "\n".join(lines), choices


# -----------------------------------------------------------------------------
# GRADIO UI LAYOUT & EVENT HANDLERS
# -----------------------------------------------------------------------------

with gr.Blocks(title="Personalized Adaptive Teaching Agent (V2)") as demo:
    assessment_questions_state = gr.State([])

    gr.Markdown(
        """
        # 🎓 Personalized Adaptive Teaching Agent
        ### Multi-Student Personalization &bull; SMART Goals & Dynamic Plans &bull; Curriculum RAG &bull; 5 Teaching Styles &bull; Teacher HITL
        """
    )

    with gr.Row():
        student_selector = gr.Dropdown(
            choices=_student_choices(),
            value="aarav",
            label="Active Student Persona (Switch anytime — isolated context & progress persist)",
            scale=4,
        )
        refresh_profile_btn = gr.Button("🔄 Refresh Profile & Progress", scale=1)

    student_banner_html = gr.HTML(value=render_student_banner("aarav"))

    with gr.Tabs():
        # ==================== TAB 1: ADAPTIVE TUTORING & 5 STYLES ====================
        with gr.Tab("1. Adaptive Tutoring & 5 Teaching Styles"):
            with gr.Row():
                with gr.Column(scale=5):
                    with gr.Row():
                        topic_dropdown = gr.Dropdown(
                            choices=TOPICS_LIST,
                            value="Recursion in Programming",
                            label="Curriculum Topic",
                            scale=3,
                        )
                        start_btn = gr.Button("🔄 Start / Reset Topic Session", variant="primary", scale=2)

                    style_selector = gr.Radio(
                        choices=ALL_TEACHING_STYLES,
                        value="Diagram / Visual",
                        label="Student Preferred Teaching Style",
                        info="Changing this updates the student's preference and shapes explanations immediately.",
                    )

                    chatbot = gr.Chatbot(label="Isolated Student Tutoring Conversation", height=380)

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

            with gr.Accordion("📚 All 5 Teaching Styles Comparison (Same Topic)", open=False) as compare_accordion:
                compare_styles_md = gr.Markdown("Click **Compare All 5 Styles on Topic** above to generate all 5 styles side-by-side.")

        # ==================== TAB 2: SMART GOALS & LEARNING PLAN ====================
        with gr.Tab("2. SMART Goals & Learning Plan"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🎯 Create / Update Student SMART Goal")
                    goal_subject = gr.Dropdown(
                        choices=["Computer Science", "Physics", "Biology", "Economics"],
                        value="Computer Science",
                        label="Subject (Relevant)",
                    )
                    goal_topic = gr.Dropdown(choices=TOPICS_LIST, value="Recursion in Programming", label="Curriculum Topic")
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
                ### 📝 Mastery Assessment Flow
                **Assessment → Evaluation vs. SMART Goal Threshold → Knowledge Gap Identification → Curriculum RAG + Adaptive Teaching → Isolated Student Progress Update**
                """
            )
            with gr.Row():
                assess_topic = gr.Dropdown(choices=TOPICS_LIST, value="Recursion in Programming", label="Assessment Topic", scale=3)
                gen_assess_btn = gr.Button("📝 Generate 3-Question Assessment", variant="primary", scale=2)

            questions_md = gr.Markdown("Click **Generate 3-Question Assessment** to create questions calibrated to the active student's SMART goal and proficiency.")

            ans1 = gr.Textbox(label="Answer to Question 1", lines=2, placeholder="Enter your answer for Q1...")
            ans2 = gr.Textbox(label="Answer to Question 2", lines=2, placeholder="Enter your answer for Q2...")
            ans3 = gr.Textbox(label="Answer to Question 3", lines=2, placeholder="Enter your answer for Q3...")

            submit_assess_btn = gr.Button("🚀 Submit Assessment & Trigger Adaptive Remediation", variant="primary")

            with gr.Row():
                assess_result_md = gr.Markdown("")
                remediation_md = gr.Markdown("")

        # ==================== TAB 4: TEACHER HITL CONSOLE ====================
        with gr.Tab("4. Teacher HITL Approval & Intervention"):
            gr.Markdown(
                """
                ### 👩‍🏫 Human-in-the-Loop (HITL) Governance Console
                Review and approve generated/recalculated learning plans or intervene when a student struggles below their SMART goal mastery threshold.
                """
            )
            hitl_queue_md = gr.Markdown("")
            with gr.Row():
                hitl_item_dropdown = gr.Dropdown(choices=[], label="Select HITL Item to Resolve", scale=3)
                refresh_hitl_btn = gr.Button("🔄 Refresh HITL Queue", scale=1)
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

    def load_student_workspace(student_id: str):
        s = get_student(student_id)
        g = get_active_goal(student_id)
        plan_rec = get_latest_learning_plan(student_id)
        topic = s["active_topic"] if s["active_topic"] in TOPICS_LIST else TOPICS_LIST[0]
        style = s["teaching_preference"] if s["teaching_preference"] in ALL_TEACHING_STYLES else ALL_TEACHING_STYLES[0]
        chat = s.get("chat_history", [])
        if not chat:
            rag = retrieve_curriculum_context(
                topic=topic,
                goal_text=g["specific_objective"] if g else topic,
                knowledge_gaps=s.get("identified_gaps", []),
                proficiency=s["proficiency"],
                top_k=2,
                use_embeddings=False,
            )
            opening = (
                f"📚 **Welcome back, {s['name']}!** ({s['proficiency']} | Style: **{style}**)\n\n"
                f"We're working toward your SMART goal: *{g['specific_objective'] if g else topic}*.\n"
                f"What is your current understanding of **{topic}**?"
            )
            chat = [{"role": "assistant", "content": opening}]
        else:
            rag = retrieve_curriculum_context(
                topic=topic,
                goal_text=g["specific_objective"] if g else topic,
                knowledge_gaps=s.get("identified_gaps", []),
                proficiency=s["proficiency"],
                top_k=2,
                use_embeddings=False,
            )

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
        )

        # Goal & Plan tab fields
        g_subj = g["subject"] if g else SUBJECT_TOPIC_MAP.get(topic, "Computer Science")
        g_top = g["topic"] if g else topic
        g_spec = g["specific_objective"] if g else ""
        g_meas = g["measurable_metric"] if g else ""
        g_pct = g["target_mastery_pct"] if g else 80
        g_hrs = g["available_hours_per_week"] if g else s["available_hours_per_week"]
        g_date = g["target_date"] if g else (date.today() + timedelta(days=14)).isoformat()
        g_rel = g["relevant_context"] if g else ""
        p_md = format_learning_plan_markdown(plan_rec) if plan_rec else "No learning plan generated yet."

        cmap = get_curriculum_map(subject=g_subj, topic=g_top)
        cmap_lines = ["#### 🗺️ Mapped Curriculum Objectives"]
        for u in cmap["mapped_units"]:
            cmap_lines.append(f"- **{u['subject']} > {u['unit']}**")
            for o in u["objectives"]:
                cmap_lines.append(f"  - `{o['chunk_id']}` ({o['difficulty']}): {o['learning_objective']}")

        hitl_md, hitl_choices = _format_hitl_markdown(student_id)
        hitl_val = hitl_choices[0][1] if hitl_choices else None

        return (
            render_student_banner(student_id),
            topic,
            style,
            chat,
            inspector,
            g_subj,
            g_top,
            g_spec,
            g_meas,
            g_pct,
            g_hrs,
            g_date,
            g_rel,
            p_md,
            "\n".join(cmap_lines),
            topic,
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_start_topic(student_id: str, topic: str, style: str):
        s = get_student(student_id)
        g = get_active_goal(student_id)
        update_student_fields(student_id, active_topic=topic, teaching_preference=style)
        s = get_student(student_id)
        rag = retrieve_curriculum_context(
            topic=topic,
            goal_text=g["specific_objective"] if g else topic,
            knowledge_gaps=s.get("identified_gaps", []),
            proficiency=s["proficiency"],
            top_k=3,
        )
        opening = start_topic_session(topic, teaching_style=style, student=s, goal=g, rag_chunks=rag["chunks"])
        chat = [{"role": "assistant", "content": f"📚 **Session Reset for {s['name']}** — Topic: **{topic}** | Style: **{style}**\n\n{opening}"}]
        update_student_fields(student_id, chat_history=chat)

        inspector = render_inspector_card(
            student=s,
            state="IDLE",
            style_name=style,
            strategy=f"Personalized Opening ({style})",
            rationale=f"Initialized {topic} using retrieved curriculum chunks and {s['proficiency']} framing.",
            grasped=", ".join(s["strengths"]),
            gap=", ".join(s["identified_gaps"]) or "Baseline assessment",
            confidence=1.0,
            mastery=int(s["topic_mastery"].get(topic, s["overall_mastery"])),
            target_mastery=g["target_mastery_pct"] if g else 80,
            trend="Starting",
            learning_feedback="Share your initial intuition below so I can tailor the next step.",
            rag_chunks=rag["chunks"],
        )
        return render_student_banner(student_id), chat, inspector

    def handle_style_change(student_id: str, style: str):
        if style in ALL_TEACHING_STYLES:
            update_student_fields(student_id, teaching_preference=style)
        return render_student_banner(student_id)

    def handle_topic_change(student_id: str, topic: str):
        if topic in TOPICS_LIST:
            update_student_fields(student_id, active_topic=topic)
        return render_student_banner(student_id)

    def handle_submit_turn(student_id: str, user_msg: str, topic: str, style: str):
        if not user_msg or not user_msg.strip():
            s = get_student(student_id)
            return render_student_banner(student_id), s.get("chat_history", []), gr.update(), "", gr.update(), gr.update()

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
            rag_chunks=res["rag_result"]["chunks"],
            trace=res.get("trace", []),
            hitl_item=res.get("hitl_item"),
        )
        hitl_md, hitl_choices = _format_hitl_markdown(student_id)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            s["chat_history"],
            inspector,
            "",
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_reexplain(student_id: str, topic: str, style: str):
        s = get_student(student_id)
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
            rag_chunks=res["rag_result"]["chunks"],
            trace=res.get("trace", []),
            hitl_item=res.get("hitl_item"),
        )
        return render_student_banner(student_id), s["chat_history"], inspector

    def handle_compare_all_styles(student_id: str, topic: str):
        s = get_student(student_id)
        g = get_active_goal(student_id)
        rag = retrieve_curriculum_context(
            topic=topic,
            goal_text=g["specific_objective"] if g else topic,
            knowledge_gaps=s.get("identified_gaps", []),
            proficiency=s["proficiency"],
            top_k=3,
            use_embeddings=True,
        )
        comp = demonstrate_all_five_styles(topic=topic, student=s, goal=g, rag_chunks=rag["chunks"])
        md = (
            f"### ✨ All 5 Teaching Styles for **{topic}** *(Tailored to {s['name']} — {s['proficiency']})*\n\n"
            f"---\n#### 1. 🎭 Analogy-Based\n{comp.analogy}\n\n"
            f"---\n#### 2. 📊 Diagram / Visual\n{comp.diagram_visual}\n\n"
            f"---\n#### 3. 📝 Crisp Bullets\n{comp.crisp_bullets}\n\n"
            f"---\n#### 4. 💡 Example-Based\n{comp.examples}\n\n"
            f"---\n#### 5. 🧪 Practice-First\n{comp.practice_first}\n"
        )
        return md, gr.update(open=True)

    def handle_save_goal(student_id, subj, top, spec, meas, pct, hrs, tdate, rel):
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
        cmap = get_curriculum_map(subject=subj, topic=top)
        cmap_lines = ["#### 🗺️ Mapped Curriculum Objectives"]
        for u in cmap["mapped_units"]:
            cmap_lines.append(f"- **{u['subject']} > {u['unit']}**")
            for o in u["objectives"]:
                cmap_lines.append(f"  - `{o['chunk_id']}` ({o['difficulty']}): {o['learning_objective']}")

        hitl_md, hitl_choices = _format_hitl_markdown(student_id)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            val_md,
            p_md,
            "\n".join(cmap_lines),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_recalc_plan(student_id, hrs, tdate):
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
        hitl_md, hitl_choices = _format_hitl_markdown(student_id)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            val_md,
            p_md,
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_generate_assessment(student_id: str, topic: str):
        s = get_student(student_id)
        g = get_active_goal(student_id)
        rag = retrieve_curriculum_context(
            topic=topic,
            goal_text=g["specific_objective"] if g else topic,
            knowledge_gaps=s.get("identified_gaps", []),
            proficiency=s["proficiency"],
            top_k=3,
            use_embeddings=True,
        )
        qset = generate_assessment_questions(topic, s, g, rag["chunks"])
        q_dicts = [q.model_dump() for q in qset.questions]
        lines = [f"### 📝 Assessment for **{s['name']}** — {topic} *(Target Threshold: {g['target_mastery_pct'] if g else 80}%)*"]
        for q in q_dicts:
            lines.append(f"**Q{q['question_id']}** *({q['learning_objective']})*: {q['question_text']}\n")
        return q_dicts, "\n".join(lines), "", "", ""

    def handle_submit_assessment(student_id: str, topic: str, questions: list[dict[str, Any]], a1: str, a2: str, a3: str):
        if not questions:
            return render_student_banner(student_id), "Please click **Generate 3-Question Assessment** first.", "", gr.update(), gr.update()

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

        status_txt = "✅ MET SMART GOAL THRESHOLD" if rec["passed"] else "📌 BELOW THRESHOLD — ADAPTIVE REMEDIATION TRIGGERED"
        gaps_md = "\n".join([f"- {g}" for g in a_eval["knowledge_gaps"]]) or "- No major gaps remaining."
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
            f"- **Learning-Focused Feedback:** {a_eval['learning_focused_feedback']}\n\n"
            f"#### Question Diagnostics\n{breakdown_md}\n\n"
            f"#### Identified Knowledge Gaps Passed to Teaching Agent\n{gaps_md}"
            f"{hitl_note}"
        )

        rag_sources = ", ".join([c["chunk_id"] for c in res["rag_result"]["chunks"]])
        remed_md = (
            f"### 🎯 Targeted Adaptive Remediation ({s['teaching_preference']} Style)\n"
            f"*Grounded in retrieved curriculum chunks: `{rag_sources}`*\n\n"
            f"{rem['teacher_response']}"
        )

        hitl_md, hitl_choices = _format_hitl_markdown(student_id)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return (
            render_student_banner(student_id),
            result_md,
            remed_md,
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
        )

    def handle_refresh_hitl(student_id: str):
        hitl_md, hitl_choices = _format_hitl_markdown(student_id)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        return hitl_md, gr.update(choices=hitl_choices, value=hitl_val)

    def handle_resolve_hitl(student_id: str, item_id: str | int | None, decision: str, comment: str):
        if not item_id:
            return render_student_banner(student_id), gr.update(), gr.update(), gr.update(), "Select an HITL item first."
        resolved = resolve_hitl_item(int(item_id), decision, comment.strip())
        hitl_md, hitl_choices = _format_hitl_markdown(student_id)
        hitl_val = hitl_choices[0][1] if hitl_choices else None
        plan_rec = get_latest_learning_plan(student_id)
        p_md = format_learning_plan_markdown(plan_rec) if plan_rec else ""
        return (
            render_student_banner(student_id),
            hitl_md,
            gr.update(choices=hitl_choices, value=hitl_val),
            p_md,
            f"✅ Item `#{resolved['id']}` marked as `{resolved['status']}`.",
        )

    def load_scenario(scenario_type: str, topic: str):
        return SAMPLE_SCENARIOS.get(topic, SAMPLE_SCENARIOS["Recursion in Programming"]).get(scenario_type, "")

    # -------------------- WIRING --------------------

    workspace_outputs = [
        student_banner_html,
        topic_dropdown,
        style_selector,
        chatbot,
        inspector_html,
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
        hitl_queue_md,
        hitl_item_dropdown,
    ]

    student_selector.change(fn=load_student_workspace, inputs=[student_selector], outputs=workspace_outputs)
    refresh_profile_btn.click(fn=load_student_workspace, inputs=[student_selector], outputs=workspace_outputs)
    demo.load(fn=load_student_workspace, inputs=[student_selector], outputs=workspace_outputs)

    start_btn.click(
        fn=handle_start_topic,
        inputs=[student_selector, topic_dropdown, style_selector],
        outputs=[student_banner_html, chatbot, inspector_html],
    )
    topic_dropdown.input(
        fn=handle_topic_change,
        inputs=[student_selector, topic_dropdown],
        outputs=[student_banner_html],
    )
    style_selector.input(
        fn=handle_style_change,
        inputs=[student_selector, style_selector],
        outputs=[student_banner_html],
    )
    send_btn.click(
        fn=handle_submit_turn,
        inputs=[student_selector, student_input, topic_dropdown, style_selector],
        outputs=[student_banner_html, chatbot, inspector_html, student_input, hitl_queue_md, hitl_item_dropdown],
    )
    student_input.submit(
        fn=handle_submit_turn,
        inputs=[student_selector, student_input, topic_dropdown, style_selector],
        outputs=[student_banner_html, chatbot, inspector_html, student_input, hitl_queue_md, hitl_item_dropdown],
    )
    reexplain_btn.click(
        fn=handle_reexplain,
        inputs=[student_selector, topic_dropdown, style_selector],
        outputs=[student_banner_html, chatbot, inspector_html],
    )
    compare_styles_btn.click(
        fn=handle_compare_all_styles,
        inputs=[student_selector, topic_dropdown],
        outputs=[compare_styles_md, compare_accordion],
    )

    btn_correct.click(fn=lambda t: load_scenario("correct", t), inputs=[topic_dropdown], outputs=[student_input])
    btn_partial.click(fn=lambda t: load_scenario("partial", t), inputs=[topic_dropdown], outputs=[student_input])
    btn_wrong.click(fn=lambda t: load_scenario("wrong", t), inputs=[topic_dropdown], outputs=[student_input])
    btn_confused.click(fn=lambda t: load_scenario("confused", t), inputs=[topic_dropdown], outputs=[student_input])

    goal_topic.input(
        fn=lambda t: SUBJECT_TOPIC_MAP.get(t, "Computer Science"),
        inputs=[goal_topic],
        outputs=[goal_subject],
    )
    save_goal_btn.click(
        fn=handle_save_goal,
        inputs=[student_selector, goal_subject, goal_topic, goal_specific, goal_measurable, goal_target_pct, goal_hours, goal_date, goal_relevant],
        outputs=[student_banner_html, goal_validation_md, plan_md, curriculum_map_md, hitl_queue_md, hitl_item_dropdown],
    )
    recalc_btn.click(
        fn=handle_recalc_plan,
        inputs=[student_selector, goal_hours, goal_date],
        outputs=[student_banner_html, goal_validation_md, plan_md, hitl_queue_md, hitl_item_dropdown],
    )

    gen_assess_btn.click(
        fn=handle_generate_assessment,
        inputs=[student_selector, assess_topic],
        outputs=[assessment_questions_state, questions_md, ans1, ans2, ans3],
    )
    submit_assess_btn.click(
        fn=handle_submit_assessment,
        inputs=[student_selector, assess_topic, assessment_questions_state, ans1, ans2, ans3],
        outputs=[student_banner_html, assess_result_md, remediation_md, hitl_queue_md, hitl_item_dropdown],
    )

    refresh_hitl_btn.click(
        fn=handle_refresh_hitl,
        inputs=[student_selector],
        outputs=[hitl_queue_md, hitl_item_dropdown],
    )
    approve_hitl_btn.click(
        fn=lambda sid, iid, c: handle_resolve_hitl(sid, iid, "APPROVED", c),
        inputs=[student_selector, hitl_item_dropdown, teacher_comment_box],
        outputs=[student_banner_html, hitl_queue_md, hitl_item_dropdown, plan_md, hitl_status_md],
    )
    intervene_hitl_btn.click(
        fn=lambda sid, iid, c: handle_resolve_hitl(sid, iid, "INTERVENED", c),
        inputs=[student_selector, hitl_item_dropdown, teacher_comment_box],
        outputs=[student_banner_html, hitl_queue_md, hitl_item_dropdown, plan_md, hitl_status_md],
    )
    reject_hitl_btn.click(
        fn=lambda sid, iid, c: handle_resolve_hitl(sid, iid, "REJECTED", c),
        inputs=[student_selector, hitl_item_dropdown, teacher_comment_box],
        outputs=[student_banner_html, hitl_queue_md, hitl_item_dropdown, plan_md, hitl_status_md],
    )


app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7861))
    uvicorn.run("app:app", host="0.0.0.0", port=port, proxy_headers=True, forwarded_allow_ips="*")

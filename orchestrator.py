"""
LangGraph Agentic AI Orchestrator.
Connects the active student profile across:
  Context Loader -> Goal Planner -> Curriculum RAG -> Teaching Agent ->
  Assessment Evaluator -> Progress Updater -> HITL Teacher Gate.
"""

from datetime import date, datetime, timedelta, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from curriculum_rag import PREDEFINED_TOPICS, retrieve_curriculum_context
from database import (
    create_hitl_item,
    get_active_goal,
    get_latest_learning_plan,
    get_student,
    list_hitl_items,
    record_assessment,
    save_learning_plan,
    save_smart_goal,
    update_goal_schedule_params,
    update_student_fields,
)
from planner import generate_learning_plan, validate_smart_goal
from teacher_engine import (
    ResponseState,
    analyze_custom_topic_and_roadmap,
    evaluate_and_respond,
    evaluate_assessment_submission,
)


class OrchestrationState(TypedDict, total=False):
    mode: str  # "teach", "plan", "assess"
    student_id: str
    topic: str
    teaching_style: str
    student_input: str
    use_embeddings: bool

    # Loaded context
    student: dict[str, Any]
    goal: dict[str, Any] | None
    plan_record: dict[str, Any] | None
    teacher_directive: str

    # RAG
    rag_result: dict[str, Any]

    # Teach outputs
    teaching_eval: dict[str, Any]
    updated_mastery: int

    # Plan outputs
    goal_input: dict[str, Any]
    goal_validation: dict[str, Any]
    recalc_params: dict[str, Any]

    # Assessment outputs
    questions: list[dict[str, Any]]
    answers: list[str]
    assessment_eval: dict[str, Any]
    assessment_record: dict[str, Any]
    remediation_eval: dict[str, Any]

    # Custom topic setup
    proficiency: str
    custom_roadmap: dict[str, Any] | None

    # HITL
    hitl_triggered: bool
    hitl_item: dict[str, Any] | None

    # Traceability
    trace: list[str]


def _append_trace(state: OrchestrationState, entry: str) -> list[str]:
    return list(state.get("trace", [])) + [entry]


def context_loader_node(state: OrchestrationState) -> dict[str, Any]:
    student_id = state["student_id"]
    student = get_student(student_id)
    goal = get_active_goal(student_id)
    plan_record = get_latest_learning_plan(student_id)

    # Check if teacher recently left an intervention comment for this student
    resolved_interventions = [
        item for item in list_hitl_items(student_id=student_id)
        if item["status"] in ("INTERVENED", "APPROVED") and item.get("teacher_comment")
    ]
    directive = resolved_interventions[0]["teacher_comment"] if resolved_interventions else ""

    topic = state.get("topic") or student.get("active_topic") or (goal["topic"] if goal else "Recursion in Programming")
    style = state.get("teaching_style") or student.get("teaching_preference", "Analogy")

    trace = _append_trace(
        state,
        f"[ContextLoader] Loaded isolated profile for '{student['name']}' ({student['proficiency']}, pref={style}, gaps={len(student.get('identified_gaps', []))})",
    )
    return {
        "student": student,
        "goal": goal,
        "plan_record": plan_record,
        "teacher_directive": directive,
        "topic": topic,
        "teaching_style": style,
        "trace": trace,
    }


def curriculum_rag_node(state: OrchestrationState) -> dict[str, Any]:
    student = state["student"]
    goal = state.get("goal")
    topic = state["topic"]
    goal_text = goal["specific_objective"] if goal else f"Master {topic}"
    gaps = student.get("identified_gaps", [])
    use_emb = state.get("use_embeddings", True)

    rag_result = retrieve_curriculum_context(
        topic=topic,
        goal_text=goal_text,
        knowledge_gaps=gaps,
        proficiency=student.get("proficiency", "Beginner"),
        top_k=3,
        use_embeddings=use_emb,
    )
    chunk_ids = [c["chunk_id"] for c in rag_result["chunks"]]
    rag_status = f"Retrieved={chunk_ids}" if rag_result.get("rag_available") else "RAG_FALLBACK (no local catalog match)"
    trace = _append_trace(
        state,
        f"[CurriculumRAG] Mode={rag_result['retrieval_mode']} | Subject={rag_result['mapped_subject']} | {rag_status}",
    )
    return {"rag_result": rag_result, "trace": trace}


def _merge_unique(existing: list[str], additions: list[str], limit: int = 6) -> list[str]:
    merged = list(existing)
    for item in additions:
        cleaned = (item or "").strip()
        if cleaned and cleaned not in merged:
            merged.append(cleaned)
    return merged[-limit:]


def teaching_agent_node(state: OrchestrationState) -> dict[str, Any]:
    student = state["student"]
    goal = state.get("goal")
    topic = state["topic"]
    style = state["teaching_style"]
    rag_result = state["rag_result"]
    rag_chunks = rag_result["chunks"]
    fallback_notice = rag_result.get("fallback_notice", "")
    custom_roadmap = student.get("topic_roadmaps", {}).get(topic)
    student_input = state["student_input"]
    history = student.get("chat_history", [])

    evaluation = evaluate_and_respond(
        topic=topic,
        conversation_history=history,
        student_input=student_input,
        teaching_style=style,
        student=student,
        goal=goal,
        rag_chunks=rag_chunks,
        teacher_directive=state.get("teacher_directive", ""),
        fallback_notice=fallback_notice,
        custom_roadmap=custom_roadmap,
    )

    # Update isolated student progress & chat history
    topic_mastery = dict(student.get("topic_mastery", {}))
    default_base = {"Beginner": 25, "Intermediate": 45, "Advanced": 70}.get(student.get("proficiency", "Beginner"), 30)
    current_topic_score = int(topic_mastery.get(topic, default_base))
    delta_map = {
        ResponseState.CORRECT: 12,
        ResponseState.PARTIALLY_CORRECT: 6,
        ResponseState.WRONG: -4,
        ResponseState.CONFUSED: 0,
    }
    new_topic_score = max(10, min(100, current_topic_score + delta_map.get(evaluation.state, 0)))
    topic_mastery[topic] = new_topic_score
    new_overall = int(round(sum(topic_mastery.values()) / max(1, len(topic_mastery))))

    existing_gaps = list(student.get("identified_gaps", []))
    updated_gaps = _merge_unique(existing_gaps, evaluation.new_knowledge_gaps, limit=6)
    updated_strengths = _merge_unique(student.get("strengths", []), evaluation.strengths_detected, limit=6)
    updated_weaknesses = _merge_unique(student.get("weaknesses", []), evaluation.weaknesses_detected, limit=6)
    updated_recs = _merge_unique(
        student.get("recommendations", []),
        [evaluation.updated_recommendation] if evaluation.updated_recommendation else [],
        limit=5,
    )

    updated_history = list(history) + [
        {"role": "user", "content": student_input},
        {"role": "assistant", "content": evaluation.teacher_response},
    ]

    feedback_list = list(student.get("recent_feedback", []))
    feedback_list.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "focus": f"{topic} ({evaluation.state.value})",
        "trend": evaluation.understanding_trend,
        "summary": evaluation.learning_focused_feedback,
    })

    custom_topics = list(student.get("custom_topics", []))
    if topic not in PREDEFINED_TOPICS and topic not in custom_topics:
        custom_topics.append(topic)

    updated_student = update_student_fields(
        student["id"],
        teaching_preference=style,
        active_topic=topic,
        custom_topics=custom_topics,
        topic_mastery=topic_mastery,
        overall_mastery=new_overall,
        strengths=updated_strengths,
        weaknesses=updated_weaknesses,
        identified_gaps=updated_gaps,
        recommendations=updated_recs,
        chat_history=updated_history[-30:],
        recent_feedback=feedback_list[-10:],
    )

    trace = _append_trace(
        state,
        f"[TeachingAgent] State={evaluation.state.value} | Style={style} | TopicMastery: {current_topic_score}%->{new_topic_score}%",
    )
    return {
        "student": updated_student,
        "teaching_eval": evaluation.model_dump(),
        "updated_mastery": new_topic_score,
        "trace": trace,
    }


def goal_planner_node(state: OrchestrationState) -> dict[str, Any]:
    student = state["student"]
    goal_input = state.get("goal_input")
    recalc_params = state.get("recalc_params")

    if recalc_params:
        # Recalculate existing goal when target date or available hours change
        goal = state.get("goal")
        if not goal:
            raise ValueError(f"No active goal found for student '{student['id']}' to recalculate.")

        new_date = recalc_params.get("target_date") or goal["target_date"]
        new_hours = float(
            recalc_params["available_hours_per_week"]
            if recalc_params.get("available_hours_per_week") is not None
            else goal["available_hours_per_week"]
        )
        validation = validate_smart_goal(
            subject=goal["subject"],
            topic=goal["topic"],
            specific_objective=goal["specific_objective"],
            measurable_metric=goal["measurable_metric"],
            target_mastery_pct=goal["target_mastery_pct"],
            target_date_str=new_date,
            available_hours_per_week=new_hours,
            relevant_context=goal["relevant_context"],
        )
        if not validation["valid"]:
            return {
                "goal_validation": validation,
                "trace": _append_trace(state, f"[GoalPlanner] Recalculation validation failed: {validation['errors']}"),
            }

        goal = update_goal_schedule_params(
            goal["id"],
            target_date=new_date,
            available_hours_per_week=new_hours,
        )
        update_student_fields(student["id"], available_hours_per_week=new_hours)
        student = get_student(student["id"])
    else:
        # Create new SMART goal
        assert goal_input is not None
        validation = validate_smart_goal(
            subject=goal_input["subject"],
            topic=goal_input["topic"],
            specific_objective=goal_input["specific_objective"],
            measurable_metric=goal_input["measurable_metric"],
            target_mastery_pct=int(goal_input["target_mastery_pct"]),
            target_date_str=goal_input["target_date"],
            available_hours_per_week=float(goal_input["available_hours_per_week"]),
            relevant_context=goal_input.get("relevant_context", ""),
        )
        if not validation["valid"]:
            return {
                "goal_validation": validation,
                "trace": _append_trace(state, f"[GoalPlanner] SMART goal validation failed: {validation['errors']}"),
            }

        goal_data = {
            **goal_input,
            "achievable_scope": goal_input.get(
                "achievable_scope",
                f"{goal_input['available_hours_per_week']} hrs/week study budget",
            ),
            "relevant_context": goal_input.get(
                "relevant_context",
                f"Mapped to {goal_input['subject']} curriculum objectives",
            ),
            "status": "ACTIVE",
        }
        goal = save_smart_goal(student["id"], goal_data)
        update_student_fields(
            student["id"],
            available_hours_per_week=float(goal_input["available_hours_per_week"]),
            active_topic=goal_input["topic"],
        )
        student = get_student(student["id"])

    plan_dict = generate_learning_plan(student, goal)
    plan_record = save_learning_plan(
        student_id=student["id"],
        goal_id=goal["id"],
        plan_dict=plan_dict,
        status="PENDING_APPROVAL",
    )

    trace = _append_trace(
        state,
        f"[GoalPlanner] Plan generated for {student['name']}: {plan_dict['days_remaining']} days, {plan_dict['daily_study_hours']} hrs/day, pacing={plan_dict['pacing_status']}",
    )
    return {
        "student": student,
        "goal": goal,
        "topic": goal["topic"],
        "goal_validation": validation,
        "plan_record": plan_record,
        "trace": trace,
    }


def assessment_and_gap_node(state: OrchestrationState) -> dict[str, Any]:
    student = state["student"]
    goal = state.get("goal")
    topic = state["topic"]
    rag_result = state["rag_result"]
    rag_chunks = rag_result["chunks"]
    fallback_notice = rag_result.get("fallback_notice", "")
    custom_roadmap = student.get("topic_roadmaps", {}).get(topic)
    questions = state["questions"]
    answers = state["answers"]

    eval_result = evaluate_assessment_submission(
        topic=topic,
        questions=questions,
        answers=answers,
        student=student,
        goal=goal,
        rag_chunks=rag_chunks,
        fallback_notice=fallback_notice,
        custom_roadmap=custom_roadmap,
    )

    threshold = int(goal["target_mastery_pct"]) if goal else 80
    passed = eval_result.score_pct >= threshold

    # Update ONLY the active student's progress, strengths, weaknesses, gaps & recommendations
    topic_mastery = dict(student.get("topic_mastery", {}))
    topic_mastery[topic] = eval_result.score_pct
    new_overall = int(round(sum(topic_mastery.values()) / max(1, len(topic_mastery))))

    if passed and not eval_result.knowledge_gaps:
        new_gaps = []
    else:
        new_gaps = eval_result.knowledge_gaps[:6]

    updated_strengths = _merge_unique(student.get("strengths", []), eval_result.strengths_observed, limit=6)
    updated_weaknesses = _merge_unique(student.get("weaknesses", []), eval_result.knowledge_gaps, limit=6)
    updated_recs = _merge_unique(
        student.get("recommendations", []),
        [eval_result.updated_recommendation] if eval_result.updated_recommendation else [],
        limit=5,
    )

    feedback_list = list(student.get("recent_feedback", []))
    feedback_list.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "focus": f"Assessment: {topic} ({eval_result.score_pct}% vs {threshold}% target)",
        "trend": eval_result.understanding_trend,
        "summary": eval_result.learning_focused_feedback,
    })

    updated_student = update_student_fields(
        student["id"],
        topic_mastery=topic_mastery,
        overall_mastery=new_overall,
        strengths=updated_strengths,
        weaknesses=updated_weaknesses,
        identified_gaps=new_gaps,
        recommendations=updated_recs,
        recent_feedback=feedback_list[-10:],
    )

    assessment_rec = record_assessment(
        student_id=student["id"],
        goal_id=goal["id"] if goal else None,
        topic=topic,
        score_pct=eval_result.score_pct,
        mastery_threshold=threshold,
        passed=passed,
        knowledge_gaps=eval_result.knowledge_gaps,
        feedback=eval_result.learning_focused_feedback,
        requires_hitl_review=eval_result.requires_teacher_intervention,
    )

    # Pass identified knowledge gaps directly into RAG + Adaptive Teaching Agent
    gap_rag = retrieve_curriculum_context(
        topic=topic,
        goal_text=goal["specific_objective"] if goal else topic,
        knowledge_gaps=eval_result.knowledge_gaps,
        proficiency=updated_student["proficiency"],
        top_k=3,
        use_embeddings=state.get("use_embeddings", True),
    )

    remediation_prompt = (
        f"I just completed the assessment on '{topic}' and scored {eval_result.score_pct}% "
        f"(goal threshold: {threshold}%). My identified gaps are: "
        f"{'; '.join(eval_result.knowledge_gaps) if eval_result.knowledge_gaps else 'polishing edge cases'}. "
        f"Please give me targeted adaptive teaching to fix these gaps."
    )
    remediation = evaluate_and_respond(
        topic=topic,
        conversation_history=updated_student.get("chat_history", []),
        student_input=remediation_prompt,
        teaching_style=updated_student["teaching_preference"],
        student=updated_student,
        goal=goal,
        rag_chunks=gap_rag["chunks"],
        teacher_directive=state.get("teacher_directive", ""),
        fallback_notice=gap_rag.get("fallback_notice", ""),
        custom_roadmap=custom_roadmap,
    )

    trace = _append_trace(
        state,
        f"[AssessmentEvaluator] Score={eval_result.score_pct}% (Target={threshold}%) | Gaps={len(eval_result.knowledge_gaps)} -> [AdaptiveTeaching] remediated in '{updated_student['teaching_preference']}' style",
    )
    return {
        "student": updated_student,
        "rag_result": gap_rag,
        "assessment_eval": eval_result.model_dump(),
        "assessment_record": assessment_rec,
        "remediation_eval": remediation.model_dump(),
        "trace": trace,
    }


def custom_topic_node(state: OrchestrationState) -> dict[str, Any]:
    """
    Handles any custom topic selected/entered by the student:
    identifies subtopics, builds a proficiency-calibrated roadmap, uses RAG where available
    (or honest fallback), generates a personalized SMART goal & learning plan,
    and saves everything to the student's isolated profile.
    """
    student = state["student"]
    proficiency = state.get("proficiency") or student["proficiency"]
    style = state.get("teaching_style") or student["teaching_preference"]
    topic = state["topic"].strip()

    if proficiency != student["proficiency"] or style != student["teaching_preference"]:
        student = update_student_fields(
            student["id"],
            proficiency=proficiency,
            teaching_preference=style,
        )

    rag_result = state["rag_result"]
    roadmap_obj = analyze_custom_topic_and_roadmap(topic=topic, student=student, rag_result=rag_result)
    roadmap_dict = roadmap_obj.model_dump()
    roadmap_dict["rag_available"] = rag_result.get("rag_available", False)
    roadmap_dict["fallback_notice"] = rag_result.get("fallback_notice", "")

    # Save custom topic, roadmap, initial topic mastery & initial explanation in student profile
    custom_topics = list(student.get("custom_topics", []))
    norm_topic = roadmap_dict["normalized_topic"] or topic
    if norm_topic not in PREDEFINED_TOPICS and norm_topic not in custom_topics:
        custom_topics.append(norm_topic)

    roadmaps = dict(student.get("topic_roadmaps", {}))
    roadmaps[norm_topic] = roadmap_dict

    topic_mastery = dict(student.get("topic_mastery", {}))
    if norm_topic not in topic_mastery:
        topic_mastery[norm_topic] = {"Beginner": 20, "Intermediate": 45, "Advanced": 70}.get(proficiency, 25)
    new_overall = int(round(sum(topic_mastery.values()) / max(1, len(topic_mastery))))

    recs = _merge_unique(
        student.get("recommendations", []),
        [f"Follow {norm_topic} roadmap starting with: {roadmap_dict['subtopics'][0]}" if roadmap_dict.get("subtopics") else f"Explore {norm_topic}"],
        limit=5,
    )

    cleaned_gaps = [
        g for g in student.get("identified_gaps", [])
        if not str(g).startswith("Baseline assessment pending for ")
    ]
    if not cleaned_gaps:
        cleaned_gaps = [f"Baseline assessment pending for {norm_topic}"]

    rag_badge = (
        f"Grounded in {len(rag_result['chunks'])} Curriculum RAG document(s)."
        if rag_result.get("rag_available")
        else f"Note: {rag_result.get('fallback_notice')}"
    )
    opening_msg = (
        f"🧭 **Custom Topic Activated: {norm_topic}** *({roadmap_dict['subject_domain']} | {proficiency} | {style})*\n"
        f"*{rag_badge}*\n\n"
        f"{roadmap_dict['initial_explanation']}"
    )
    chat_history = list(student.get("chat_history", [])) + [{"role": "assistant", "content": opening_msg}]

    updated_student = update_student_fields(
        student["id"],
        active_topic=norm_topic,
        custom_topics=custom_topics,
        topic_roadmaps=roadmaps,
        topic_mastery=topic_mastery,
        overall_mastery=new_overall,
        identified_gaps=cleaned_gaps,
        recommendations=recs,
        chat_history=chat_history[-30:],
    )

    # Create personalized SMART goal & learning plan for this custom topic
    target_date = (date.today() + timedelta(days=14)).isoformat()
    goal = save_smart_goal(
        updated_student["id"],
        {
            "subject": roadmap_dict["subject_domain"],
            "topic": norm_topic,
            "specific_objective": roadmap_dict["recommended_smart_objective"],
            "measurable_metric": roadmap_dict["recommended_measurable_metric"],
            "target_mastery_pct": int(roadmap_dict["recommended_target_pct"]),
            "achievable_scope": f"{updated_student['available_hours_per_week']} hrs/week calibrated for {proficiency} level",
            "relevant_context": f"Custom learner-selected roadmap covering {len(roadmap_dict['subtopics'])} subtopics.",
            "target_date": target_date,
            "available_hours_per_week": updated_student["available_hours_per_week"],
            "status": "ACTIVE",
        },
    )
    plan_dict = generate_learning_plan(updated_student, goal)
    plan_record = save_learning_plan(
        student_id=updated_student["id"],
        goal_id=goal["id"],
        plan_dict=plan_dict,
        status="PENDING_APPROVAL",
    )

    trace = _append_trace(
        state,
        f"[CustomTopicAgent] Topic='{norm_topic}' ({proficiency}) | Subtopics={len(roadmap_dict['subtopics'])} | RAG={rag_result.get('rag_available')} | Plan & SMART Goal saved",
    )
    return {
        "student": updated_student,
        "topic": norm_topic,
        "goal": goal,
        "plan_record": plan_record,
        "custom_roadmap": roadmap_dict,
        "trace": trace,
    }


def hitl_gate_node(state: OrchestrationState) -> dict[str, Any]:
    mode = state["mode"]
    student = state["student"]

    if mode in ("plan", "custom_topic"):
        if mode == "plan" and not state.get("goal_validation", {}).get("valid", False):
            return {"hitl_triggered": False, "hitl_item": None}

        plan = state["plan_record"]["plan"]
        if mode == "custom_topic":
            action_type = "PLAN_APPROVAL"
            title = f"Approve Custom Topic Plan: {student['name']} ({plan['topic']})"
        else:
            action_type = "GOAL_RECALCULATION_REVIEW" if state.get("recalc_params") else "PLAN_APPROVAL"
            title = (
                f"Review Recalculated Plan: {student['name']} ({plan['topic']})"
                if state.get("recalc_params")
                else f"Approve New Learning Plan: {student['name']} ({plan['topic']})"
            )
        details = (
            f"Target: {plan['target_mastery_pct']}% by {plan['target_date']} | "
            f"Budget: {plan['available_hours_per_week']} hrs/wk ({plan['daily_study_hours']} hrs/day) | "
            f"Pacing: {plan['pacing_status']}"
        )
        item = create_hitl_item(
            student_id=student["id"],
            action_type=action_type,
            title=title,
            details=details,
            payload={"goal_id": plan["goal_id"], "pacing_status": plan["pacing_status"]},
        )
        trace = _append_trace(state, f"[HITLGate] Created '{action_type}' item #{item['id']} awaiting teacher approval.")
        return {"hitl_triggered": True, "hitl_item": item, "trace": trace}

    if mode == "assess":
        a_eval = state["assessment_eval"]
        if a_eval.get("requires_teacher_intervention"):
            item = create_hitl_item(
                student_id=student["id"],
                action_type="LOW_MASTERY_INTERVENTION",
                title=f"Teacher Intervention Needed: {student['name']} scored {a_eval['score_pct']}%",
                details=(
                    f"Reason: {a_eval.get('intervention_reason', 'Below mastery threshold')} | "
                    f"Gaps: {', '.join(a_eval.get('knowledge_gaps', []))}"
                ),
                payload={"score_pct": a_eval["score_pct"], "gaps": a_eval.get("knowledge_gaps", [])},
            )
            trace = _append_trace(state, f"[HITLGate] Triggered LOW_MASTERY_INTERVENTION #{item['id']} for teacher review.")
            return {"hitl_triggered": True, "hitl_item": item, "trace": trace}

    if mode == "teach":
        t_eval = state.get("teaching_eval", {})
        mastery = state.get("updated_mastery", 50)
        if t_eval.get("state") in ("WRONG", "CONFUSED") and mastery <= 30:
            item = create_hitl_item(
                student_id=student["id"],
                action_type="LOW_MASTERY_INTERVENTION",
                title=f"Tutoring Struggle Alert: {student['name']} ({state['topic']})",
                details=f"State: {t_eval.get('state')} at {mastery}% mastery. Gap: {t_eval.get('identified_gap')}",
                payload={"topic": state["topic"], "mastery": mastery},
            )
            trace = _append_trace(state, f"[HITLGate] Flagged tutoring struggle #{item['id']} for optional teacher intervention.")
            return {"hitl_triggered": True, "hitl_item": item, "trace": trace}

    trace = _append_trace(state, "[HITLGate] No teacher intervention required; workflow complete.")
    return {"hitl_triggered": False, "hitl_item": None, "trace": trace}


def _route_after_rag(state: OrchestrationState) -> str:
    mode = state["mode"]
    if mode == "teach":
        return "teaching_agent"
    if mode == "assess":
        return "assessment_and_gap"
    if mode == "custom_topic":
        return "custom_topic"
    return "hitl_gate"


def _route_after_context(state: OrchestrationState) -> str:
    if state["mode"] == "plan":
        return "goal_planner"
    return "curriculum_rag"


def _route_after_planner(state: OrchestrationState) -> str:
    if not state.get("goal_validation", {}).get("valid", False):
        return END
    return "curriculum_rag"


def build_orchestration_graph():
    graph = StateGraph(OrchestrationState)
    graph.add_node("context_loader", context_loader_node)
    graph.add_node("goal_planner", goal_planner_node)
    graph.add_node("curriculum_rag", curriculum_rag_node)
    graph.add_node("teaching_agent", teaching_agent_node)
    graph.add_node("assessment_and_gap", assessment_and_gap_node)
    graph.add_node("custom_topic", custom_topic_node)
    graph.add_node("hitl_gate", hitl_gate_node)

    graph.add_edge(START, "context_loader")
    graph.add_conditional_edges(
        "context_loader",
        _route_after_context,
        {"goal_planner": "goal_planner", "curriculum_rag": "curriculum_rag"},
    )
    graph.add_conditional_edges(
        "goal_planner",
        _route_after_planner,
        {"curriculum_rag": "curriculum_rag", END: END},
    )
    graph.add_conditional_edges(
        "curriculum_rag",
        _route_after_rag,
        {
            "teaching_agent": "teaching_agent",
            "assessment_and_gap": "assessment_and_gap",
            "custom_topic": "custom_topic",
            "hitl_gate": "hitl_gate",
        },
    )
    graph.add_edge("teaching_agent", "hitl_gate")
    graph.add_edge("assessment_and_gap", "hitl_gate")
    graph.add_edge("custom_topic", "hitl_gate")
    graph.add_edge("hitl_gate", END)

    return graph.compile()


ORCHESTRATOR = build_orchestration_graph()


def run_teaching_orchestration(
    student_id: str,
    topic: str,
    teaching_style: str,
    student_input: str,
    use_embeddings: bool = True,
) -> OrchestrationState:
    return ORCHESTRATOR.invoke({
        "mode": "teach",
        "student_id": student_id,
        "topic": topic,
        "teaching_style": teaching_style,
        "student_input": student_input,
        "use_embeddings": use_embeddings,
        "trace": [],
    })


def run_goal_planning_orchestration(
    student_id: str,
    goal_input: dict[str, Any] | None = None,
    recalc_params: dict[str, Any] | None = None,
    use_embeddings: bool = True,
) -> OrchestrationState:
    return ORCHESTRATOR.invoke({
        "mode": "plan",
        "student_id": student_id,
        "goal_input": goal_input,
        "recalc_params": recalc_params,
        "use_embeddings": use_embeddings,
        "trace": [],
    })


def run_assessment_orchestration(
    student_id: str,
    topic: str,
    questions: list[dict[str, Any]],
    answers: list[str],
    use_embeddings: bool = True,
) -> OrchestrationState:
    return ORCHESTRATOR.invoke({
        "mode": "assess",
        "student_id": student_id,
        "topic": topic,
        "questions": questions,
        "answers": answers,
        "use_embeddings": use_embeddings,
        "trace": [],
    })


def run_custom_topic_orchestration(
    student_id: str,
    custom_topic: str,
    proficiency: str | None = None,
    teaching_style: str | None = None,
    use_embeddings: bool = True,
) -> OrchestrationState:
    return ORCHESTRATOR.invoke({
        "mode": "custom_topic",
        "student_id": student_id,
        "topic": custom_topic,
        "proficiency": proficiency or "",
        "teaching_style": teaching_style or "",
        "use_embeddings": use_embeddings,
        "trace": [],
    })

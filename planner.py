"""
SMART Goal Validation & Personalized Learning Plan Generator.
Validates S-M-A-R-T criteria, maps goals to curriculum objectives, and
dynamically recalculates daily/weekly schedules when target dates or
available study hours change.
"""

import math
from datetime import date, datetime, timezone
from typing import Any

from curriculum_rag import SUBJECT_TOPIC_MAP, get_curriculum_map


def validate_smart_goal(
    subject: str,
    topic: str,
    specific_objective: str,
    measurable_metric: str,
    target_mastery_pct: int,
    target_date_str: str,
    available_hours_per_week: float,
    relevant_context: str = "",
) -> dict[str, Any]:
    """Validate all 5 SMART criteria and return structured diagnostics."""
    errors: list[str] = []
    warnings: list[str] = []

    if not specific_objective or len(specific_objective.strip()) < 10:
        errors.append("Specific: Objective must be at least 10 characters describing what the student will master.")

    if not measurable_metric or len(measurable_metric.strip()) < 5:
        errors.append("Measurable: Provide a clear measurable metric (e.g., '>= 80% on mastery quiz').")
    if not (50 <= int(target_mastery_pct) <= 100):
        errors.append("Measurable: Target mastery percentage must be between 50% and 100%.")

    try:
        hours = float(available_hours_per_week)
        if hours <= 0 or hours > 60:
            errors.append("Achievable: Available study hours per week must be between 0.5 and 60.")
    except (TypeError, ValueError):
        errors.append("Achievable: Available study hours per week must be a valid number.")
        hours = 0.0

    if not subject.strip() or not topic.strip():
        errors.append("Relevant: Goal must map to a curriculum subject and topic.")

    days_remaining = 0
    try:
        parsed_date = date.fromisoformat(target_date_str.strip())
        days_remaining = (parsed_date - date.today()).days
        if days_remaining < 1:
            errors.append("Time-bound: Target date must be at least 1 day in the future (YYYY-MM-DD).")
    except ValueError:
        errors.append("Time-bound: Target date must use valid ISO format YYYY-MM-DD.")

    if not errors and hours > 0 and days_remaining > 0:
        total_hours = (days_remaining / 7.0) * hours
        if total_hours < 2.0:
            warnings.append(
                f"Tight timeline: only {total_hours:.1f} total study hours available before {target_date_str}."
            )
        if hours / 7.0 > 3.0:
            warnings.append(
                f"High daily load ({hours / 7.0:.1f} hrs/day). Teacher approval recommended to avoid burnout."
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "days_remaining": max(0, days_remaining),
        "checks": {
            "S_specific": len(specific_objective.strip()) >= 10,
            "M_measurable": 50 <= int(target_mastery_pct) <= 100 and len(measurable_metric.strip()) >= 5,
            "A_achievable": 0 < hours <= 60,
            "R_relevant": bool(subject.strip() and topic.strip()),
            "T_time_bound": days_remaining >= 1,
        },
    }


def generate_learning_plan(
    student: dict[str, Any],
    goal: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate or recalculate a personalized daily/weekly learning plan based on:
    - Student proficiency, weaknesses, identified gaps, and current mastery
    - SMART goal target_date, target_mastery_pct, and available_hours_per_week
    - Mapped curriculum subjects, units, and learning objectives
    """
    target_date_str = goal["target_date"]
    hours_per_week = float(goal["available_hours_per_week"])
    parsed_date = date.fromisoformat(target_date_str)
    days_remaining = max(1, (parsed_date - date.today()).days)
    num_weeks = max(1, math.ceil(days_remaining / 7))

    total_hours = round((days_remaining / 7.0) * hours_per_week, 1)
    daily_hours = round(total_hours / days_remaining, 2)
    sessions_per_week = 3 if hours_per_week < 5 else (5 if hours_per_week <= 10 else 6)
    hours_per_session = round(hours_per_week / sessions_per_week, 2)

    topic = goal["topic"]
    custom_roadmap = student.get("topic_roadmaps", {}).get(topic)
    subject = goal.get("subject") or SUBJECT_TOPIC_MAP.get(
        topic,
        custom_roadmap.get("subject_domain", "Personalized Study") if custom_roadmap else "Personalized Study",
    )
    current_mastery = int(student.get("topic_mastery", {}).get(topic, student.get("overall_mastery", 30)))
    target_mastery = int(goal["target_mastery_pct"])
    mastery_gap = max(0, target_mastery - current_mastery)

    # Determine pacing & HITL review trigger
    intensive_flag = daily_hours > 2.5 or (days_remaining <= 4 and mastery_gap >= 30) or total_hours < 2.0
    if total_hours < 2.0:
        pacing_status = "Compressed (Low Total Hours — Teacher Review Suggested)"
    elif daily_hours > 2.5:
        pacing_status = "Intensive (High Daily Load — Teacher Review Required)"
    elif mastery_gap >= 35:
        pacing_status = "Structured Stretch"
    else:
        pacing_status = "Balanced & Sustainable"

    curriculum_map = get_curriculum_map(subject=subject, topic=topic, custom_roadmap=custom_roadmap)
    objectives = []
    for unit in curriculum_map["mapped_units"]:
        for obj in unit["objectives"]:
            objectives.append({
                "unit": unit["unit"],
                **obj,
            })

    # Proficiency-aware focus adjustment
    proficiency = student.get("proficiency", "Beginner")
    pref_style = student.get("teaching_preference", "Analogy")
    gaps = student.get("identified_gaps", [])
    weaknesses = student.get("weaknesses", [])

    if proficiency == "Beginner":
        phase_labels = ["Foundational Concepts & Intuition", "Guided Practice & Error Checking", "Mastery Consolidation"]
    elif proficiency == "Intermediate":
        phase_labels = ["Gap Bridging & Core Mechanics", "Applied Multi-Step Scenarios", "Threshold Assessment Prep"]
    else:
        phase_labels = ["Targeted Gap Remediation", "Complex Edge-Case Drills", "Mastery Verification"]

    weekly_schedule = []
    for w in range(1, num_weeks + 1):
        week_days = 7 if w < num_weeks else max(1, days_remaining - 7 * (num_weeks - 1))
        week_hours = round((week_days / 7.0) * hours_per_week, 1)
        phase_idx = min(len(phase_labels) - 1, int(((w - 1) / num_weeks) * len(phase_labels)))
        obj_item = objectives[(w - 1) % len(objectives)] if objectives else {
            "unit": topic,
            "learning_objective": goal["specific_objective"],
            "difficulty": proficiency,
        }

        focus_gap = gaps[(w - 1) % len(gaps)] if gaps else (weaknesses[0] if weaknesses else "Core conceptual fluency")

        # Daily breakdown for the week (first 3-5 study days)
        active_days = min(week_days, sessions_per_week)
        daily_tasks = []
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        for d in range(active_days):
            if d == 0:
                task = f"Study ({pref_style} mode): {obj_item['learning_objective']}"
            elif d == active_days - 1:
                task = f"Self-Check & Mastery Mini-Assessment (Target: {target_mastery}%)"
            else:
                task = f"Targeted Gap Practice: {focus_gap}"
            daily_tasks.append({
                "day": day_names[d % 7],
                "hours": hours_per_session,
                "activity": task,
            })

        weekly_schedule.append({
            "week": w,
            "days_in_week": week_days,
            "allocated_hours": week_hours,
            "phase": phase_labels[phase_idx],
            "curriculum_unit": obj_item["unit"],
            "learning_objective": obj_item["learning_objective"],
            "gap_focus": focus_gap,
            "daily_schedule": daily_tasks,
        })

    return {
        "student_id": student["id"],
        "student_name": student["name"],
        "proficiency": proficiency,
        "preferred_style": pref_style,
        "goal_id": goal["id"],
        "subject": subject,
        "topic": topic,
        "target_date": target_date_str,
        "days_remaining": days_remaining,
        "num_weeks": num_weeks,
        "available_hours_per_week": hours_per_week,
        "total_study_hours": total_hours,
        "daily_study_hours": daily_hours,
        "sessions_per_week": sessions_per_week,
        "hours_per_session": hours_per_session,
        "current_mastery_pct": current_mastery,
        "target_mastery_pct": target_mastery,
        "mastery_gap_pct": mastery_gap,
        "pacing_status": pacing_status,
        "requires_hitl_approval": intensive_flag,
        "curriculum_units": curriculum_map["mapped_units"],
        "weekly_schedule": weekly_schedule,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def format_learning_plan_markdown(plan_record: dict[str, Any]) -> str:
    """Format a saved learning plan record into clean Markdown for the UI."""
    plan = plan_record.get("plan", plan_record)
    status = plan_record.get("status", "PENDING_APPROVAL")
    notes = plan_record.get("teacher_notes", "")

    lines = [
        f"### 📅 Personalized Learning Plan — {plan['student_name']} ({plan['proficiency']})",
        f"- **Plan Status:** `{status}`" + (f" *(Teacher Note: {notes})*" if notes else ""),
        f"- **Subject & Topic:** {plan['subject']} ➔ {plan['topic']}",
        f"- **Target Date:** `{plan['target_date']}` (**{plan['days_remaining']} days remaining**, {plan['num_weeks']} week(s))",
        f"- **Weekly Study Budget:** `{plan['available_hours_per_week']} hrs/week` (**{plan['total_study_hours']} total hrs** | ~**{plan['daily_study_hours']} hrs/day** across {plan['sessions_per_week']} sessions/week)",
        f"- **Mastery Trajectory:** Current `{plan['current_mastery_pct']}%` ➔ Target `{plan['target_mastery_pct']}%` (Gap: `{plan['mastery_gap_pct']}%`)",
        f"- **Pacing Assessment:** `{plan['pacing_status']}`",
        "",
        "#### Weekly & Daily Schedule",
    ]

    for wk in plan["weekly_schedule"]:
        lines.append(
            f"**Week {wk['week']} — {wk['phase']}** (`{wk['allocated_hours']} hrs` | Unit: *{wk['curriculum_unit']}*)"
        )
        lines.append(f"- **Objective:** {wk['learning_objective']}")
        lines.append(f"- **Gap Focus:** {wk['gap_focus']}")
        for d in wk["daily_schedule"]:
            lines.append(f"  - `{d['day']}` ({d['hours']}h): {d['activity']}")
        lines.append("")

    return "\n".join(lines)

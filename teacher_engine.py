"""
Core Adaptive Teaching, Multi-Style Generation & Assessment Engine.
Integrates student profile context, SMART goals, RAG-retrieved curriculum chunks,
5 distinct teaching styles, and learning-focused feedback (no gamification/points/streaks).
"""

import json
import os
import time
from enum import Enum
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return genai.Client(api_key=api_key)


def _get_model_name() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def _generate_with_retry(contents: str, config: dict[str, Any]):
    """Invoke Gemini with transient 503/429 retry and automatic fallback models."""
    client = _get_client()
    primary = _get_model_name()
    candidates = [primary, "gemini-3.6-flash", "gemini-2.5-flash-lite"]
    seen = []
    models_to_try = [m for m in candidates if not (m in seen or seen.append(m))]

    last_exc: Exception | None = None
    for model in models_to_try:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except (genai_errors.ServerError, genai_errors.ClientError) as exc:
                last_exc = exc
                msg = str(exc)
                if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
    if last_exc:
        raise last_exc
    raise RuntimeError("No Gemini models available.")


class ResponseState(str, Enum):
    CORRECT = "CORRECT"
    PARTIALLY_CORRECT = "PARTIALLY_CORRECT"
    WRONG = "WRONG"
    CONFUSED = "CONFUSED"


class TeachingStyle(str, Enum):
    ANALOGY = "Analogy"
    DIAGRAM = "Diagram / Visual"
    BULLETS = "Crisp Bullets"
    EXAMPLES = "Examples"
    PRACTICE_FIRST = "Practice-First"


ALL_TEACHING_STYLES = [
    TeachingStyle.ANALOGY.value,
    TeachingStyle.DIAGRAM.value,
    TeachingStyle.BULLETS.value,
    TeachingStyle.EXAMPLES.value,
    TeachingStyle.PRACTICE_FIRST.value,
]


class PedagogicalEvaluation(BaseModel):
    state: ResponseState = Field(
        description="Classification of student response: CORRECT, PARTIALLY_CORRECT, WRONG, or CONFUSED"
    )
    confidence: float = Field(
        description="Confidence in classification from 0.0 to 1.0"
    )
    what_student_grasped: str = Field(
        description="Specific concepts or reasoning the student demonstrated accurately"
    )
    identified_gap: str = Field(
        description="The specific misconception, missing condition, or confusion point"
    )
    new_knowledge_gaps: list[str] = Field(
        description="0 to 2 concise knowledge gap phrases to track in the student's profile"
    )
    strengths_detected: list[str] = Field(
        description="0 to 2 strengths observed in the student's response"
    )
    weaknesses_detected: list[str] = Field(
        description="0 to 2 weaknesses or areas needing reinforcement"
    )
    updated_recommendation: str = Field(
        description="Actionable next-step learning recommendation adapted to student performance"
    )
    strategy_name: str = Field(
        description="Pedagogical strategy selected based on student comprehension state"
    )
    active_teaching_style: str = Field(
        description="Teaching style enforced (Analogy, Diagram / Visual, Crisp Bullets, Examples, Practice-First)"
    )
    pedagogical_rationale: str = Field(
        description="Why this strategy, retrieved curriculum focus, and teaching style fit this student"
    )
    learning_focused_feedback: str = Field(
        description="Growth- and mastery-oriented feedback (no points, streaks, or badges) reflecting whether student improved or struggled"
    )
    understanding_trend: str = Field(
        description="One of: Improving, Consolidating, Struggling"
    )
    curriculum_grounded_note: str = Field(
        description="Which retrieved curriculum learning objective / concept was woven into the explanation"
    )
    teacher_response: str = Field(
        description="The adaptive explanation formatted strictly according to the student's selected teaching style"
    )
    suggested_quick_replies: list[str] = Field(
        description="3 realistic student replies for the next turn"
    )


class StyleComparisonOutput(BaseModel):
    analogy: str = Field(description="Analogy-based explanation using a vivid physical metaphor")
    diagram_visual: str = Field(description="Diagram-based explanation containing a fenced ```text ASCII flowchart/diagram")
    crisp_bullets: str = Field(description="Crisp-bullet explanation using concise markdown bullets and bold key terms")
    examples: str = Field(description="Example-based explanation with concrete input/output or code trace")
    practice_first: str = Field(description="Practice-first explanation starting with a hands-on challenge prompt before revealing hints")


class AssessmentQuestion(BaseModel):
    question_id: int
    learning_objective: str
    question_text: str
    rubric_key_points: list[str]


class AssessmentSet(BaseModel):
    topic: str
    questions: list[AssessmentQuestion]


class AssessmentEvaluationResult(BaseModel):
    score_pct: int = Field(description="Overall conceptual mastery score from 0 to 100")
    understanding_trend: str = Field(description="Improving, Consolidating, or Struggling")
    question_breakdown: list[str] = Field(description="Per-question diagnostic note on accuracy and reasoning")
    knowledge_gaps: list[str] = Field(description="Specific remaining knowledge gaps identified from wrong/incomplete answers")
    strengths_observed: list[str] = Field(description="Concepts the student demonstrated cleanly")
    learning_focused_feedback: str = Field(
        description="Constructive, mastery-centered feedback (no XP, points, or streaks) adapted to whether student met threshold or struggled"
    )
    requires_teacher_intervention: bool = Field(
        description="True if student scored well below threshold or shows fundamental conceptual struggle needing HITL review"
    )
    intervention_reason: str = Field(
        description="If requires_teacher_intervention is True, concise reason for the human teacher"
    )
    updated_recommendation: str = Field(
        description="Specific next-step learning recommendation based on this assessment outcome"
    )


class CustomTopicRoadmap(BaseModel):
    normalized_topic: str = Field(description="Clean, formal title of the custom topic")
    subject_domain: str = Field(description="Academic discipline/subject area, e.g. Machine Learning, Physics, Finance")
    proficiency: str = Field(description="Calibrated learning level: Beginner, Intermediate, or Advanced")
    core_summary: str = Field(description="2-3 sentence overview of why this topic matters and its core idea")
    subtopics: list[str] = Field(description="4 to 5 progressive subtopics ordered from fundamentals to mastery")
    learning_objectives: list[str] = Field(description="Measurable learning objective corresponding to each subtopic")
    practice_exercises: list[str] = Field(description="2 to 3 concrete hands-on exercises calibrated to the student's learning level")
    recommended_smart_objective: str = Field(description="Specific SMART goal objective tailored to this topic and level")
    recommended_measurable_metric: str = Field(description="Measurable assessment criterion for the SMART goal")
    recommended_target_pct: int = Field(description="Target mastery percentage (80 for Beginner, 85 for Intermediate, 90 for Advanced)")
    initial_explanation: str = Field(
        description="An engaging, level-appropriate initial explanation formatted strictly in the student's selected teaching style, ending with a diagnostic question"
    )


PEDAGOGICAL_STATE_RULES = """
DIAGNOSTIC ADAPTATION RULES (Based on student response):

1. IF state == "CORRECT":
   - Strategy: "Socratic Extension & Mastery Depth"
   - Instruction: Acknowledge accurate reasoning without gimmicky praise or points. Connect to the student's SMART goal and retrieved curriculum objective, then pose a higher-order edge-case question.

2. IF state == "PARTIALLY_CORRECT":
   - Strategy: "Targeted Scaffolding & Nuance Bridge"
   - Instruction: Validate what was accurate first. Isolate the missing condition or nuance from the retrieved curriculum material. Give a guided stepping-stone question rather than handing over the final answer.

3. IF state == "WRONG":
   - Strategy: "First-Principles Pivot & Redirection"
   - Instruction: Stay constructive and non-judgmental. Address the misconception directly using the retrieved curriculum principles, redirect intuition from first principles, and ask a grounded check-in question.

4. IF state == "CONFUSED":
   - Strategy: "De-escalation & Foundation Reset"
   - Instruction: Reassure warmly, remove unnecessary jargon, simplify down to a foundational building block from the curriculum, and ask an accessible micro-question.

LEARNING-FOCUSED FEEDBACK RULE:
- NEVER mention XP, game points, badges, streaks, or leaderboards.
- Frame all feedback around conceptual clarity, reasoning accuracy, progress toward the SMART goal's mastery criteria, and concrete next steps.
"""

TEACHING_STYLE_RULES = """
STRICT TEACHING STYLE FORMATTING RULES:
You MUST strictly match the selected style ("{style}") in `teacher_response`:

1. IF style == "Analogy":
   - Build the explanation around ONE vivid, relatable everyday physical metaphor (e.g., nesting boxes, opposing skateboards, kitchen assembly line, coffee shop pricing).
   - Explicitly map each part of the metaphor to the concept.

2. IF style == "Diagram / Visual":
   - You MUST include a clear, structured ASCII diagram or box flowchart inside a ```text ... ``` markdown block.
   - Annotate the arrows/steps visually and walk through the diagram step by step.

3. IF style == "Crisp Bullets":
   - Use ONLY short, punchy bullet points (`- **Keyword**: concise fact`) plus one crisp final check-in line.
   - Zero long paragraphs; maximize clarity per word.

4. IF style == "Examples":
   - Anchor the explanation in concrete, worked examples (such as a short code trace, numerical calculation, or real-world scenario with Step 1 -> Step 2 -> Output).
   - Show exact inputs, intermediate steps, and resulting outputs.

5. IF style == "Practice-First":
   - Open IMMEDIATELY with a short, hands-on mini-problem or prediction challenge (`### Your Challenge First:`) for the student to solve BEFORE reading the theory.
   - Follow with a brief `**Guided Hint**` and a compact `**Key Principle to Check Against**` drawn from the curriculum.
"""


def _format_rag_context(
    rag_chunks: list[dict[str, Any]] | None,
    fallback_notice: str = "",
    custom_roadmap: dict[str, Any] | None = None,
) -> str:
    sections: list[str] = []
    if rag_chunks:
        lines = []
        for idx, ch in enumerate(rag_chunks, 1):
            lines.append(
                f"[RAG Chunk {idx} | {ch.get('subject')} > {ch.get('unit')} | {ch.get('learning_objective')}]\n"
                f"{ch.get('content')}"
            )
        sections.append("\n\n".join(lines))
    else:
        notice = fallback_notice or (
            "No relevant pre-indexed curriculum chunks matched this topic in the local RAG repository. "
            "Do NOT claim or fabricate retrieved RAG documents; teach accurately from domain knowledge calibrated to the student's level."
        )
        sections.append(f"[RAG FALLBACK NOTICE]: {notice}")

    if custom_roadmap:
        subs = "; ".join(custom_roadmap.get("subtopics", []))
        objs = "; ".join(custom_roadmap.get("learning_objectives", []))
        sections.append(
            f"[ACTIVE TOPIC ROADMAP ({custom_roadmap.get('subject_domain', 'Custom')})]:\n"
            f"Subtopics: {subs}\nObjectives: {objs}"
        )
    return "\n\n".join(sections)


def _format_student_context(student: dict[str, Any] | None, goal: dict[str, Any] | None) -> str:
    if not student:
        return "General Student Profile"
    goal_line = (
        f"{goal['specific_objective']} (Target Mastery: {goal['target_mastery_pct']}% by {goal['target_date']})"
        if goal
        else "No active SMART goal"
    )
    return (
        f"Student Name: {student['name']}\n"
        f"Proficiency Level: {student['proficiency']}\n"
        f"Strengths: {', '.join(student.get('strengths', []))}\n"
        f"Weaknesses: {', '.join(student.get('weaknesses', []))}\n"
        f"Active Knowledge Gaps: {', '.join(student.get('identified_gaps', [])) or 'None recorded'}\n"
        f"Current Topic Mastery: {student.get('overall_mastery', 30)}%\n"
        f"Active SMART Goal: {goal_line}"
    )


def evaluate_and_respond(
    topic: str,
    conversation_history: list[dict],
    student_input: str,
    teaching_style: str = "Analogy",
    student: dict[str, Any] | None = None,
    goal: dict[str, Any] | None = None,
    rag_chunks: list[dict[str, Any]] | None = None,
    teacher_directive: str = "",
    fallback_notice: str = "",
    custom_roadmap: dict[str, Any] | None = None,
) -> PedagogicalEvaluation:
    """
    Evaluates a student response using full student context, SMART goal,
    RAG-retrieved curriculum material (or honest fallback), and selected teaching style.
    """
    history_formatted = "\n".join(
        [f"- {msg['role'].capitalize()}: {msg['content']}" for msg in conversation_history[-6:]]
    )

    directive_block = (
        f"\nHUMAN TEACHER INTERVENTION DIRECTIVE:\n{teacher_directive}\n"
        if teacher_directive
        else ""
    )

    prompt = f"""
{PEDAGOGICAL_STATE_RULES}

{TEACHING_STYLE_RULES.format(style=teaching_style)}

STUDENT CONTEXT:
{_format_student_context(student, goal)}
{directive_block}
CURRICULUM / RAG CONTEXT:
{_format_rag_context(rag_chunks, fallback_notice=fallback_notice, custom_roadmap=custom_roadmap)}

CURRENT LEARNING TOPIC: {topic}
ENFORCED TEACHING STYLE: {teaching_style}

RECENT CONVERSATION HISTORY:
{history_formatted if history_formatted else "(Starting session)"}

LATEST STUDENT INPUT:
"{student_input}"

TASK:
1. Classify the student input into: CORRECT, PARTIALLY_CORRECT, WRONG, or CONFUSED.
2. Adjust depth strictly to the student's proficiency ({student['proficiency'] if student else 'Beginner'}) and address identified knowledge gaps.
3. If RAG chunks are provided, weave them in and cite the objective in `curriculum_grounded_note`; if in RAG fallback mode, clearly note "Dynamic domain explanation (no matching local RAG document)".
4. Strictly obey the formatting rules of "{teaching_style}" in `teacher_response`.
5. Extract `strengths_detected`, `weaknesses_detected`, and `updated_recommendation` based on performance.
6. Provide growth-focused `learning_focused_feedback` (NO points, NO streaks, NO badges).
7. Return the structured JSON assessment.
"""

    response = _generate_with_retry(
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": PedagogicalEvaluation,
            "temperature": 0.35,
        },
    )

    result_json = json.loads(response.text)
    # Enforce canonical active_teaching_style field
    result_json["active_teaching_style"] = teaching_style
    return PedagogicalEvaluation(**result_json)


def start_topic_session(
    topic: str,
    teaching_style: str = "Analogy",
    student: dict[str, Any] | None = None,
    goal: dict[str, Any] | None = None,
    rag_chunks: list[dict[str, Any]] | None = None,
    fallback_notice: str = "",
    custom_roadmap: dict[str, Any] | None = None,
) -> str:
    """Generates a personalized opening prompt tailored to student persona, RAG/roadmap, and teaching style."""
    prompt = f"""
You are an adaptive tutor welcoming {student['name'] if student else 'a student'} ({student['proficiency'] if student else 'Beginner'} level).
Topic: "{topic}".
Selected Teaching Style: "{teaching_style}".

Student Context:
{_format_student_context(student, goal)}

Curriculum / RAG Context:
{_format_rag_context(rag_chunks, fallback_notice=fallback_notice, custom_roadmap=custom_roadmap)}

Write a focused 3-4 sentence opening tailored strictly to their {student['proficiency'] if student else 'Beginner'} proficiency and SMART goal, using the essence of "{teaching_style}" (e.g. a mini ```text diagram for Diagram / Visual, bullet points for Crisp Bullets, a quick challenge first for Practice-First, a metaphor for Analogy, or a concrete example for Examples). End with an engaging diagnostic question. Do NOT use points or streaks.
"""
    response = _generate_with_retry(
        contents=prompt,
        config={"temperature": 0.5},
    )
    return response.text.strip()


def demonstrate_all_five_styles(
    topic: str,
    student: dict[str, Any] | None = None,
    goal: dict[str, Any] | None = None,
    rag_chunks: list[dict[str, Any]] | None = None,
    fallback_notice: str = "",
    custom_roadmap: dict[str, Any] | None = None,
) -> StyleComparisonOutput:
    """
    Demonstrate the SAME topic across all 5 teaching styles simultaneously
    (Analogy, Diagram / Visual, Crisp Bullets, Examples, Practice-First)
    grounded in the student's context and curriculum RAG / roadmap.
    """
    prompt = f"""
You are demonstrating how an Adaptive Teaching Agent explains the exact same topic in 5 genuinely distinct teaching styles for:
{_format_student_context(student, goal)}

Topic: "{topic}"

Curriculum / RAG Context:
{_format_rag_context(rag_chunks, fallback_notice=fallback_notice, custom_roadmap=custom_roadmap)}

Generate 5 distinctly formatted explanations for "{topic}" calibrated to {student['proficiency'] if student else 'Beginner'} level:
1. `analogy`: Vivid everyday physical metaphor + explicit concept mapping.
2. `diagram_visual`: MUST contain a ```text ... ``` ASCII flowchart/diagram + brief visual walkthrough.
3. `crisp_bullets`: Ultra-concise bullet points (`- **Term**: ...`) with zero fluff.
4. `examples`: Concrete worked example (code trace, numbers, or scenario) with Step 1 -> Step 2 -> Result.
5. `practice_first`: Starts immediately with a hands-on problem/challenge for the student to try BEFORE showing a brief guided hint and key takeaway.
"""
    response = _generate_with_retry(
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": StyleComparisonOutput,
            "temperature": 0.4,
        },
    )
    return StyleComparisonOutput(**json.loads(response.text))


def generate_assessment_questions(
    topic: str,
    student: dict[str, Any],
    goal: dict[str, Any] | None,
    rag_chunks: list[dict[str, Any]],
    fallback_notice: str = "",
    custom_roadmap: dict[str, Any] | None = None,
) -> AssessmentSet:
    """Generate a 3-question conceptual mastery check aligned to SMART goal, RAG, or custom roadmap objectives."""
    prompt = f"""
Create a concise 3-question conceptual mastery assessment for:
{_format_student_context(student, goal)}

Topic: "{topic}"
Curriculum / RAG Context:
{_format_rag_context(rag_chunks, fallback_notice=fallback_notice, custom_roadmap=custom_roadmap)}

Design 3 short-answer diagnostic questions (numbered 1, 2, 3) calibrated strictly to {student['proficiency']} proficiency that test the SMART goal's measurable mastery criteria, cover the topic's subtopics, and probe identified knowledge gaps.
"""
    response = _generate_with_retry(
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": AssessmentSet,
            "temperature": 0.35,
        },
    )
    return AssessmentSet(**json.loads(response.text))


def evaluate_assessment_submission(
    topic: str,
    questions: list[dict[str, Any]],
    answers: list[str],
    student: dict[str, Any],
    goal: dict[str, Any] | None,
    rag_chunks: list[dict[str, Any]],
    fallback_notice: str = "",
    custom_roadmap: dict[str, Any] | None = None,
) -> AssessmentEvaluationResult:
    """
    Evaluate student assessment answers against SMART goal criteria & curriculum objectives.
    Identifies knowledge gaps, strengths, learning-focused feedback, updated recommendation, and HITL trigger.
    """
    threshold = int(goal["target_mastery_pct"]) if goal else 80
    prev_mastery = int(student.get("topic_mastery", {}).get(topic, student.get("overall_mastery", 30)))

    qa_pairs = []
    for idx, q in enumerate(questions):
        ans = answers[idx] if idx < len(answers) else ""
        qa_pairs.append(
            f"Q{q.get('question_id', idx+1)} [Objective: {q.get('learning_objective', topic)}]: {q.get('question_text')}\n"
            f"Expected Key Points: {', '.join(q.get('rubric_key_points', []))}\n"
            f"Student Answer: \"{ans.strip() or '(No answer provided)'}\""
        )

    prompt = f"""
Evaluate this student's mastery assessment strictly and fairly.

STUDENT CONTEXT:
{_format_student_context(student, goal)}
Previous Topic Mastery: {prev_mastery}%
SMART Goal Mastery Threshold: {threshold}%

CURRICULUM REFERENCE:
{_format_rag_context(rag_chunks, fallback_notice=fallback_notice, custom_roadmap=custom_roadmap)}

QUESTIONS & STUDENT ANSWERS:
{chr(10).join(qa_pairs)}

INSTRUCTIONS:
1. Score understanding from 0 to 100 (`score_pct`). Give partial credit for partially accurate reasoning; give low scores (0-40) for blank, off-topic, or fundamentally wrong answers.
2. Compare against previous mastery ({prev_mastery}%) and threshold ({threshold}%) to classify `understanding_trend`: "Improving", "Consolidating", or "Struggling".
3. Extract exact `knowledge_gaps` and `strengths_observed`.
4. Provide `learning_focused_feedback` focused on conceptual growth and next learning steps (NO points, NO badges, NO streaks) AND provide `updated_recommendation` for what to study next.
5. Set `requires_teacher_intervention = true` if `score_pct < {max(40, threshold - 20)}` OR if the student appears fundamentally stuck/struggling.
"""
    response = _generate_with_retry(
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": AssessmentEvaluationResult,
            "temperature": 0.25,
        },
    )
    return AssessmentEvaluationResult(**json.loads(response.text))


def analyze_custom_topic_and_roadmap(
    topic: str,
    student: dict[str, Any],
    rag_result: dict[str, Any],
) -> CustomTopicRoadmap:
    """
    Analyze any user-entered custom topic, identify subtopics, generate a structured
    proficiency-calibrated learning roadmap, draft a SMART goal, and craft an initial
    explanation in the student's preferred teaching style.
    """
    proficiency = student.get("proficiency", "Beginner")
    style = student.get("teaching_preference", "Analogy")
    rag_chunks = rag_result.get("chunks", [])
    fallback_notice = rag_result.get("fallback_notice", "")

    prompt = f"""
{TEACHING_STYLE_RULES.format(style=style)}

You are an expert Curriculum Architect and Adaptive Tutor designing a personalized learning roadmap for ANY custom topic chosen by a student.

STUDENT PROFILE:
Name: {student['name']}
Learning Level: {proficiency}
Preferred Teaching Style: {style}
Strengths: {', '.join(student.get('strengths', []))}
Weaknesses: {', '.join(student.get('weaknesses', []))}

CUSTOM TOPIC REQUESTED:
"{topic}"

CURRICULUM RAG LOOKUP:
{_format_rag_context(rag_chunks, fallback_notice=fallback_notice)}

INSTRUCTIONS:
1. Identify the exact subject domain and clean normalized title for "{topic}".
2. Break "{topic}" into 4 to 5 progressive `subtopics` tailored specifically to a {proficiency} learner (not generic boilerplate!).
3. Provide matching `learning_objectives` and 2 to 3 concrete `practice_exercises` calibrated to {proficiency} level.
4. Draft a measurable SMART goal (`recommended_smart_objective`, `recommended_measurable_metric`, `recommended_target_pct` = {"80" if proficiency == "Beginner" else ("85" if proficiency == "Intermediate" else "90")}).
5. Write `initial_explanation` introducing "{topic}" at the {proficiency} level, strictly following the "{style}" teaching style rules above, and ending with a diagnostic question. Do NOT pretend local RAG chunks existed if RAG fallback notice says none matched.
"""
    response = _generate_with_retry(
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": CustomTopicRoadmap,
            "temperature": 0.4,
        },
    )
    result = CustomTopicRoadmap(**json.loads(response.text))
    return result

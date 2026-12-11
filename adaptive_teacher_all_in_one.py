"""
=============================================================================
Adaptive Teaching Agent Prototype — Multi-Style Standalone Application
=============================================================================
Features:
1. Multiple Student-Selected Teaching Styles:
   - 🎭 Analogy & Metaphor
   - 📊 Diagram / Visual (ASCII diagrams & box flows)
   - 📝 Crisp Bullets (high-density, zero fluff)
   - 💡 Concrete Examples & Walkthroughs
   - 🔬 Detailed First-Principles Explanation
2. Dynamic Pedagogical Adaptation (Correct, Partially Correct, Wrong, Confused)
3. Interactive Gradio 6 Web Interface with Live Pedagogical Inspector
=============================================================================
"""

import os
import json
from enum import Enum
from pathlib import Path
from pydantic import BaseModel, Field
from google import genai
from dotenv import load_dotenv
import gradio as gr

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

api_key = os.getenv("GEMINI_API_KEY", "")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = genai.Client(api_key=api_key)

# -----------------------------------------------------------------------------
# 1. CORE DATA MODELS & PEDAGOGICAL ENGINE
# -----------------------------------------------------------------------------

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
    DETAILED = "Detailed Explanation"


class PedagogicalEvaluation(BaseModel):
    state: ResponseState = Field(
        description="Classification of student response: CORRECT, PARTIALLY_CORRECT, WRONG, or CONFUSED"
    )
    confidence: float = Field(
        description="Confidence in classification from 0.0 to 1.0"
    )
    what_student_grasped: str = Field(
        description="Specific ideas, intuitions, or facts the student got right or attempted"
    )
    identified_gap: str = Field(
        description="The exact misconception, missing nuance, or confusion point"
    )
    strategy_name: str = Field(
        description="The pedagogical approach selected based on comprehension state"
    )
    active_teaching_style: str = Field(
        description="The active teaching format applied (Analogy, Diagram / Visual, Crisp Bullets, Examples, Detailed Explanation)"
    )
    pedagogical_rationale: str = Field(
        description="Why this combination of pedagogical strategy and teaching style was chosen"
    )
    teacher_response: str = Field(
        description="The adaptive explanation formatted strictly according to the student's selected teaching style"
    )
    suggested_quick_replies: list[str] = Field(
        description="3 realistic student replies for the next turn representing different understanding levels"
    )


PEDAGOGICAL_STATE_RULES = """
DIAGNOSTIC ADAPTATION RULES (Based on student response):

1. IF state == "CORRECT":
   - Strategy: "Socratic Extension & Mastery Depth"
   - Instruction: Warmly acknowledge accuracy and logical reasoning. Reinforce the underlying principle, then challenge with an edge-case or higher-order Socratic question.

2. IF state == "PARTIALLY_CORRECT":
   - Strategy: "Targeted Scaffolding & Nuance Bridge"
   - Instruction: Validate what was right first. Gently isolate the missing detail or condition. Provide a guided clue or stepping-stone question rather than giving the answer away.

3. IF state == "WRONG":
   - Strategy: "First-Principles Pivot & Redirection"
   - Instruction: Be completely non-judgmental and encouraging. Do NOT just state the answer. Redirect the student's intuition from first principles and ask a simpler check-in question.

4. IF state == "CONFUSED":
   - Strategy: "De-escalation & Foundation Reset"
   - Instruction: Reassure with empathy. Strip away technical jargon, reset to the most foundational intuition, and ask a low-stakes micro-question.
"""

TEACHING_STYLE_RULES = """
STUDENT PREFERRED TEACHING STYLE INSTRUCTIONS:
You MUST format your explanation according to the student's selected preference:

1. IF style == "Analogy":
   - Anchor the core explanation around a vivid, relatable everyday physical metaphor (e.g. Russian nesting dolls, water pipes, mirror reflections, baking, cars).
   - Draw direct parallels between the metaphor elements and the concept.

2. IF style == "Diagram / Visual":
   - You MUST include a clear, structured ASCII art diagram or text-based box/flowchart in a code block or visual formatting.
   - Example visual format:
     ```text
     [Step 1: Problem] ---> [Step 2: Recursive Call]
                                  |
                                  v
                            [Base Case Hit? No] ---> Repeat
                                  |
                            [Base Case Hit? Yes] ---> Return result
     ```
   - Walk the student through the visual representation step by step.

3. IF style == "Crisp Bullets":
   - Present the explanation in punchy, concise, high-signal bullet points.
   - Use bolded terms for keywords.
   - Keep prose minimal and eliminate fluff: give direct, structured takeaways.

4. IF style == "Examples":
   - Ground the explanation in concrete, practical examples or short code snippets.
   - Provide a clear input/output or before/after scenario demonstrating the mechanics step by step.

5. IF style == "Detailed Explanation":
   - Provide a comprehensive, in-depth technical breakdown from first principles.
   - Explain underlying mechanisms, theoretical reasons, and subtleties with thorough, rigorous explanations.
"""


def evaluate_and_respond(
    topic: str,
    conversation_history: list[dict],
    student_input: str,
    teaching_style: str = "Analogy"
) -> PedagogicalEvaluation:
    history_formatted = "\n".join(
        [f"- {msg['role'].capitalize()}: {msg['content']}" for msg in conversation_history[-6:]]
    )

    prompt = f"""
{PEDAGOGICAL_STATE_RULES}

{TEACHING_STYLE_RULES}

CURRENT LEARNING TOPIC: {topic}
STUDENT'S CHOSEN TEACHING STYLE: {teaching_style}

RECENT CONVERSATION HISTORY:
{history_formatted if history_formatted else "(Starting session)"}

LATEST STUDENT INPUT:
"{student_input}"

TASK:
1. Diagnose the student's input into: CORRECT, PARTIALLY_CORRECT, WRONG, or CONFUSED.
2. Select the pedagogical strategy for that state.
3. Formulate the teacher's response following BOTH the pedagogical strategy AND strictly adhering to the selected teaching style ("{teaching_style}").
4. Return the structured assessment.
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": PedagogicalEvaluation,
            "temperature": 0.4,
        }
    )

    result_json = json.loads(response.text)
    return PedagogicalEvaluation(**result_json)


def start_topic_session(topic: str, teaching_style: str = "Analogy") -> str:
    prompt = f"""
You are an inspiring, friendly adaptive tutor.
The student wants to learn about: "{topic}".
The student has selected their preferred learning style as: "{teaching_style}".

Introduce the topic in 2-3 sentences and ask an intuitive opening question to gauge their current understanding.
Make sure your opening incorporates the essence of their chosen style:
- If "Analogy": use a quick opening metaphor.
- If "Diagram / Visual": describe a simple mental picture or include a mini visual diagram.
- If "Crisp Bullets": use 2-3 quick bullet points.
- If "Examples": present a tangible real-world case or mini-example.
- If "Detailed Explanation": provide a clear, precise conceptual introduction.
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config={"temperature": 0.6}
    )
    return response.text.strip()


# -----------------------------------------------------------------------------
# 2. SAMPLE SCENARIOS & UI STYLING
# -----------------------------------------------------------------------------

SAMPLE_SCENARIOS = {
    "Recursion in Programming": {
        "correct": "It's a function that calls itself, and it must have a base case to prevent an infinite loop.",
        "partial": "A recursive function is simply a function that repeatedly calls itself to solve a subproblem.",
        "wrong": "Recursion is when a for-loop runs 100 times in memory to allocate RAM.",
        "confused": "I honestly have no clue, these words sound like confusing technobabble to me. What does this mean?"
    },
    "Newton's Third Law of Motion": {
        "correct": "For every action force, there is an equal and opposite reaction force acting simultaneously on the interacting object.",
        "partial": "Every action has an equal opposite reaction.",
        "wrong": "If you push a heavy truck and it doesn't move, your force is weaker than the truck's force.",
        "confused": "Wait, if the forces are equal and opposite, why does anything ever move? I'm totally lost."
    },
    "Photosynthesis & Cellular Respiration": {
        "correct": "Plants use sunlight, water, and CO2 to make glucose and oxygen in chloroplasts; cellular respiration breaks down that glucose for ATP energy.",
        "partial": "Photosynthesis is how plants use sunlight to make food and release oxygen.",
        "wrong": "Plants only do photosynthesis during the day and animals do respiration, so plants don't breathe oxygen at all.",
        "confused": "I get confused between chloroplasts, mitochondria, and ATP. Which one does what?"
    },
    "Supply and Demand in Economics": {
        "correct": "When supply decreases while demand remains constant, equilibrium price increases and quantity traded decreases.",
        "partial": "When demand goes up, the price of the item usually goes up too.",
        "wrong": "If price goes up, suppliers will immediately stop making the product because consumers are angry.",
        "confused": "Does higher supply mean lower price or higher price? My brain always flips them backwards."
    }
}

STYLE_ICONS = {
    "Analogy": "🎭",
    "Diagram / Visual": "📊",
    "Crisp Bullets": "📝",
    "Examples": "💡",
    "Detailed Explanation": "🔬"
}


def create_state_badge(state: str, style_name: str, strategy: str, rationale: str, grasped: str, gap: str, confidence: float, mastery: int):
    colors = {
        "CORRECT": {"bg": "#ecfdf5", "border": "#10b981", "text": "#065f46", "badge": "#059669", "icon": "✅"},
        "PARTIALLY_CORRECT": {"bg": "#fffbeb", "border": "#f59e0b", "text": "#92400e", "badge": "#d97706", "icon": "⚠️"},
        "WRONG": {"bg": "#fff1f2", "border": "#f43f5e", "text": "#9f1239", "badge": "#e11d48", "icon": "❌"},
        "CONFUSED": {"bg": "#eff6ff", "border": "#3b82f6", "text": "#1e40af", "badge": "#2563eb", "icon": "❓"},
        "IDLE": {"bg": "#f8fafc", "border": "#cbd5e1", "text": "#475569", "badge": "#64748b", "icon": "💡"}
    }

    st = colors.get(state, colors["IDLE"])
    style_icon = STYLE_ICONS.get(style_name, "📚")

    return f"""
    <div style="background-color: {st['bg']}; border: 2px solid {st['border']}; border-radius: 12px; padding: 18px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 20px;">{st['icon']}</span>
                <span style="background-color: {st['badge']}; color: white; padding: 4px 12px; border-radius: 20px; font-weight: 700; font-size: 13px; letter-spacing: 0.5px;">
                    {state}
                </span>
            </div>
            <span style="color: {st['text']}; font-size: 13px; font-weight: 600;">
                Confidence: {int(confidence * 100)}%
            </span>
        </div>

        <div style="background: white; border: 1px solid #cbd5e1; border-radius: 8px; padding: 8px 12px; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between;">
            <div>
                <span style="font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase;">Student's Active Style:</span>
                <div style="font-size: 14px; font-weight: 700; color: #0f172a; margin-top: 2px;">
                    {style_icon} {style_name}
                </div>
            </div>
            <span style="background: #f1f5f9; color: #475569; padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 600;">Style Enforced</span>
        </div>

        <div style="margin-bottom: 12px;">
            <div style="font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase; margin-bottom: 3px;">Pedagogical Strategy</div>
            <div style="color: {st['text']}; font-size: 15px; font-weight: 700;">
                {strategy}
            </div>
        </div>

        <div style="margin-bottom: 12px;">
            <div style="font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase; margin-bottom: 3px;">Pedagogical Rationale</div>
            <div style="color: #334155; font-size: 13px; line-height: 1.45;">
                {rationale}
            </div>
        </div>

        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px;">
            <div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px;">
                <div style="font-size: 11px; font-weight: 700; color: #059669; text-transform: uppercase;">Grasped Insight</div>
                <div style="font-size: 12px; color: #1e293b; margin-top: 3px;">{grasped or "Awaiting student response"}</div>
            </div>
            <div style="background: white; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px;">
                <div style="font-size: 11px; font-weight: 700; color: #e11d48; text-transform: uppercase;">Identified Gap</div>
                <div style="font-size: 12px; color: #1e293b; margin-top: 3px;">{gap or "None identified"}</div>
            </div>
        </div>

        <div>
            <div style="display: flex; justify-content: space-between; font-size: 11px; font-weight: 700; color: #64748b; margin-bottom: 4px;">
                <span>TOPIC MASTERY</span>
                <span>{mastery}%</span>
            </div>
            <div style="width: 100%; height: 8px; background-color: #e2e8f0; border-radius: 6px; overflow: hidden;">
                <div style="width: {mastery}%; height: 100%; background: linear-gradient(90deg, #3b82f6, #10b981); border-radius: 6px; transition: width 0.4s ease;"></div>
            </div>
        </div>
    </div>
    """

# -----------------------------------------------------------------------------
# 3. GRADIO USER INTERFACE
# -----------------------------------------------------------------------------

with gr.Blocks(title="Adaptive Teaching Agent with Multi-Style Support") as demo:
    mastery_state = gr.State(20)

    gr.Markdown(
        """
        # 🧠 Adaptive Teaching Agent Prototype
        ### Dynamic Pedagogical Adaptation with Student-Selected Teaching Styles
        Choose your preferred learning format (**Analogy**, **Diagram / Visual**, **Crisp Bullets**, **Examples**, or **Detailed Explanation**) and observe how the agent shapes its teaching according to both **your comprehension state** and **your chosen style**!
        """
    )

    with gr.Row():
        with gr.Column(scale=5):
            with gr.Row():
                topic_dropdown = gr.Dropdown(
                    choices=[
                        "Recursion in Programming",
                        "Newton's Third Law of Motion",
                        "Photosynthesis & Cellular Respiration",
                        "Supply and Demand in Economics"
                    ],
                    value="Recursion in Programming",
                    label="1. Select Learning Topic",
                    scale=3
                )
                start_btn = gr.Button("🔄 Start / Reset Topic", variant="primary", scale=2)

            style_selector = gr.Radio(
                choices=[
                    "Analogy",
                    "Diagram / Visual",
                    "Crisp Bullets",
                    "Examples",
                    "Detailed Explanation"
                ],
                value="Analogy",
                label="2. Choose Your Preferred Teaching Style",
                info="Switch anytime! The agent's explanation style adapts instantly."
            )

            chatbot = gr.Chatbot(
                label="Tutoring Conversation",
                height=400
            )

            student_input = gr.Textbox(
                label="Your Answer / Response as a Student",
                placeholder="Type your response or click one of the quick scenario buttons below...",
                lines=2
            )

            with gr.Row():
                send_btn = gr.Button("📤 Submit Response", variant="primary", scale=3)
                reexplain_btn = gr.Button("🎨 Re-explain Last in Current Style", variant="secondary", scale=2)
                clear_btn = gr.ClearButton([student_input], value="🧹 Clear", scale=1)

            gr.Markdown("#### ⚡ 1-Click Pedagogical State Demonstrators")
            gr.Markdown("*Click any button below to immediately test how the agent adapts to this state in your active style:*")
            with gr.Row():
                btn_correct = gr.Button("✅ Correct Answer", variant="secondary", size="sm")
                btn_partial = gr.Button("⚠️ Partially Correct", variant="secondary", size="sm")
                btn_wrong = gr.Button("❌ Wrong / Misconception", variant="secondary", size="sm")
                btn_confused = gr.Button("❓ Confused / Lost", variant="secondary", size="sm")

        with gr.Column(scale=4):
            gr.Markdown("### 🔍 Live Pedagogical Inspector")
            gr.Markdown("*Real-time inspection of active teaching style, comprehension diagnosis, and rationale:*")
            
            inspector_html = gr.HTML(
                value=create_state_badge(
                    state="IDLE",
                    style_name="Analogy",
                    strategy="Initial Assessment & Questioning",
                    rationale="The session is beginning. The agent will prompt the student to diagnose baseline knowledge in the selected style.",
                    grasped="Awaiting student interaction",
                    gap="None yet",
                    confidence=1.0,
                    mastery=20
                )
            )

    # Logic functions
    def handle_start(topic, style):
        opening = start_topic_session(topic, teaching_style=style)
        chat = [
            {"role": "assistant", "content": f"📚 **Session Started**: Exploring **{topic}** (Style: **{style}**)\n\n{opening}"}
        ]
        initial_inspector = create_state_badge(
            state="IDLE",
            style_name=style,
            strategy=f"Diagnostic Baseline in {style} Style",
            rationale=f"Opening inquiry tailored to gauge the student's existing mental model on '{topic}' using {style}.",
            grasped="Topic initialized",
            gap="Baseline diagnostic in progress",
            confidence=1.0,
            mastery=20
        )
        return chat, 20, initial_inspector

    def handle_submit(user_msg, chat_messages, topic, style, mastery):
        if not user_msg or not user_msg.strip():
            return chat_messages, mastery, gr.update(), ""

        chat_messages = list(chat_messages or [])
        
        conv_hist = []
        for msg in chat_messages:
            r = "teacher" if msg["role"] == "assistant" else "student"
            conv_hist.append({"role": r, "content": msg["content"]})

        evaluation = evaluate_and_respond(
            topic=topic,
            conversation_history=conv_hist,
            student_input=user_msg.strip(),
            teaching_style=style
        )

        delta_map = {
            ResponseState.CORRECT: 20,
            ResponseState.PARTIALLY_CORRECT: 10,
            ResponseState.WRONG: -5,
            ResponseState.CONFUSED: 0
        }
        new_mastery = max(10, min(100, mastery + delta_map.get(evaluation.state, 5)))

        updated_chat = chat_messages + [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": evaluation.teacher_response}
        ]

        new_inspector = create_state_badge(
            state=evaluation.state.value,
            style_name=style,
            strategy=evaluation.strategy_name,
            rationale=evaluation.pedagogical_rationale,
            grasped=evaluation.what_student_grasped,
            gap=evaluation.identified_gap,
            confidence=evaluation.confidence,
            mastery=new_mastery
        )

        return updated_chat, new_mastery, new_inspector, ""

    def handle_reexplain(chat_messages, topic, style, mastery):
        if not chat_messages or len(chat_messages) < 2:
            return chat_messages, mastery, gr.update()

        last_student_msg = None
        for msg in reversed(chat_messages):
            if msg["role"] == "user":
                last_student_msg = msg["content"]
                break

        if not last_student_msg:
            return chat_messages, mastery, gr.update()

        conv_hist = []
        for msg in chat_messages[:-1]:
            r = "teacher" if msg["role"] == "assistant" else "student"
            conv_hist.append({"role": r, "content": msg["content"]})

        evaluation = evaluate_and_respond(
            topic=topic,
            conversation_history=conv_hist,
            student_input=last_student_msg,
            teaching_style=style
        )

        updated_chat = list(chat_messages) + [
            {"role": "assistant", "content": f"*(Switching to **{style}** style)*\n\n{evaluation.teacher_response}"}
        ]

        new_inspector = create_state_badge(
            state=evaluation.state.value,
            style_name=style,
            strategy=f"{evaluation.strategy_name} ({style})",
            rationale=f"Re-explained using {style} format while maintaining diagnostic adaptation.",
            grasped=evaluation.what_student_grasped,
            gap=evaluation.identified_gap,
            confidence=evaluation.confidence,
            mastery=mastery
        )

        return updated_chat, mastery, new_inspector

    def load_scenario(scenario_type, topic):
        scenarios = SAMPLE_SCENARIOS.get(topic, SAMPLE_SCENARIOS["Recursion in Programming"])
        return scenarios.get(scenario_type, "")

    start_btn.click(
        fn=handle_start,
        inputs=[topic_dropdown, style_selector],
        outputs=[chatbot, mastery_state, inspector_html]
    )

    send_btn.click(
        fn=handle_submit,
        inputs=[student_input, chatbot, topic_dropdown, style_selector, mastery_state],
        outputs=[chatbot, mastery_state, inspector_html, student_input]
    )

    student_input.submit(
        fn=handle_submit,
        inputs=[student_input, chatbot, topic_dropdown, style_selector, mastery_state],
        outputs=[chatbot, mastery_state, inspector_html, student_input]
    )

    reexplain_btn.click(
        fn=handle_reexplain,
        inputs=[chatbot, topic_dropdown, style_selector, mastery_state],
        outputs=[chatbot, mastery_state, inspector_html]
    )

    btn_correct.click(
        fn=lambda t: load_scenario("correct", t),
        inputs=[topic_dropdown],
        outputs=[student_input]
    )
    btn_partial.click(
        fn=lambda t: load_scenario("partial", t),
        inputs=[topic_dropdown],
        outputs=[student_input]
    )
    btn_wrong.click(
        fn=lambda t: load_scenario("wrong", t),
        inputs=[topic_dropdown],
        outputs=[student_input]
    )
    btn_confused.click(
        fn=lambda t: load_scenario("confused", t),
        inputs=[topic_dropdown],
        outputs=[student_input]
    )

    demo.load(
        fn=handle_start,
        inputs=[topic_dropdown, style_selector],
        outputs=[chatbot, mastery_state, inspector_html]
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861)

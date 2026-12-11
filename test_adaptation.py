import sys
from database import init_db, get_student, get_active_goal
from curriculum_rag import retrieve_curriculum_context
from teacher_engine import evaluate_and_respond, ResponseState, demonstrate_all_five_styles

def run_tests():
    init_db(seed=True)
    topic = "Recursion in Programming"
    student = get_student("aarav")
    goal = get_active_goal("aarav")
    rag = retrieve_curriculum_context(topic=topic, goal_text=goal["specific_objective"], knowledge_gaps=student["identified_gaps"])
    history = [
        {"role": "teacher", "content": "Welcome! In programming, what is a recursive function and what critical component does it need so it doesn't crash your computer?"}
    ]

    test_cases = [
        {
            "name": "Correct Answer + Diagram / Visual Style",
            "input": "It's a function that calls itself, and it must have a base case so it knows when to stop recurring and avoid infinite stack overflow.",
            "style": "Diagram / Visual",
            "expected_state": ResponseState.CORRECT
        },
        {
            "name": "Partially Correct + Crisp Bullets Style",
            "input": "A recursive function is just a function that repeatedly calls itself to solve a problem.",
            "style": "Crisp Bullets",
            "expected_state": ResponseState.PARTIALLY_CORRECT
        },
        {
            "name": "Wrong Answer + Analogy Style",
            "input": "Recursion is when a for-loop runs exactly 100 times in memory to allocate new RAM.",
            "style": "Analogy",
            "expected_state": ResponseState.WRONG
        },
        {
            "name": "Confused + Examples Style",
            "input": "I honestly have no clue, all these words sound like technobabble to me. What does that even mean?",
            "style": "Examples",
            "expected_state": ResponseState.CONFUSED
        },
        {
            "name": "Partially Correct + Practice-First Style",
            "input": "Recursion breaks things down into smaller steps by calling itself.",
            "style": "Practice-First",
            "expected_state": ResponseState.PARTIALLY_CORRECT
        }
    ]

    print(f"--- Running Multi-Style Adaptive Teaching Agent Test Suite on '{topic}' ---\n")
    all_passed = True

    for tc in test_cases:
        print(f"Testing Scenario: {tc['name']}")
        result = evaluate_and_respond(
            topic=topic,
            conversation_history=history,
            student_input=tc["input"],
            teaching_style=tc["style"],
            student=student,
            goal=goal,
            rag_chunks=rag["chunks"],
        )
        print(f"-> Detected State: {result.state.value} (Confidence: {result.confidence:.2f}) | Style: {result.active_teaching_style}")
        print(f"-> Trend: {result.understanding_trend} | Feedback: {result.learning_focused_feedback[:120]}...")
        if result.state != tc["expected_state"]:
            print(f"WARNING: Expected {tc['expected_state'].value}, got {result.state.value}")
            all_passed = False
        else:
            print("PASS\n")

    print("--- Testing 5-Style Comparison on Same Topic ---")
    comp = demonstrate_all_five_styles(topic=topic, student=student, goal=goal, rag_chunks=rag["chunks"])
    assert len(comp.analogy) > 20 and len(comp.diagram_visual) > 20 and len(comp.crisp_bullets) > 20
    assert len(comp.examples) > 20 and len(comp.practice_first) > 20
    print("5-Style Comparison Generated Successfully: PASS\n")

    if not all_passed:
        sys.exit(1)
    print("ALL ADAPTATION TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_tests()

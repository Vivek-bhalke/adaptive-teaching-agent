# Personalized Adaptive Teaching Agent (V2)

An end-to-end personalized multi-student AI tutoring platform featuring:
- **Multi-Student Personalization**: 3 isolated student personas (`Aarav Sharma` - Beginner, `Maya Lin` - Intermediate, `Rohan Verma` - Advanced) with persistent SQLite profiles, strengths, weaknesses, teaching preferences, chat history, and mastery progress.
- **SMART Goals & Dynamic Learning Plans**: Validates S-M-A-R-T criteria and automatically recalculates daily/weekly schedules when target dates or available weekly study hours change.
- **LangGraph Agentic Orchestration & HITL**: Routes Context Loader -> Goal Planner -> Curriculum RAG -> Teaching Agent -> Assessment Evaluator -> Progress Updater -> Human-in-the-Loop (HITL) Teacher Approval/Intervention Gate.
- **5 Distinct Teaching Styles**: `Analogy`, `Diagram / Visual`, `Crisp Bullets`, `Examples`, and `Practice-First`, plus a 1-click **Compare All 5 Styles** view on the same topic.
- **Learning-Focused Feedback**: Focuses on conceptual understanding, reasoning clarity, and mastery trends (`Improving`, `Consolidating`, `Struggling`) — zero points, streaks, or addictive gamification.
- **Assessment -> Gap ID -> Adaptive Teaching**: Generates 3-question mastery checks aligned to SMART goals & curriculum objectives, extracts knowledge gaps, passes them to RAG + Adaptive Teaching, updates only the active student's progress, and flags teacher intervention when scores drop below threshold.
- **Curriculum Mapping & RAG**: Maps goals to Subject -> Unit -> Topic -> Learning Objectives and retrieves top-k curriculum chunks via Gemini embeddings (`gemini-embedding-2-preview`) with hybrid lexical scoring.

---

## Project Structure

```text
teaching-agent-multistyle/
├── app.py                # FastAPI REST API + mounted Gradio 6 multi-tab UI (port 7861)
├── database.py           # SQLite persistence layer + 3 seeded student personas
├── curriculum_rag.py     # Curriculum catalog mapping + Gemini embedding RAG retrieval
├── planner.py            # SMART goal validator + auto-recalculating learning plan generator
├── teacher_engine.py     # Multi-style Gemini teaching, 5-style comparison & assessment engine
├── orchestrator.py       # LangGraph StateGraph orchestrating all agents + HITL triggers
├── test_suite.py         # Automated unit & integration tests (DB, RAG, API, HITL, styles)
├── test_adaptation.py    # Multi-style & comprehension state verification script
├── requirements.txt      # Python dependencies
├── run.bat               # Windows quick launcher
└── .env                  # GEMINI_API_KEY & GEMINI_MODEL configuration
```

---

## Running Locally

1. Navigate to the project folder:
   ```powershell
   cd C:\Users\bhalk\.gemini\antigravity\scratch\teaching-agent-multistyle
   ```
2. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Run automated tests:
   ```powershell
   python -u test_suite.py
   python -u test_adaptation.py
   ```
4. Launch the application:
   ```powershell
   python -u app.py
   ```
   - **Web UI**: `http://localhost:7861`
   - **FastAPI Docs**: `http://localhost:7861/docs`

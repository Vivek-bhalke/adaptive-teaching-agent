# Personalized Adaptive Teaching Agent (V3)

An end-to-end personalized multi-student AI tutoring platform featuring:
- **Multi-Student Registration, Login & Teacher/Admin Access**:
  - Self-service student registration (Name, Email, Password, Learning Level, Preferred Style, Weekly Hours) with auto-generated unique student IDs (`stu-...`) and salted PBKDF2 password hashing in SQLite.
  - Secure individual student login & logout preserving each learner's chat history, custom topics, roadmaps, SMART goals, assessments, and progress.
  - Preserved demo personas (`Aarav Sharma`, `Maya Lin`, `Rohan Verma` — `demo123`) plus separate **Teacher / Admin** access (`teacher@demo.edu` / `teacher123`) for multi-student oversight and HITL approval/intervention.
- **Unlimited Custom Topic Selection & Dynamic Adaptive Roadmaps**:
  - Keeps all 4 predefined topics alongside an `"Enter Your Own Topic"` mode, searchable topic input, live topic suggestions while typing, and selectable learning level (`Beginner`, `Intermediate`, `Advanced`).
  - Automatically identifies subtopics, generates a level-calibrated roadmap, drafts a SMART goal & learning plan, generates assessments, extracts strengths/weaknesses/gaps, and updates learning recommendations.
- **Curriculum Mapping & RAG (with Honest Fallback)**:
  - Maps goals to Subject → Unit → Topic → Learning Objectives and retrieves relevant chunks via Gemini embeddings (`gemini-embedding-2-preview`) + hybrid lexical scoring.
  - When a custom topic has no matching pre-indexed curriculum documents, explicitly surfaces an honest non-RAG fallback notice rather than fabricating RAG matches.
- **5 Distinct Teaching Styles + All-5-Styles Comparison**: `Analogy`, `Diagram / Visual`, `Crisp Bullets`, `Examples`, and `Practice-First`.
- **Learning-Focused Feedback & LangGraph + HITL Orchestration**: Tracks conceptual growth (`Improving`, `Consolidating`, `Struggling`) with zero points or streaks, and queues Teacher HITL review for learning plans and low-mastery interventions.

---

## Project Structure

```text
teaching-agent-multistyle/
├── app.py                # FastAPI REST API + mounted Gradio 6 multi-tab UI (port 7861 / $PORT)
├── database.py           # SQLite persistence, PBKDF2 auth, registration & 3 preserved demo personas
├── curriculum_rag.py     # Curriculum catalog mapping, topic suggestions & honest-fallback RAG
├── planner.py            # SMART goal validator + auto-recalculating learning plan generator
├── teacher_engine.py     # Multi-style Gemini teaching, custom topic roadmaps & assessments
├── orchestrator.py       # LangGraph StateGraph orchestrating all agents + HITL gates
├── test_suite.py         # Automated unit & integration tests (Auth, Custom Topics, RAG, HITL, API)
├── test_adaptation.py    # Multi-style & comprehension state verification script
├── render.yaml           # Render Web Service Blueprint
├── Procfile              # PaaS/Render start command
├── requirements.txt      # Python dependencies
└── .env.example          # Environment variable template
```

---

## Running Locally

1. Navigate to the project folder:
   ```powershell
   cd C:\Users\bhalk\.gemini\antigravity\scratch\teaching-agent-multistyle
   ```
2. Install dependencies:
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

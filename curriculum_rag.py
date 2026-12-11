"""
Curriculum Mapping & Retrieval-Augmented Generation (RAG) Engine.
Maps student SMART goals to Subject -> Unit -> Topic -> Learning Objectives,
and retrieves relevant curriculum chunks using Gemini embeddings (with local caching
and lexical similarity fallback).
"""

import json
import math
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

VECTOR_CACHE_PATH = Path(__file__).resolve().parent / "curriculum_vectors.json"

CURRICULUM_CATALOG: list[dict[str, Any]] = [
    # --- Computer Science: Recursion in Programming ---
    {
        "chunk_id": "cs-rec-01",
        "subject": "Computer Science",
        "unit": "Unit 2: Recursive Problem Solving",
        "topic": "Recursion in Programming",
        "learning_objective": "LO-CS-2.1: Define base cases and termination conditions to prevent infinite recursion",
        "difficulty": "Beginner",
        "keywords": ["base case", "termination", "stop", "infinite loop", "stack overflow", "crash"],
        "content": (
            "Every valid recursive function requires two parts: (1) a Base Case that returns a direct result "
            "without making another recursive call, and (2) a Recursive Step that moves the input strictly closer "
            "to the base case. Without a reachable base case, the call stack grows indefinitely until a "
            "RecursionError / Stack Overflow occurs."
        ),
    },
    {
        "chunk_id": "cs-rec-02",
        "subject": "Computer Science",
        "unit": "Unit 2: Recursive Problem Solving",
        "topic": "Recursion in Programming",
        "learning_objective": "LO-CS-2.2: Trace call stack frames during descent and unwinding",
        "difficulty": "Intermediate",
        "keywords": ["call stack", "stack frame", "unwind", "return", "trace", "memory", "LIFO"],
        "content": (
            "Each recursive call pushes a new stack frame containing local variables and the return address onto the "
            "LIFO call stack. Execution pauses at the recursive call line until the inner call resolves. Once the "
            "base case returns, frames pop one by one (stack unwinding), combining partial results back to the caller."
        ),
    },
    {
        "chunk_id": "cs-rec-03",
        "subject": "Computer Science",
        "unit": "Unit 2: Recursive Problem Solving",
        "topic": "Recursion in Programming",
        "learning_objective": "LO-CS-2.3: Compare recursion vs iteration and optimize overlapping subproblems with memoization",
        "difficulty": "Advanced",
        "keywords": ["time complexity", "memoization", "fibonacci", "tree", "tail recursion", "iteration", "space"],
        "content": (
            "Naive tree recursion (such as fibonacci(n-1) + fibonacci(n-2)) recomputes identical subproblems, "
            "causing exponential O(2^n) time complexity. Caching results (memoization) reduces this to O(n) time "
            "and O(n) stack space. Unlike iteration (O(1) space), recursion trades stack memory for structural clarity."
        ),
    },
    # --- Physics: Newton's Third Law of Motion ---
    {
        "chunk_id": "phy-n3-01",
        "subject": "Physics",
        "unit": "Unit 3: Classical Mechanics & Force Interactions",
        "topic": "Newton's Third Law of Motion",
        "learning_objective": "LO-PHY-3.1: Identify equal-magnitude, opposite-direction action-reaction force pairs",
        "difficulty": "Beginner",
        "keywords": ["action", "reaction", "equal", "opposite", "force pair", "interaction"],
        "content": (
            "Forces always occur in simultaneous interaction pairs between two distinct objects A and B: "
            "F_(A on B) = -F_(B on A). Neither force causes the other; both exist for the exact same duration "
            "with identical magnitude and opposite directions, regardless of the objects' masses."
        ),
    },
    {
        "chunk_id": "phy-n3-02",
        "subject": "Physics",
        "unit": "Unit 3: Classical Mechanics & Force Interactions",
        "topic": "Newton's Third Law of Motion",
        "learning_objective": "LO-PHY-3.2: Explain why action-reaction forces do not cancel out (different-body application)",
        "difficulty": "Intermediate",
        "keywords": ["cancel", "move", "truck", "different objects", "free body", "net force", "acceleration"],
        "content": (
            "A common misconception is that equal and opposite forces must cancel to zero motion. Forces only cancel "
            "when they act on the SAME object. In a Third Law pair, one force acts on Object A and the partner force "
            "acts on Object B. Each object's acceleration depends solely on the net force acting on ITSELF (a = F_net / m)."
        ),
    },
    {
        "chunk_id": "phy-n3-03",
        "subject": "Physics",
        "unit": "Unit 3: Classical Mechanics & Force Interactions",
        "topic": "Newton's Third Law of Motion",
        "learning_objective": "LO-PHY-3.3: Apply force-pair reasoning to unequal masses, friction, and propulsion",
        "difficulty": "Advanced",
        "keywords": ["propulsion", "rocket", "mass", "friction", "momentum", "recoil"],
        "content": (
            "During a collision or propulsion event (such as a rocket expelling exhaust gas or a swimmer pushing water), "
            "the forces on both bodies are strictly equal in magnitude, yet the lighter body experiences greater "
            "acceleration (a = F/m). Integrating equal and opposite forces over contact time yields momentum conservation."
        ),
    },
    # --- Biology: Photosynthesis & Cellular Respiration ---
    {
        "chunk_id": "bio-cell-01",
        "subject": "Biology",
        "unit": "Unit 4: Cellular Energetics",
        "topic": "Photosynthesis & Cellular Respiration",
        "learning_objective": "LO-BIO-4.1: Distinguish chloroplast photosynthesis inputs/outputs from mitochondrial respiration",
        "difficulty": "Beginner",
        "keywords": ["chloroplast", "mitochondria", "glucose", "oxygen", "CO2", "sunlight", "ATP"],
        "content": (
            "Photosynthesis occurs in chloroplasts: 6CO2 + 6H2O + Light -> C6H12O6 (glucose) + 6O2. "
            "Cellular respiration occurs primarily in mitochondria: C6H12O6 + 6O2 -> 6CO2 + 6H2O + ATP. "
            "Photosynthesis stores solar energy in glucose; respiration releases that stored chemical energy as ATP."
        ),
    },
    {
        "chunk_id": "bio-cell-02",
        "subject": "Biology",
        "unit": "Unit 4: Cellular Energetics",
        "topic": "Photosynthesis & Cellular Respiration",
        "learning_objective": "LO-BIO-4.2: Correct the misconception that plants only photosynthesize and do not respire",
        "difficulty": "Intermediate",
        "keywords": ["plants breathe", "respiration in plants", "night", "ATP", "both", "day"],
        "content": (
            "Plants perform BOTH photosynthesis and cellular respiration. While photosynthesis only runs when light "
            "is available, plants continuously perform cellular respiration 24 hours a day inside their mitochondria "
            "to convert glucose into usable ATP for cell maintenance, transport, and growth."
        ),
    },
    # --- Economics: Supply and Demand ---
    {
        "chunk_id": "econ-sd-01",
        "subject": "Economics",
        "unit": "Unit 1: Market Equilibrium & Price Signals",
        "topic": "Supply and Demand in Economics",
        "learning_objective": "LO-ECON-1.1: Distinguish movement along a curve from shifts of the supply or demand curve",
        "difficulty": "Beginner",
        "keywords": ["shift", "movement along", "curve", "price", "quantity supplied", "quantity demanded"],
        "content": (
            "A change in the good's own price causes movement ALONG an existing supply or demand curve (changing "
            "quantity demanded or supplied). Non-price determinants (input costs, technology, consumer income, "
            "expectations) SHIFT the entire curve left (decrease) or right (increase)."
        ),
    },
    {
        "chunk_id": "econ-sd-02",
        "subject": "Economics",
        "unit": "Unit 1: Market Equilibrium & Price Signals",
        "topic": "Supply and Demand in Economics",
        "learning_objective": "LO-ECON-1.2: Predict equilibrium price & quantity under supply shocks and inelastic demand",
        "difficulty": "Advanced",
        "keywords": ["supply shock", "equilibrium", "inelastic", "shortage", "surplus", "price increase"],
        "content": (
            "A negative supply shock (e.g., rising input costs) shifts the supply curve left. At the old price, "
            "quantity demanded exceeds quantity supplied (shortage), driving equilibrium price UP and equilibrium "
            "quantity DOWN. When demand is price-inelastic, the price spike is proportionally much larger."
        ),
    },
]

SUBJECT_TOPIC_MAP = {
    "Recursion in Programming": "Computer Science",
    "Newton's Third Law of Motion": "Physics",
    "Photosynthesis & Cellular Respiration": "Biology",
    "Supply and Demand in Economics": "Economics",
}


def get_curriculum_map(subject: str | None = None, topic: str | None = None) -> dict[str, Any]:
    """Return structured curriculum mapping (Subjects -> Units -> Topics -> Learning Objectives)."""
    filtered = [
        c for c in CURRICULUM_CATALOG
        if (not subject or c["subject"].lower() == subject.lower())
        and (not topic or c["topic"].lower() == topic.lower())
    ]
    if not filtered:
        filtered = CURRICULUM_CATALOG

    units: dict[str, dict[str, Any]] = {}
    for item in filtered:
        u = item["unit"]
        if u not in units:
            units[u] = {
                "subject": item["subject"],
                "unit": u,
                "topic": item["topic"],
                "objectives": [],
            }
        units[u]["objectives"].append({
            "chunk_id": item["chunk_id"],
            "learning_objective": item["learning_objective"],
            "difficulty": item["difficulty"],
        })
    return {
        "mapped_units": list(units.values()),
        "total_objectives": len(filtered),
    }


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _lexical_score(query: str, chunk: dict[str, Any]) -> float:
    tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
    if not tokens:
        return 0.0
    doc_text = " ".join([
        chunk["subject"],
        chunk["unit"],
        chunk["topic"],
        chunk["learning_objective"],
        " ".join(chunk["keywords"]),
        chunk["content"],
    ]).lower()
    doc_tokens = set(re.findall(r"[a-z0-9_]+", doc_text))
    overlap = tokens & doc_tokens
    kw_bonus = sum(1.5 for kw in chunk["keywords"] if kw.lower() in query.lower())
    return (len(overlap) / max(1, len(tokens))) + 0.15 * kw_bonus


def _get_gemini_client() -> genai.Client | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or "your_gemini_api_key" in api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def _load_or_build_vector_cache(client: genai.Client) -> dict[str, list[float]]:
    if VECTOR_CACHE_PATH.exists():
        try:
            data = json.loads(VECTOR_CACHE_PATH.read_text(encoding="utf-8"))
            if all(c["chunk_id"] in data for c in CURRICULUM_CATALOG):
                return data
        except Exception:
            pass

    embed_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2-preview")
    vectors: dict[str, list[float]] = {}
    texts = [
        f"{c['subject']} | {c['unit']} | {c['topic']} | {c['learning_objective']} | {c['content']}"
        for c in CURRICULUM_CATALOG
    ]
    res = client.models.embed_content(
        model=embed_model,
        contents=texts,
        config={"output_dimensionality": 768},
    )
    for chunk, emb in zip(CURRICULUM_CATALOG, res.embeddings):
        vectors[chunk["chunk_id"]] = list(emb.values)

    VECTOR_CACHE_PATH.write_text(json.dumps(vectors), encoding="utf-8")
    return vectors


def retrieve_curriculum_context(
    topic: str,
    goal_text: str = "",
    knowledge_gaps: list[str] | None = None,
    proficiency: str = "Beginner",
    top_k: int = 3,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    """
    Retrieve top-k curriculum chunks relevant to the student's topic, SMART goal,
    and identified knowledge gaps. Returns chunks + retrieval metadata.
    """
    gaps = knowledge_gaps or []
    query = (
        f"Topic: {topic}. SMART Goal: {goal_text}. "
        f"Proficiency: {proficiency}. "
        f"Knowledge Gaps to Address: {'; '.join(gaps) if gaps else 'General mastery'}."
    )

    retrieval_mode = "lexical_hybrid"
    vector_scores: dict[str, float] = {}

    if use_embeddings:
        client = _get_gemini_client()
        if client is not None:
            try:
                cache = _load_or_build_vector_cache(client)
                embed_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2-preview")
                q_res = client.models.embed_content(
                    model=embed_model,
                    contents=query,
                    config={"output_dimensionality": 768},
                )
                q_vec = list(q_res.embeddings[0].values)
                for c in CURRICULUM_CATALOG:
                    vector_scores[c["chunk_id"]] = _cosine_similarity(q_vec, cache[c["chunk_id"]])
                retrieval_mode = f"gemini_rag ({embed_model})"
            except Exception:
                vector_scores = {}

    scored_chunks = []
    for c in CURRICULUM_CATALOG:
        lex = _lexical_score(query, c)
        vec = vector_scores.get(c["chunk_id"], 0.0)
        topic_boost = 0.35 if c["topic"].lower() == topic.lower() else 0.0
        gap_boost = 0.0
        for g in gaps:
            g_words = set(re.findall(r"[a-z0-9_]+", g.lower()))
            c_words = set(re.findall(r"[a-z0-9_]+", (c["content"] + " " + c["learning_objective"]).lower()))
            if len(g_words & c_words) >= 2:
                gap_boost += 0.2

        final_score = (0.65 * vec + 0.35 * min(1.0, lex) + topic_boost + gap_boost) if vector_scores else (lex + topic_boost + gap_boost)
        scored_chunks.append({
            **c,
            "similarity_score": round(float(final_score), 4),
            "vector_score": round(float(vec), 4),
        })

    scored_chunks.sort(key=lambda x: x["similarity_score"], reverse=True)
    top_chunks = scored_chunks[:top_k]

    return {
        "query": query,
        "retrieval_mode": retrieval_mode,
        "mapped_subject": SUBJECT_TOPIC_MAP.get(topic, top_chunks[0]["subject"] if top_chunks else "General"),
        "chunks": top_chunks,
    }

"""
Agents package — all LangGraph agent functions and the compiled workflow graph.

Public API (re-exported for webapp.py convenience):
  graph                    — compiled LangGraph workflow
  solve_question           — solution explanation agent
  analyze_solution_image   — vision grader
  score_questions          — relevance scorer
  regenerate_question      — quality-gate regenerator
  generate_question_workflow — blueprint extractor
  generate_reference_solution — authoritative reference solver
"""

from agents.graph import graph
from agents.solver import solve_question
from agents.grader import analyze_solution_image, grade_transcript, transcribe_images, steps_from_text, decide_verdict
from agents.scorer import score_questions, regenerate_question
from agents.blueprint import generate_question_workflow, generate_reference_solution
from config.llm import openai_client, LLM_REASONING, LLM_VISION

__all__ = [
    "graph",
    "solve_question",
    "analyze_solution_image", "grade_transcript", "transcribe_images", "steps_from_text", "decide_verdict",
    "score_questions",
    "regenerate_question",
    "generate_question_workflow",
    "generate_reference_solution",
    "openai_client",
    "LLM_REASONING",
    "LLM_VISION",
]

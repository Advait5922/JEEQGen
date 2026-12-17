"""
LangGraph workflow graph.

Defines WorkflowState and assembles the four-node pipeline:
  retrieve_chunks → generate_questions → (validate_questions|latex_renderer) → latex_renderer → END

The compiled `graph` object is the primary public export.
"""

from typing import TypedDict, List, Dict

from langgraph.graph import StateGraph, END, START

from agents.retriever          import retrieve_best_chunks
from agents.question_generator import generate_questions
from agents.validator          import validate_questions
from agents.latex_renderer     import latex_renderer


# ─────────────────────────────────────────────────────────────────────────────
# Shared workflow state
# ─────────────────────────────────────────────────────────────────────────────

class WorkflowState(TypedDict):
    goal:                  str
    subject:               str
    chemistry_subsubject:  str
    topics:                List[str]
    chunks:                List[Dict]
    questions:             str
    validated_questions:   str
    rendered_questions:    str
    debug_info:            List[str]
    seen_questions:        List[str]
    weaknesses:            List[str]
    # Rich per-label weakness metadata for per-question targeting.
    weakness_targets:      List[Dict]
    # Hidden solution workflows; one entry per generated question.
    question_workflows:    List[Dict]


# ─────────────────────────────────────────────────────────────────────────────
# Routing
# ─────────────────────────────────────────────────────────────────────────────

def _should_validate(state: WorkflowState) -> str:
    """Skip validation for JEE Mains (go straight to LaTeX rendering)."""
    return "render" if state.get("goal") == "JEE Mains" else "validate"


# ─────────────────────────────────────────────────────────────────────────────
# Graph assembly
# ─────────────────────────────────────────────────────────────────────────────

_workflow = StateGraph(WorkflowState)

_workflow.add_node("retrieve_chunks",    retrieve_best_chunks)
_workflow.add_node("generate_questions", generate_questions)
_workflow.add_node("validate_questions", validate_questions)
_workflow.add_node("latex_renderer",     latex_renderer)

_workflow.add_edge(START, "retrieve_chunks")
_workflow.add_edge("retrieve_chunks", "generate_questions")
_workflow.add_conditional_edges(
    "generate_questions",
    _should_validate,
    {"validate": "validate_questions", "render": "latex_renderer"},
)
_workflow.add_edge("validate_questions", "latex_renderer")
_workflow.add_edge("latex_renderer", END)

# Compiled graph — import this in web/server.py and other callers.
graph = _workflow.compile()

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class WorkingPizza(BaseModel):
    pizza_name: Optional[str] = None
    size: Optional[str] = None
    crust: Optional[str] = None
    toppings: List[str] = Field(default_factory=list)


class PlannerDecision(BaseModel):
    intent: str = "unknown"
    should_call_tool: bool = False
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    current_order: WorkingPizza = Field(default_factory=WorkingPizza)
    missing_fields: List[str] = Field(default_factory=list)
    assistant_message: str = ""
    reasoning: str = ""


class AgentState(TypedDict, total=False):
    session_id: str
    user_message: str
    messages: List[Dict[str, str]]
    cart: List[Dict[str, Any]]
    current_order: Dict[str, Any]
    intent: str
    missing_fields: List[str]
    total: float
    total_price: float
    confirmation_status: str
    tool_calls: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
    tool_name: str
    tool_args: Dict[str, Any]
    should_call_tool: bool
    needs_clarification: bool
    clarification_prompt: str
    planner: Dict[str, Any]
    planner_error: str
    final_response: str


def create_initial_state(session_id: str) -> AgentState:
    return AgentState(
        session_id=session_id,
        user_message="",
        messages=[],
        cart=[],
        current_order={},
        intent="unknown",
        missing_fields=[],
        total=0.0,
        total_price=0.0,
        confirmation_status="pending",
        tool_calls=[],
        tool_results=[],
        should_call_tool=False,
        needs_clarification=False,
        clarification_prompt="",
        planner={},
        planner_error="",
        final_response="",
    )

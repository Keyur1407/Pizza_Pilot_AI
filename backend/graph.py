from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import re
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from .config import get_settings, validate_settings
from .menu import (
    CRUST_ALIASES,
    PIZZA_PRICES,
    SIZE_ALIASES,
    TOPPING_PRICES,
    invalid_toppings,
    is_valid_crust,
    is_valid_pizza,
    is_valid_size,
    normalize_text,
)
from .state import AgentState, PlannerDecision
from .tools import (
    add_to_cart,
    calculate_total,
    cancel_order,
    confirm_order,
    get_menu,
    remove_from_cart,
)
from .utils import (
    format_cart,
    planner_system_prompt,
    response_system_prompt,
    serialize_tool_result,
    state_messages_to_langchain,
)


@lru_cache(maxsize=1)
def _build_llm() -> ChatGroq:
    settings = get_settings()
    validate_settings(settings)
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.model_name,
        temperature=settings.temperature,
        streaming=True,
    )


@lru_cache(maxsize=1)
def _build_planner_base_llm() -> ChatGroq:
    settings = get_settings()
    validate_settings(settings)
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.model_name,
        temperature=settings.temperature,
        streaming=False,
    )


@lru_cache(maxsize=1)
def _planner_llm() -> Any:
    return _build_planner_base_llm().with_structured_output(PlannerDecision)


INTENT_ALIASES = {
    "add_to_cart": "add_to_cart",
    "add": "add_to_cart",
    "modify_current": "modify_current",
    "modify": "modify_current",
    "remove_from_cart": "remove_from_cart",
    "remove": "remove_from_cart",
    "show_cart": "show_cart",
    "cart": "show_cart",
    "get_menu": "get_menu",
    "menu": "get_menu",
    "checkout": "checkout",
    "confirm_order": "confirm_order",
    "confirm": "confirm_order",
    "cancel_order": "cancel_order",
    "cancel": "cancel_order",
    "unknown": "unknown",
}

TOOL_ALIASES = {
    "get_menu": "get_menu",
    "add_to_cart": "add_to_cart",
    "calculate_total": "calculate_total",
    "remove_from_cart": "remove_from_cart",
    "confirm_order": "confirm_order",
    "cancel_order": "cancel_order",
}


def _normalize_intent(intent: str) -> str:
    return INTENT_ALIASES.get(normalize_text(intent), "unknown")


def _normalize_tool_name(tool_name: str) -> str:
    return TOOL_ALIASES.get(normalize_text(tool_name), "")


def _extract_order_from_text(user_text: str) -> Dict[str, Any]:
    text = normalize_text(user_text)
    order: Dict[str, Any] = {"toppings": []}

    for pizza_name in PIZZA_PRICES.keys():
        if pizza_name in text:
            order["pizza_name"] = pizza_name
            break

    for alias, normalized in SIZE_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", text):
            order["size"] = normalized
            break

    for alias, normalized in CRUST_ALIASES.items():
        if alias in text:
            order["crust"] = normalized
            break

    toppings: List[str] = []
    for topping in TOPPING_PRICES.keys():
        if topping in text:
            toppings.append(topping)
    if toppings:
        order["toppings"] = toppings

    return order


def _fallback_plan(state: AgentState) -> PlannerDecision:
    user_text = normalize_text(state.get("user_message", ""))
    current_order = _extract_order_from_text(user_text)
    existing_order = state.get("current_order", {})

    if any(word in user_text for word in ["cancel order", "cancel"]):
        return PlannerDecision(intent="cancel_order", should_call_tool=True, tool_name="cancel_order")

    if any(word in user_text for word in ["confirm", "place order"]):
        return PlannerDecision(intent="confirm_order", should_call_tool=True, tool_name="confirm_order")

    if "menu" in user_text:
        return PlannerDecision(intent="get_menu", should_call_tool=True, tool_name="get_menu")

    if any(word in user_text for word in ["show cart", "view cart", "cart"]):
        return PlannerDecision(intent="show_cart", should_call_tool=True, tool_name="calculate_total")

    if any(word in user_text for word in ["checkout", "total"]):
        return PlannerDecision(intent="checkout", should_call_tool=True, tool_name="calculate_total")

    if "remove" in user_text:
        match = re.search(r"\b(\d+)\b", user_text)
        args: Dict[str, Any] = {}
        if match:
            args["index"] = int(match.group(1))
        return PlannerDecision(
            intent="remove_from_cart",
            should_call_tool=bool(args),
            tool_name="remove_from_cart" if args else None,
            tool_args=args,
        )

    # Partial follow-up updates the in-progress order.
    if existing_order and any(word in user_text for word in ["add", "extra", "make", "with", "crust"]):
        return PlannerDecision(
            intent="modify_current",
            should_call_tool=False,
            current_order=current_order,
            assistant_message="Please share any remaining pizza details.",
        )

    if any(word in user_text for word in ["pizza", "margherita", "pepperoni", "veggie", "bbq chicken", "want"]):
        return PlannerDecision(
            intent="add_to_cart",
            should_call_tool=False,
            current_order=current_order,
            assistant_message="Got it. Please share missing pizza details if any.",
        )

    return PlannerDecision(
        intent="unknown",
        should_call_tool=False,
        assistant_message="I can help with pizza orders. Tell me what pizza you want.",
    )


def _merge_orders(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(existing or {})
    for key, value in (incoming or {}).items():
        if value is None:
            continue
        if key == "toppings" and isinstance(value, list):
            merged[key] = value
        elif value != "":
            merged[key] = value
    merged.setdefault("toppings", [])
    return merged


def planner_node(state: AgentState) -> AgentState:
    history = state_messages_to_langchain(state.get("messages", []))
    cart_snapshot = format_cart(state.get("cart", []))
    current_order = state.get("current_order", {})

    context_msg = HumanMessage(
        content=(
            "Conversation context and state:\n"
            f"Current cart:\n{cart_snapshot}\n\n"
            f"Current working pizza: {current_order}\n"
            f"Latest user message: {state.get('user_message', '')}"
        )
    )

    planner_error = ""
    try:
        decision: PlannerDecision = _planner_llm().invoke(
            [SystemMessage(content=planner_system_prompt()), *history, context_msg]
        )
    except Exception as exc:
        planner_error = str(exc)
        decision = _fallback_plan(state)

    normalized_intent = _normalize_intent(decision.intent)
    normalized_tool = _normalize_tool_name(decision.tool_name or "")

    order_payload = decision.current_order.model_dump(exclude_none=True)

    return {
        "intent": normalized_intent,
        "planner": decision.model_dump(),
        "tool_name": normalized_tool,
        "tool_args": decision.tool_args,
        "should_call_tool": decision.should_call_tool,
        "missing_fields": decision.missing_fields,
        "current_order": _merge_orders(state.get("current_order", {}), order_payload),
        "needs_clarification": False,
        "clarification_prompt": decision.assistant_message,
        "planner_error": planner_error,
    }


def validation_node(state: AgentState) -> AgentState:
    intent = state.get("intent", "unknown")
    tool_name = state.get("tool_name", "")
    tool_args = dict(state.get("tool_args", {}))
    current_order = dict(state.get("current_order", {}))

    missing_fields: List[str] = []
    clarification_notes: List[str] = []
    should_call_tool = state.get("should_call_tool", False)

    if intent in {"add_to_cart", "modify_current"}:
        current_order = _merge_orders(current_order, tool_args)
        for required in ["pizza_name", "size", "crust"]:
            if not current_order.get(required):
                missing_fields.append(required)

        if current_order.get("pizza_name") and not is_valid_pizza(current_order["pizza_name"]):
            clarification_notes.append("pizza_name is not on the menu")
        if current_order.get("size") and not is_valid_size(current_order["size"]):
            clarification_notes.append("size must be small, medium, or large")
        if current_order.get("crust") and not is_valid_crust(current_order["crust"]):
            clarification_notes.append("crust must be thin, hand-tossed, or stuffed")

        bad_toppings = invalid_toppings(current_order.get("toppings", []))
        if bad_toppings:
            clarification_notes.append(
                f"invalid toppings: {', '.join(bad_toppings)}"
            )

        if missing_fields or clarification_notes:
            should_call_tool = False
            tool_name = ""
            tool_args = {}
        else:
            should_call_tool = True
            tool_name = "add_to_cart"
            tool_args = {
                "pizza_name": current_order.get("pizza_name"),
                "size": current_order.get("size"),
                "crust": current_order.get("crust"),
                "toppings": current_order.get("toppings", []),
            }

    elif intent == "remove_from_cart":
        if "index" not in tool_args:
            should_call_tool = False
            missing_fields = ["index"]
        else:
            try:
                tool_args["index"] = int(tool_args["index"])
                should_call_tool = True
                tool_name = "remove_from_cart"
            except (TypeError, ValueError):
                should_call_tool = False
                missing_fields = ["index"]
                clarification_notes.append("index must be a number")

    elif intent in {"show_cart", "checkout"}:
        should_call_tool = True
        tool_name = "calculate_total"
        tool_args = {}

    elif intent == "confirm_order":
        if not state.get("cart"):
            should_call_tool = False
            clarification_notes.append("cart is empty")
        else:
            should_call_tool = True
            tool_name = "confirm_order"

    elif intent == "cancel_order":
        should_call_tool = True
        tool_name = "cancel_order"
        tool_args = {}

    elif intent == "get_menu":
        should_call_tool = True
        tool_name = "get_menu"
        tool_args = {}

    else:
        should_call_tool = False

    needs_clarification = bool(missing_fields or clarification_notes)
    clarification_prompt = state.get("clarification_prompt", "")

    if needs_clarification:
        notes = []
        if missing_fields:
            notes.append(f"missing fields: {', '.join(missing_fields)}")
        if clarification_notes:
            notes.append("; ".join(clarification_notes))
        joined = "; ".join(notes)
        clarification_prompt = (
            f"I need a bit more info before I proceed: {joined}. "
            "Please provide the missing details."
        )

    if intent == "unknown" and not needs_clarification and not clarification_prompt:
        clarification_prompt = (
            "I can help you order pizza, show menu, edit cart, or checkout. "
            "What would you like to do?"
        )

    return {
        "current_order": current_order,
        "missing_fields": missing_fields,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "should_call_tool": should_call_tool,
        "needs_clarification": needs_clarification,
        "clarification_prompt": clarification_prompt,
    }


def tool_execution_node(state: AgentState) -> AgentState:
    tool_name = state.get("tool_name", "")
    tool_args = state.get("tool_args", {})
    cart = list(state.get("cart", []))

    if not state.get("should_call_tool") or not tool_name:
        return {}

    tool_call_record = {
        "tool_name": tool_name,
        "tool_args": tool_args,
        "called_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    if tool_name == "get_menu":
        result = get_menu()
    elif tool_name == "add_to_cart":
        result = add_to_cart(**tool_args)
        if result.success:
            cart.append(result.data["item"])
    elif tool_name == "calculate_total":
        result = calculate_total(cart=cart)
    elif tool_name == "remove_from_cart":
        result = remove_from_cart(index=int(tool_args.get("index", -1)), cart=cart)
        if result.success:
            del cart[result.data["removed_index"]]
    elif tool_name == "confirm_order":
        result = confirm_order(cart=cart)
    elif tool_name == "cancel_order":
        result = cancel_order()
        if result.success:
            cart = []
    else:
        raise ValueError(f"Unsupported tool: {tool_name}")

    tool_results = list(state.get("tool_results", []))
    tool_calls = list(state.get("tool_calls", []))
    tool_calls.append(tool_call_record)
    tool_results.append(result.model_dump())

    confirmation_status = state.get("confirmation_status", "pending")
    if tool_name == "confirm_order" and result.success:
        confirmation_status = "confirmed"
    elif tool_name == "cancel_order" and result.success:
        confirmation_status = "cancelled"

    return {
        "cart": cart,
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "confirmation_status": confirmation_status,
    }


def cart_update_node(state: AgentState) -> AgentState:
    cart = list(state.get("cart", []))
    totals = calculate_total(cart)

    updates: Dict[str, Any] = {
        "total": 0.0,
        "total_price": 0.0,
    }

    if totals.success:
        updates["total"] = float(totals.data.get("total", 0.0))
        updates["total_price"] = float(totals.data.get("total", 0.0))

    # Once a pizza is added successfully, clear the working order draft.
    if state.get("tool_name") == "add_to_cart" and state.get("tool_results"):
        last_result = state["tool_results"][-1]
        if last_result.get("success"):
            updates["current_order"] = {}

    return updates


def _fallback_response_text(state: AgentState, last_tool_result: Dict[str, Any]) -> str:
    if state.get("needs_clarification"):
        return state.get("clarification_prompt", "Please provide more details.")

    if last_tool_result:
        message = last_tool_result.get("message", "Done.")
        if last_tool_result.get("tool_name") == "calculate_total" and last_tool_result.get("data"):
            total = float(last_tool_result["data"].get("total", 0.0))
            return f"{message} Your current total is ${total:.2f}."
        return message

    intent = state.get("intent", "unknown")
    if intent == "show_cart":
        return f"Here is your cart:\n{format_cart(state.get('cart', []))}"
    if intent in {"add_to_cart", "modify_current"} and state.get("missing_fields"):
        missing = ", ".join(state["missing_fields"])
        return f"Please provide: {missing}."

    planner_error = state.get("planner_error", "")
    if planner_error:
        return (
            "I hit an LLM planning issue. Please confirm your Groq setup, then retry. "
            "For now, tell me pizza, size, and crust in one line."
        )

    return "How can I help with your pizza order?"


def final_response_node(state: AgentState) -> AgentState:
    last_tool_result = state.get("tool_results", [])[-1] if state.get("tool_results") else {}

    prompt = (
        f"Intent: {state.get('intent', 'unknown')}\n"
        f"Needs clarification: {state.get('needs_clarification', False)}\n"
        f"Clarification prompt: {state.get('clarification_prompt', '')}\n"
        f"Last tool result: {serialize_tool_result(last_tool_result)}\n"
        f"Cart snapshot:\n{format_cart(state.get('cart', []))}\n"
        f"Total price: ${state.get('total_price', 0.0):.2f}\n"
        f"Confirmation status: {state.get('confirmation_status', 'pending')}\n"
        f"Planner error: {state.get('planner_error', '')}\n"
        f"Latest user message: {state.get('user_message', '')}"
    )

    try:
        response = _build_llm().invoke(
            [
                SystemMessage(content=response_system_prompt()),
                HumanMessage(content=prompt),
            ]
        )
        response_text = str(response.content)
    except Exception:
        response_text = _fallback_response_text(state, last_tool_result)

    messages = list(state.get("messages", []))
    messages.append({"role": "assistant", "content": response_text})

    return {
        "messages": messages,
        "final_response": response_text,
    }


def route_from_validation(state: AgentState) -> str:
    if state.get("needs_clarification"):
        return "final_response"
    if state.get("should_call_tool"):
        return "tool_execution"
    return "final_response"


def build_graph() -> Any:
    workflow = StateGraph(AgentState)

    # 1) Planner extracts intent and proposes tool calls.
    workflow.add_node("planner", planner_node)
    # 2) Validation checks missing/invalid fields and decides path.
    workflow.add_node("validation", validation_node)
    # 3) Tool execution performs business actions and updates state.
    workflow.add_node("tool_execution", tool_execution_node)
    # 4) Cart update recomputes totals and tidies working order.
    workflow.add_node("cart_update", cart_update_node)
    # 5) Final response reflects on state/tool result and replies.
    workflow.add_node("final_response", final_response_node)

    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "validation")

    workflow.add_conditional_edges(
        "validation",
        route_from_validation,
        {
            "tool_execution": "tool_execution",
            "final_response": "final_response",
        },
    )

    # After tools run, loop back to an LLM node (final_response) for reflection.
    workflow.add_edge("tool_execution", "cart_update")
    workflow.add_edge("cart_update", "final_response")
    workflow.add_edge("final_response", END)

    return workflow.compile()


agent_graph = build_graph()

from __future__ import annotations

import json
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .menu import get_full_menu


def state_messages_to_langchain(messages: List[Dict[str, str]]) -> List[Any]:
    converted: List[Any] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "assistant":
            converted.append(AIMessage(content=content))
        elif role == "system":
            converted.append(SystemMessage(content=content))
        else:
            converted.append(HumanMessage(content=content))
    return converted


def format_cart(cart: List[Dict[str, Any]]) -> str:
    if not cart:
        return "Cart is empty."

    lines = []
    for idx, item in enumerate(cart):
        toppings = ", ".join(item.get("toppings", [])) or "no extra toppings"
        lines.append(
            (
                f"{idx}. {item.get('size', 'n/a')} {item.get('pizza_name', 'pizza')} "
                f"({item.get('crust', 'n/a')} crust), toppings: {toppings}, "
                f"price: ${item.get('total_price', 0.0):.2f}"
            )
        )
    return "\n".join(lines)


def planner_system_prompt() -> str:
    menu_json = json.dumps(get_full_menu(), indent=2)
    return (
        "You are a pizza ordering planner in an agentic workflow. "
        "Analyze the user message and return structured planning output only.\n"
        "Rules:\n"
        "1. Extract intent and tool call needs.\n"
        "2. If user provides partial pizza details, fill current_order with known fields.\n"
        "3. If this turn updates the current pizza (e.g., 'add extra cheese', 'make it thin crust'), use intent=modify_current.\n"
        "4. For cart removal, capture a zero-based index in tool_args.index if user provides one.\n"
        "5. For show cart, set intent=show_cart and should_call_tool=true with tool_name=calculate_total.\n"
        "6. For checkout, set intent=checkout and should_call_tool=true with tool_name=calculate_total.\n"
        "7. For confirm, set intent=confirm_order and should_call_tool=true with tool_name=confirm_order.\n"
        "8. For cancel, set intent=cancel_order and should_call_tool=true with tool_name=cancel_order.\n"
        "Menu:\n"
        f"{menu_json}"
    )


def response_system_prompt() -> str:
    return (
        "You are a helpful pizza ordering assistant. "
        "Respond clearly and briefly. "
        "If clarification is needed, ask only for missing fields. "
        "If tool execution succeeded, summarize result and next step."
    )


def serialize_tool_result(result: Dict[str, Any]) -> str:
    try:
        return json.dumps(result, indent=2)
    except Exception:
        return str(result)

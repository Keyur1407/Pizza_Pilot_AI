from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from .menu import (
    calculate_pizza_price,
    get_full_menu,
    invalid_toppings,
    is_valid_crust,
    is_valid_pizza,
    is_valid_size,
    normalize_crust,
    normalize_size,
    normalize_text,
    normalize_toppings,
)


class ToolResult(BaseModel):
    success: bool
    tool_name: str
    message: str
    data: Dict[str, Any] = Field(default_factory=dict)


class AddToCartInput(BaseModel):
    pizza_name: str
    size: str
    crust: str
    toppings: List[str] = Field(default_factory=list)


class RemoveFromCartInput(BaseModel):
    index: int


class CalculateTotalInput(BaseModel):
    cart: List[Dict[str, Any]]


class ConfirmOrderInput(BaseModel):
    cart: List[Dict[str, Any]]


def get_menu() -> ToolResult:
    return ToolResult(
        success=True,
        tool_name="get_menu",
        message="Fetched menu successfully.",
        data={"menu": get_full_menu()},
    )


def add_to_cart(pizza_name: str, size: str, crust: str, toppings: Optional[List[str]] = None) -> ToolResult:
    try:
        payload = AddToCartInput(
            pizza_name=pizza_name,
            size=size,
            crust=crust,
            toppings=toppings or [],
        )
    except ValidationError as exc:
        return ToolResult(
            success=False,
            tool_name="add_to_cart",
            message="Invalid input for add_to_cart.",
            data={"error": str(exc)},
        )

    normalized_pizza = normalize_text(payload.pizza_name)
    normalized_size = normalize_size(payload.size)
    normalized_crust = normalize_crust(payload.crust)
    normalized_toppings = normalize_toppings(payload.toppings)

    missing_fields: List[str] = []
    if not normalized_pizza:
        missing_fields.append("pizza_name")
    if not normalized_size:
        missing_fields.append("size")
    if not normalized_crust:
        missing_fields.append("crust")

    if missing_fields:
        return ToolResult(
            success=False,
            tool_name="add_to_cart",
            message="Missing required order fields.",
            data={"missing_fields": missing_fields},
        )

    if not is_valid_pizza(normalized_pizza):
        return ToolResult(
            success=False,
            tool_name="add_to_cart",
            message=f"Unknown pizza: {normalized_pizza}",
            data={"field": "pizza_name"},
        )

    if not is_valid_size(normalized_size):
        return ToolResult(
            success=False,
            tool_name="add_to_cart",
            message=f"Unknown size: {normalized_size}",
            data={"field": "size"},
        )

    if not is_valid_crust(normalized_crust):
        return ToolResult(
            success=False,
            tool_name="add_to_cart",
            message=f"Unknown crust: {normalized_crust}",
            data={"field": "crust"},
        )

    invalid = invalid_toppings(normalized_toppings)
    if invalid:
        return ToolResult(
            success=False,
            tool_name="add_to_cart",
            message="Some toppings are not on the menu.",
            data={"field": "toppings", "invalid_toppings": invalid},
        )

    unit_price = calculate_pizza_price(
        pizza_name=normalized_pizza,
        size=normalized_size,
        crust=normalized_crust,
        toppings=normalized_toppings,
    )

    item = {
        "item_id": str(uuid4())[:8],
        "pizza_name": normalized_pizza,
        "size": normalized_size,
        "crust": normalized_crust,
        "toppings": normalized_toppings,
        "quantity": 1,
        "unit_price": unit_price,
        "total_price": unit_price,
    }

    return ToolResult(
        success=True,
        tool_name="add_to_cart",
        message="Pizza added to cart.",
        data={"item": item},
    )


def calculate_total(cart: List[Dict[str, Any]]) -> ToolResult:
    try:
        payload = CalculateTotalInput(cart=cart)
    except ValidationError as exc:
        return ToolResult(
            success=False,
            tool_name="calculate_total",
            message="Invalid cart for calculate_total.",
            data={"error": str(exc)},
        )

    subtotal = round(sum(float(item.get("total_price", 0.0)) for item in payload.cart), 2)
    tax = round(subtotal * 0.08, 2)
    total = round(subtotal + tax, 2)

    return ToolResult(
        success=True,
        tool_name="calculate_total",
        message="Calculated cart total.",
        data={"subtotal": subtotal, "tax": tax, "total": total},
    )


def remove_from_cart(index: int, cart: Optional[List[Dict[str, Any]]] = None) -> ToolResult:
    try:
        payload = RemoveFromCartInput(index=index)
    except ValidationError as exc:
        return ToolResult(
            success=False,
            tool_name="remove_from_cart",
            message="Invalid input for remove_from_cart.",
            data={"error": str(exc)},
        )

    working_cart = cart or []
    if payload.index < 0 or payload.index >= len(working_cart):
        return ToolResult(
            success=False,
            tool_name="remove_from_cart",
            message="Cart index out of range.",
            data={"cart_size": len(working_cart)},
        )

    removed_item = working_cart[payload.index]
    return ToolResult(
        success=True,
        tool_name="remove_from_cart",
        message="Removed item from cart.",
        data={"removed_item": removed_item, "removed_index": payload.index},
    )


def confirm_order(cart: List[Dict[str, Any]]) -> ToolResult:
    try:
        payload = ConfirmOrderInput(cart=cart)
    except ValidationError as exc:
        return ToolResult(
            success=False,
            tool_name="confirm_order",
            message="Invalid cart for confirm_order.",
            data={"error": str(exc)},
        )

    if not payload.cart:
        return ToolResult(
            success=False,
            tool_name="confirm_order",
            message="Cannot confirm an empty cart.",
            data={},
        )

    order_id = f"PZA-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{str(uuid4())[:6].upper()}"
    return ToolResult(
        success=True,
        tool_name="confirm_order",
        message="Order confirmed.",
        data={
            "order_id": order_id,
            "confirmed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def cancel_order() -> ToolResult:
    return ToolResult(
        success=True,
        tool_name="cancel_order",
        message="Order cancelled and cart cleared.",
        data={"cancelled": True},
    )

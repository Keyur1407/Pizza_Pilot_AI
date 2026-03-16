from __future__ import annotations

from copy import deepcopy
from typing import Dict, List

PIZZA_PRICES: Dict[str, Dict[str, float]] = {
    "margherita": {"small": 8.0, "medium": 10.0, "large": 12.0},
    "pepperoni": {"small": 9.0, "medium": 11.5, "large": 14.0},
    "veggie": {"small": 8.5, "medium": 11.0, "large": 13.5},
    "bbq chicken": {"small": 10.0, "medium": 13.0, "large": 15.5},
}

CRUST_PRICES: Dict[str, float] = {
    "thin": 0.0,
    "hand-tossed": 1.0,
    "stuffed": 2.5,
}

TOPPING_PRICES: Dict[str, float] = {
    "extra cheese": 1.5,
    "mushrooms": 1.0,
    "olives": 1.0,
    "jalapenos": 1.0,
    "onions": 0.8,
    "paneer": 1.8,
    "chicken": 2.0,
    "pepperoni": 2.2,
}

SIZE_ALIASES = {
    "sm": "small",
    "small": "small",
    "md": "medium",
    "medium": "medium",
    "lg": "large",
    "large": "large",
}

CRUST_ALIASES = {
    "thin": "thin",
    "thin crust": "thin",
    "hand tossed": "hand-tossed",
    "hand-tossed": "hand-tossed",
    "stuffed": "stuffed",
    "stuffed crust": "stuffed",
}


def normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def normalize_size(size: str) -> str:
    key = normalize_text(size)
    return SIZE_ALIASES.get(key, key)


def normalize_crust(crust: str) -> str:
    key = normalize_text(crust)
    return CRUST_ALIASES.get(key, key)


def normalize_toppings(toppings: List[str]) -> List[str]:
    return [normalize_text(t) for t in toppings if normalize_text(t)]


def is_valid_pizza(name: str) -> bool:
    return normalize_text(name) in PIZZA_PRICES


def is_valid_size(size: str) -> bool:
    return normalize_size(size) in {"small", "medium", "large"}


def is_valid_crust(crust: str) -> bool:
    return normalize_crust(crust) in CRUST_PRICES


def invalid_toppings(toppings: List[str]) -> List[str]:
    invalid = []
    for topping in normalize_toppings(toppings):
        if topping not in TOPPING_PRICES:
            invalid.append(topping)
    return invalid


def calculate_pizza_price(pizza_name: str, size: str, crust: str, toppings: List[str]) -> float:
    normalized_pizza = normalize_text(pizza_name)
    normalized_size = normalize_size(size)
    normalized_crust = normalize_crust(crust)
    normalized_toppings = normalize_toppings(toppings)

    base_price = PIZZA_PRICES[normalized_pizza][normalized_size]
    crust_price = CRUST_PRICES[normalized_crust]
    toppings_price = sum(TOPPING_PRICES[t] for t in normalized_toppings)
    return round(base_price + crust_price + toppings_price, 2)


def get_full_menu() -> Dict[str, Dict[str, float]]:
    return {
        "pizzas": deepcopy(PIZZA_PRICES),
        "crusts": deepcopy(CRUST_PRICES),
        "toppings": deepcopy(TOPPING_PRICES),
    }

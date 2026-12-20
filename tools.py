"""Local Python tools that Gemini can request during ticket triage.

Gemini never executes these functions directly. Instead, Gemini emits a
structured function-call request, and our Python code validates the inputs,
runs the matching function from TOOL_REGISTRY, and returns the result dict.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from orders import ORDERS

# Valid IDs look like ORD-1001 (letters/digits prefix optional, here ORD-####).
ORDER_ID_PATTERN = re.compile(r"^ORD-\d{4}$")


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up a fictional order by its order ID.

    Args:
        order_id: The customer's order ID (for example, "ORD-1001").

    Returns:
        A JSON-serializable dictionary describing either:
        - The matching order details when found (`found: True`)
        - An honest not-found response when unknown (`found: False`)
        - An error message when the input is invalid (`error: ...`)
    """
    # 1. Validate type so unexpected values never crash the lookup.
    if not isinstance(order_id, str):
        return {
            "found": False,
            "order_id": None,
            "error": "Invalid order ID: expected a text string like 'ORD-1001'.",
        }

    # 2. Normalize whitespace and casing (e.g., " ord-1001 " -> "ORD-1001").
    normalized_id = order_id.strip().upper()
    if not normalized_id:
        return {
            "found": False,
            "order_id": "",
            "error": "Invalid order ID: order ID cannot be empty.",
        }

    if not ORDER_ID_PATTERN.match(normalized_id):
        return {
            "found": False,
            "order_id": normalized_id,
            "error": (
                f"Invalid order ID format: '{normalized_id}'. "
                "Expected format is 'ORD-XXXX' (for example, 'ORD-1001')."
            ),
        }

    # 3. Look up the order in our hardcoded dataset without inventing data.
    order = ORDERS.get(normalized_id)
    if order is None:
        return {
            "found": False,
            "order_id": normalized_id,
            "message": f"No order was found with ID '{normalized_id}'.",
        }

    return {
        "found": True,
        "order_id": order["order_id"],
        "customer_name": order["customer_name"],
        "status": order["status"],
        "estimated_delivery": order["estimated_delivery"],
    }


# Allowlist of functions the agent is permitted to invoke.
# Checking this registry protects against unexpected or hallucinated tool names.
TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
}

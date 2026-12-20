"""Fictional order dataset for TicketPilot.

This module stores 6 hardcoded sample orders so beginners can explore
LLM tool calling without setting up a database.
"""

from __future__ import annotations

from typing import TypedDict


class OrderRecord(TypedDict):
    """Schema describing a single fictional order."""

    order_id: str
    customer_name: str
    status: str
    estimated_delivery: str


# Keys are normalized uppercase order IDs for fast dictionary lookups.
ORDERS: dict[str, OrderRecord] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer_name": "Aarav Sharma",
        "status": "Shipped",
        "estimated_delivery": "2026-12-23",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer_name": "Maya Patel",
        "status": "Out for Delivery",
        "estimated_delivery": "2026-12-20",
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer_name": "Daniel Kim",
        "status": "Processing",
        "estimated_delivery": "2026-12-27",
    },
    "ORD-1004": {
        "order_id": "ORD-1004",
        "customer_name": "Sofia Alvarez",
        "status": "Delivered",
        "estimated_delivery": "2026-12-16",
    },
    "ORD-1005": {
        "order_id": "ORD-1005",
        "customer_name": "Liam O'Connor",
        "status": "Delayed",
        "estimated_delivery": "2026-12-29",
    },
    "ORD-1006": {
        "order_id": "ORD-1006",
        "customer_name": "Neha Reddy",
        "status": "Cancelled",
        "estimated_delivery": "Not applicable (order cancelled)",
    },
}

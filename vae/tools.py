"""The agent's one tool: looking up an order in the customer's order system."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path


class OrderSystem:
    def __init__(self, path: Path):
        with open(path, newline="") as f:
            self.orders = {row["order_id"]: row for row in csv.DictReader(f)}

    def lookup(self, order_id: str) -> dict:
        """Return the order, or {'error': ...}. Dates are spoken-friendly ('December 4')."""
        order_id = "".join(ch for ch in str(order_id) if ch.isdigit())
        row = self.orders.get(order_id)
        if row is None:
            return {"error": f"No order found with number {order_id or '(none)'}."}
        out = {"order_id": order_id, "status": row["status"], "items": row["items"]}
        if row["carrier"]:
            out["carrier"] = row["carrier"]
        for key in ("ship_date", "eta"):
            if row[key]:
                d = date.fromisoformat(row[key])
                out[key] = f"{d.strftime('%B')} {d.day}"
        return out


TOOLS_SPEC = [
    {
        "name": "lookup_order",
        "description": (
            "Look up an order by its 5-digit order number. Returns status (processing, "
            "shipped, delivered, cancelled), carrier, ship date and estimated delivery date."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "5-digit order number, digits only"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "transfer_to_human",
        "description": "Transfer the caller to a human specialist. Use when company policy requires it.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string", "description": "Short reason for the transfer"}},
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
]

"""Automated tests for TicketPilot.

These tests verify both local tool behavior and the exact manual Gemini
function-calling orchestration loop using unittest.mock (so they run fast,
deterministically, and without requiring a live API key or incurring cost).
"""

from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors, types

import gemini_client
import main as cli_main
from orders import ORDERS
from tools import lookup_order_status


def _make_function_call_response(
    name: str,
    args: dict[str, object],
    *,
    thought_signature: bytes = b"sig-123",
) -> SimpleNamespace:
    """Build a realistic mock Gemini response requesting a function call."""
    fc = types.FunctionCall(name=name, args=args)
    model_part = types.Part(function_call=fc, thought_signature=thought_signature)
    model_content = types.Content(role="model", parts=[model_part])
    candidate = SimpleNamespace(content=model_content)
    return SimpleNamespace(
        function_calls=[fc],
        candidates=[candidate],
        text=None,
    )


def _make_text_response(text: str) -> SimpleNamespace:
    """Build a realistic mock Gemini response containing plain text."""
    return SimpleNamespace(
        function_calls=[],
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text)],
                )
            )
        ],
        text=text,
    )


class FakeModels:
    """Test double for `client.models` that records call order and arguments."""

    def __init__(self, responses: list[object], call_log: list[str] | None = None) -> None:
        self._responses = list(responses)
        self.call_log = call_log if call_log is not None else []
        self.recorded_requests: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> object:
        self.call_log.append(f"gemini_call_{len(self.recorded_requests) + 1}")
        self.recorded_requests.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class FakeClient:
    """Minimal test double matching the `genai.Client` interface we use."""

    def __init__(self, models: FakeModels) -> None:
        self.models = models


class TestOrdersAndTool(unittest.TestCase):
    """Tests for orders.py and tools.lookup_order_status."""

    def test_dataset_has_six_complete_orders(self) -> None:
        self.assertEqual(len(ORDERS), 6)
        required_keys = {"order_id", "customer_name", "status", "estimated_delivery"}
        for order_id, record in ORDERS.items():
            self.assertEqual(order_id, record["order_id"])
            self.assertTrue(required_keys.issubset(record.keys()))

    def test_known_order_lookup(self) -> None:
        result = lookup_order_status("ORD-1001")
        self.assertTrue(result["found"])
        self.assertEqual(result["order_id"], "ORD-1001")
        self.assertEqual(result["customer_name"], "Aarav Sharma")
        self.assertEqual(result["status"], "Shipped")
        self.assertEqual(result["estimated_delivery"], "2026-12-23")

    def test_known_order_lookup_normalizes_case_and_spaces(self) -> None:
        result = lookup_order_status("  ord-1002  ")
        self.assertTrue(result["found"])
        self.assertEqual(result["order_id"], "ORD-1002")

    def test_unknown_order_lookup_is_honest(self) -> None:
        result = lookup_order_status("ORD-9999")
        self.assertFalse(result["found"])
        self.assertEqual(result["order_id"], "ORD-9999")
        self.assertNotIn("customer_name", result)
        self.assertNotIn("status", result)
        self.assertIn("message", result)

    def test_invalid_order_ids_return_error(self) -> None:
        for bad_input in ["", "   ", "INVALID-123", "ORD-12", "1234"]:
            with self.subTest(bad_input=bad_input):
                result = lookup_order_status(bad_input)
                self.assertFalse(result["found"])
                self.assertIn("error", result)

    def test_non_string_order_id_returns_error(self) -> None:
        result = lookup_order_status(1001)  # type: ignore[arg-type]
        self.assertFalse(result["found"])
        self.assertIn("error", result)


class TestGeminiFunctionCalling(unittest.TestCase):
    """Tests for manual function calling, ordering, and error handling."""

    def test_missing_api_key_raises_clean_error(self) -> None:
        with (
            patch.object(gemini_client, "load_dotenv"),
            patch.dict(os.environ, {}, clear=True),
        ):
            with self.assertRaises(gemini_client.MissingAPIKeyError) as ctx:
                gemini_client.create_genai_client()
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_placeholder_api_key_treated_as_missing(self) -> None:
        placeholder = "your_gemini_api_key_here"
        with (
            patch.object(gemini_client, "load_dotenv"),
            patch.dict(os.environ, {"GEMINI_API_KEY": placeholder}, clear=True),
        ):
            with self.assertRaises(gemini_client.MissingAPIKeyError) as ctx:
                gemini_client.create_genai_client()
        self.assertNotIn(placeholder, str(ctx.exception))

    def test_cli_exits_cleanly_when_api_key_missing(self) -> None:
        output = io.StringIO()
        with (
            patch.object(gemini_client, "load_dotenv"),
            patch.dict(os.environ, {}, clear=True),
            redirect_stdout(output),
        ):
            exit_code = cli_main.main()
        self.assertEqual(exit_code, 1)
        self.assertIn("Configuration Error", output.getvalue())

    def test_known_order_executes_tool_before_final_answer(self) -> None:
        call_log: list[str] = []
        original_tool = gemini_client.TOOL_REGISTRY["lookup_order_status"]

        def tracked_lookup(order_id: str) -> dict[str, object]:
            call_log.append("tool_executed")
            return original_tool(order_id)

        fake_models = FakeModels(
            responses=[
                _make_function_call_response(
                    "lookup_order_status",
                    {"order_id": "ORD-1001"},
                    thought_signature=b"opaque-gemini3-sig",
                ),
                _make_text_response("Order ORD-1001 is Shipped (ETA: 2026-12-23)."),
            ],
            call_log=call_log,
        )
        fake_client = FakeClient(fake_models)
        stdout = io.StringIO()

        with (
            patch.dict(gemini_client.TOOL_REGISTRY, {"lookup_order_status": tracked_lookup}),
            redirect_stdout(stdout),
        ):
            result = gemini_client.run_triage_query(
                "What is the status of ORD-1001?",
                client=fake_client,  # type: ignore[arg-type]
                model="gemini-3.5-flash-lite",
                verbose=True,
            )

        # Verify exact sequence: initial Gemini call -> Python tool -> final Gemini call.
        self.assertEqual(call_log, ["gemini_call_1", "tool_executed", "gemini_call_2"])
        self.assertEqual(len(result.tool_events), 1)
        self.assertTrue(result.tool_events[0].executed)
        self.assertTrue(result.tool_events[0].result["found"])
        self.assertIn("FunctionCall(name='lookup_order_status'", stdout.getvalue())
        self.assertIn("ORD-1001 is Shipped", result.final_text)

        # Verify automatic function calling was explicitly disabled.
        first_config = fake_models.recorded_requests[0]["config"]
        self.assertTrue(first_config.automatic_function_calling.disable)  # type: ignore[union-attr]

        # Verify thought_signature was preserved in the model turn sent back to Gemini.
        second_contents = fake_models.recorded_requests[1]["contents"]
        self.assertEqual(len(second_contents), 3)  # type: ignore[arg-type]
        model_turn = second_contents[1]  # type: ignore[index]
        self.assertEqual(model_turn.parts[0].thought_signature, b"opaque-gemini3-sig")

        # Verify the real tool result dict was sent in Part.from_function_response.
        tool_turn = second_contents[2]  # type: ignore[index]
        fr = tool_turn.parts[0].function_response
        self.assertEqual(fr.name, "lookup_order_status")
        self.assertEqual(fr.response["customer_name"], "Aarav Sharma")

    def test_unknown_order_returns_honest_not_found_result(self) -> None:
        fake_models = FakeModels(
            responses=[
                _make_function_call_response("lookup_order_status", {"order_id": "ORD-9999"}),
                _make_text_response("I couldn't find order ORD-9999."),
            ]
        )
        fake_client = FakeClient(fake_models)

        result = gemini_client.run_triage_query(
            "Where is order ORD-9999?",
            client=fake_client,  # type: ignore[arg-type]
            model="gemini-3.5-flash-lite",
            verbose=False,
        )

        self.assertEqual(len(result.tool_events), 1)
        self.assertTrue(result.tool_events[0].executed)
        self.assertFalse(result.tool_events[0].result["found"])
        self.assertIn("ORD-9999", result.final_text)

    def test_unrelated_question_skips_tool_call(self) -> None:
        fake_models = FakeModels(
            responses=[_make_text_response("A Python list is mutable; a tuple is immutable.")]
        )
        fake_client = FakeClient(fake_models)

        result = gemini_client.run_triage_query(
            "What is the difference between a list and a tuple?",
            client=fake_client,  # type: ignore[arg-type]
            model="gemini-3.5-flash-lite",
            verbose=False,
        )

        self.assertEqual(len(fake_models.recorded_requests), 1)
        self.assertEqual(result.tool_events, [])
        self.assertIn("mutable", result.final_text)

    def test_unexpected_function_call_is_blocked_safely(self) -> None:
        fake_models = FakeModels(
            responses=[
                _make_function_call_response("delete_all_orders", {"confirm": True}),
                _make_text_response("I cannot run that action."),
            ]
        )
        fake_client = FakeClient(fake_models)

        result = gemini_client.run_triage_query(
            "Delete all orders",
            client=fake_client,  # type: ignore[arg-type]
            model="gemini-3.5-flash-lite",
            verbose=False,
        )

        self.assertEqual(len(result.tool_events), 1)
        self.assertFalse(result.tool_events[0].executed)
        self.assertIn("Unexpected function call 'delete_all_orders'", result.tool_events[0].error or "")

    def test_api_error_is_handled_cleanly(self) -> None:
        api_err = errors.APIError(
            503,
            {"error": {"message": "Service temporarily unavailable"}},
        )
        fake_models = FakeModels(responses=[api_err])
        fake_client = FakeClient(fake_models)

        with self.assertRaises(gemini_client.GeminiClientError) as ctx:
            gemini_client.run_triage_query(
                "Where is ORD-1001?",
                client=fake_client,  # type: ignore[arg-type]
                model="gemini-3.5-flash-lite",
                verbose=False,
            )

        self.assertIn("503", str(ctx.exception))
        self.assertIn("Service temporarily unavailable", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

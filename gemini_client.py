"""Gemini API client implementing manual function calling for TicketPilot.

This module demonstrates the full, explicit LLM tool-calling lifecycle using
the official `google-genai` SDK:
1. Declare the `lookup_order_status` function schema to Gemini.
2. Send the user's question to Gemini with automatic calling disabled.
3. Inspect the model's response for a `function_call` request.
4. Validate the requested function name against `TOOL_REGISTRY`.
5. Execute the local Python function and wrap its output as a tool response.
6. Preserve Gemini's exact model turn (including any `thought_signature`
   required by Gemini 3.x models) and send the tool result back to Gemini.
7. Return Gemini's final natural-language answer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from tools import TOOL_REGISTRY

DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Placeholder values from .env.example should be treated as missing credentials.
_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your-api-key-here",
    "YOUR_GEMINI_API_KEY",
}

SYSTEM_INSTRUCTION = (
    "You are TicketPilot, a friendly and accurate customer support triage assistant. "
    "Whenever a user asks about an order's status, customer, or estimated delivery, "
    "call the `lookup_order_status` tool with the order ID from the message. "
    "Never guess, invent, or fabricate order details. "
    "If the tool returns `found: false` or an `error`, explain that honestly and "
    "politely ask the user to double-check the order ID (valid IDs look like ORD-1001). "
    "For unrelated questions that do not involve looking up an order, answer normally "
    "and briefly without calling any tool."
)

# Explicit JSON schema declaration telling Gemini what tool exists and what arguments it takes.
LOOKUP_ORDER_DECLARATION = types.FunctionDeclaration(
    name="lookup_order_status",
    description=(
        "Look up the status, customer name, and estimated delivery date for a "
        "customer order by its order ID."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "order_id": types.Schema(
                type=types.Type.STRING,
                description="The order identifier in the format ORD-XXXX, e.g. ORD-1001.",
            ),
        },
        required=["order_id"],
    ),
)

ORDER_TOOL = types.Tool(function_declarations=[LOOKUP_ORDER_DECLARATION])


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or still set to a placeholder."""


class GeminiClientError(RuntimeError):
    """Raised when a Gemini API request fails cleanly."""


@dataclass
class ToolCallEvent:
    """Readable record of a single function call requested by Gemini."""

    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    executed: bool = True
    error: str | None = None


@dataclass
class TriageResult:
    """Structured output for a single TicketPilot user turn."""

    final_text: str
    tool_events: list[ToolCallEvent] = field(default_factory=list)
    raw_function_calls: list[str] = field(default_factory=list)


def get_model_name() -> str:
    """Return the configured Gemini model name, falling back to DEFAULT_MODEL."""
    load_dotenv(override=False)
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    return model or DEFAULT_MODEL


def create_genai_client(api_key: str | None = None) -> genai.Client:
    """Initialize and return a Google GenAI client after checking credentials.

    Never prints or exposes the API key value in logs or error messages.
    """
    load_dotenv(override=False)
    resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
    resolved_key = resolved_key.strip()

    if resolved_key in _PLACEHOLDER_KEYS:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and add "
            "your Gemini API key from Google AI Studio before running TicketPilot."
        )

    return genai.Client(api_key=resolved_key)


def _format_function_call_event(function_call: types.FunctionCall) -> str:
    """Format a model FunctionCall object into a readable debug string."""
    args_dict = dict(function_call.args or {})
    return f"FunctionCall(name={function_call.name!r}, args={args_dict!r})"


def _execute_function_call(function_call: types.FunctionCall) -> ToolCallEvent:
    """Validate and execute one function call requested by Gemini."""
    name = function_call.name or ""
    args = dict(function_call.args or {})

    tool_fn = TOOL_REGISTRY.get(name)
    if tool_fn is None:
        error_msg = (
            f"Unexpected function call '{name}'. "
            "This function is not registered in TicketPilot."
        )
        return ToolCallEvent(
            name=name,
            args=args,
            result={"error": error_msg},
            executed=False,
            error=error_msg,
        )

    try:
        result = tool_fn(**args)
    except TypeError as exc:
        error_msg = f"Invalid arguments passed to '{name}': {exc}"
        return ToolCallEvent(
            name=name,
            args=args,
            result={"error": error_msg},
            executed=False,
            error=error_msg,
        )
    except Exception as exc:  # Defensive boundary around local tool execution.
        error_msg = f"Tool '{name}' failed unexpectedly: {exc}"
        return ToolCallEvent(
            name=name,
            args=args,
            result={"error": error_msg},
            executed=False,
            error=error_msg,
        )

    return ToolCallEvent(name=name, args=args, result=result, executed=True)


def run_triage_query(
    user_query: str,
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    verbose: bool = True,
) -> TriageResult:
    """Process one customer support query using genuine Gemini function calling.

    Args:
        user_query: The text message entered by the user.
        client: Optional pre-built `genai.Client` (useful for testing).
        model: Optional model override (defaults to GEMINI_MODEL or DEFAULT_MODEL).
        verbose: When True, prints readable tool-call trace events to stdout.

    Returns:
        A `TriageResult` containing the final natural-language text plus any
        tool-call events emitted during the turn.
    """
    cleaned_query = user_query.strip()
    if not cleaned_query:
        raise ValueError("Query cannot be empty. Please type a question or order ID.")

    active_client = client or create_genai_client()
    active_model = model or get_model_name()

    # Disable automatic function calling so the manual loop below runs explicitly.
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[ORDER_TOOL],
        temperature=0.0,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    # Step 1: Build the initial user turn.
    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=cleaned_query)],
        )
    ]

    # Step 2: Ask Gemini to analyze the query and decide whether to call a tool.
    try:
        initial_response = active_client.models.generate_content(
            model=active_model,
            contents=contents,
            config=config,
        )
    except errors.APIError as exc:
        raise GeminiClientError(
            f"Gemini API error during initial request (code {exc.code}): {exc.message}"
        ) from exc
    except Exception as exc:
        raise GeminiClientError(
            f"Unexpected error while contacting Gemini API: {exc}"
        ) from exc

    function_calls = initial_response.function_calls or []

    # Step 3: If Gemini did NOT request a tool, return its direct answer.
    if not function_calls:
        if verbose:
            print("\n[Gemini Tool Trace] No function call requested (direct reply).")
        return TriageResult(
            final_text=(initial_response.text or "I could not generate a response.").strip()
        )

    # Step 4: Print the readable function-call event(s) and execute each locally.
    raw_calls: list[str] = []
    tool_events: list[ToolCallEvent] = []
    response_parts: list[types.Part] = []

    if verbose:
        print("\n[Gemini Tool Trace] Model requested function call(s):")

    for call in function_calls:
        readable_call = _format_function_call_event(call)
        raw_calls.append(readable_call)
        if verbose:
            print(f"  -> {readable_call}")

        event = _execute_function_call(call)
        tool_events.append(event)

        if verbose:
            if event.error:
                print(f"  <- [Tool Error] {event.error}")
            else:
                print(f"  <- [Tool Result] {event.result}")

        # Wrap the Python result dictionary into a Gemini FunctionResponse part.
        response_parts.append(
            types.Part.from_function_response(
                name=event.name or "unknown_function",
                response=event.result,
            )
        )

    # Step 5: Append Gemini's original model content unchanged so any
    # `thought_signature` attached to Gemini 3.x function calls is preserved.
    candidates = initial_response.candidates or []
    if not candidates or candidates[0].content is None:
        raise GeminiClientError(
            "Gemini returned a function call without candidate content to continue the turn."
        )

    conversation_history: list[types.Content] = [
        *contents,
        candidates[0].content,
        types.Content(role="user", parts=response_parts),
    ]

    # Step 6: Send the tool result(s) back so Gemini writes the final reply.
    try:
        final_response = active_client.models.generate_content(
            model=active_model,
            contents=conversation_history,
            config=config,
        )
    except errors.APIError as exc:
        raise GeminiClientError(
            f"Gemini API error after sending tool result (code {exc.code}): {exc.message}"
        ) from exc
    except Exception as exc:
        raise GeminiClientError(
            f"Unexpected error while generating final Gemini reply: {exc}"
        ) from exc

    return TriageResult(
        final_text=(
            final_response.text
            or "The tool ran, but Gemini returned an empty final response."
        ).strip(),
        tool_events=tool_events,
        raw_function_calls=raw_calls,
    )

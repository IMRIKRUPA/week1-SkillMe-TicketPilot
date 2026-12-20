"""Interactive terminal interface for TicketPilot – Support Ticket Triage Agent."""

from __future__ import annotations

from gemini_client import (
    GeminiClientError,
    MissingAPIKeyError,
    create_genai_client,
    get_model_name,
    run_triage_query,
)
from orders import ORDERS

BANNER = """
============================================================
  TicketPilot - Support Ticket Triage Agent (Week 1 Project)
============================================================
Ask about an order status, try an unknown ID, or ask a
general question to see Gemini function calling in action.

Commands:
  orders  - List available sample order IDs
  help    - Show example questions
  exit    - Quit TicketPilot
""".strip()

HELP_TEXT = """
Example prompts to try:
  - What is the status of order ORD-1001?
  - When will order ORD-1005 arrive?
  - Can you check order ORD-9999?
  - Check order INVALID-123
  - What is the difference between Python lists and tuples?
""".strip()


def print_sample_orders() -> None:
    """Display the available fictional order IDs (without exposing tool internals)."""
    print("\nAvailable sample order IDs:")
    for order_id in ORDERS:
        print(f"  - {order_id}")
    print()


def main() -> int:
    """Run the interactive TicketPilot CLI loop."""
    print(BANNER)

    # Fail fast with a friendly setup message if GEMINI_API_KEY is missing.
    try:
        client = create_genai_client()
        model = get_model_name()
    except MissingAPIKeyError as exc:
        print(f"\n[Configuration Error] {exc}")
        return 1

    print(f"\nReady! Using Gemini model: {model}\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting TicketPilot. Goodbye!")
            return 0

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"exit", "quit", "q"}:
            print("Exiting TicketPilot. Goodbye!")
            return 0

        if lowered == "orders":
            print_sample_orders()
            continue

        if lowered == "help":
            print(f"\n{HELP_TEXT}\n")
            continue

        try:
            result = run_triage_query(user_input, client=client, model=model, verbose=True)
        except MissingAPIKeyError as exc:
            print(f"\n[Configuration Error] {exc}\n")
            return 1
        except GeminiClientError as exc:
            print(f"\n[API Error] {exc}\n")
            continue
        except ValueError as exc:
            print(f"\n[Input Error] {exc}\n")
            continue

        print(f"\nTicketPilot > {result.final_text}\n")


if __name__ == "__main__":
    raise SystemExit(main())

# TicketPilot – Support Ticket Triage Agent

TicketPilot is a beginner-friendly Python terminal application demonstrating **real LLM tool/function calling** with the official **Google Gemini API** (`google-genai` SDK). It lets users ask natural-language questions about fictional customer orders and shows exactly when and how Gemini requests a local Python function before answering.

> **Week 1 Internship Project** — Designed for clarity, security, and hands-on understanding of manual function calling without unnecessary frontend or database complexity.

---

## What Is LLM Tool Calling?

A Large Language Model (LLM) only knows what was in its training data and the text inside your prompt. It cannot read your live order database or run Python code on its own.

**Tool calling** (also called **function calling**) bridges that gap:

1. You give the LLM a description and JSON schema of Python functions it is allowed to request.
2. When a user asks a question that requires live data (like *"Where is order ORD-1001?"*), the LLM outputs a **structured function-call request** instead of guessing an answer.
3. Your Python app validates and executes the requested function locally.
4. Your Python app sends the real function result back to the LLM.
5. The LLM uses that exact result to write a helpful, accurate natural-language answer.

If the user asks an unrelated question (like *"What is a Python dictionary?"*), the LLM skips the tool and responds directly.

---

## How Function Calling Works in TicketPilot

TicketPilot disables automatic function calling (`AutomaticFunctionCallingConfig(disable=True)`) so every step is explicit and visible in your terminal:

```mermaid
sequenceDiagram
    participant User as User (Terminal)
    participant App as TicketPilot (Python)
    participant Gemini as Gemini API
    participant Tool as lookup_order_status()

    User->>App: "What is the status of ORD-1001?"
    App->>Gemini: User prompt + FunctionDeclaration schema
    Gemini-->>App: FunctionCall(name="lookup_order_status", args={"order_id": "ORD-1001"})
    App->>App: Print trace & validate name against TOOL_REGISTRY
    App->>Tool: lookup_order_status(order_id="ORD-1001")
    Tool-->>App: {"found": true, "order_id": "ORD-1001", ...}
    App->>Gemini: Original history + model turn + Part.from_function_response(...)
    Gemini-->>App: Final natural-language reply
    App-->>User: Display TicketPilot's response
```

---

## Project Structure

```text
TicketPilot/
├── main.py              # Interactive terminal interface (CLI loop)
├── gemini_client.py     # Official google-genai client & manual function-calling flow
├── tools.py             # lookup_order_status() tool + TOOL_REGISTRY allowlist
├── orders.py            # 6 fictional sample orders (hardcoded dict)
├── requirements.txt     # Python dependencies
├── .env.example         # Safe template for API configuration
├── .gitignore           # Ensures .env, .venv/, and caches stay out of Git
├── README.md            # Project documentation
└── tests/
    └── test_ticketpilot.py  # Automated unittest suite
```

---

## Sample Order IDs

| Order ID   | Customer       | Status           | Estimated Delivery               |
| ---------- | -------------- | ---------------- | -------------------------------- |
| `ORD-1001` | Aarav Sharma   | Shipped          | 2026-12-23                       |
| `ORD-1002` | Maya Patel     | Out for Delivery | 2026-12-20                       |
| `ORD-1003` | Daniel Kim     | Processing       | 2026-12-27                       |
| `ORD-1004` | Sofia Alvarez  | Delivered        | 2026-12-16                       |
| `ORD-1005` | Liam O'Connor  | Delayed          | 2026-12-29                       |
| `ORD-1006` | Neha Reddy     | Cancelled        | Not applicable (order cancelled) |

---

## Installation

### Prerequisites
- Python **3.11 or newer**
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows (PowerShell)
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## API Key Setup

1. Copy the template file to `.env`:

   ```bash
   cp .env.example .env
   ```

2. Open `.env` and add your real Gemini API key:

   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. **Security checklist:**
   - Never hardcode your API key in `.py` files.
   - Never commit `.env` to Git (it is already excluded by `.gitignore`).
   - TicketPilot never prints or logs your API key.

---

## How to Run

Start the interactive CLI:

```bash
python main.py
```

Built-in commands inside the prompt:
- `orders` — Lists the 6 sample order IDs
- `help` — Shows example queries to try
- `exit` (or `quit` / `q`) — Exits TicketPilot

---

## Verified Example Output

> *Captured from a live run of TicketPilot against the Google Gemini API (`gemini-3.5-flash-lite`) with `GEMINI_API_KEY` loaded from `.env`.*

```text
You > What is the status of order ORD-1001?

[Gemini Tool Trace] Model requested function call(s):
  -> FunctionCall(name='lookup_order_status', args={'order_id': 'ORD-1001'})
  <- [Tool Result] {'found': True, 'order_id': 'ORD-1001', 'customer_name': 'Aarav Sharma', 'status': 'Shipped', 'estimated_delivery': '2026-12-23'}

TicketPilot > Order ORD-1001 for Aarav Sharma has a status of **Shipped** and is estimated to be delivered on **December 23, 2026**.

You > Can you check order ORD-9999?

[Gemini Tool Trace] Model requested function call(s):
  -> FunctionCall(name='lookup_order_status', args={'order_id': 'ORD-9999'})
  <- [Tool Result] {'found': False, 'order_id': 'ORD-9999', 'message': "No order was found with ID 'ORD-9999'."}

TicketPilot > I wasn't able to find an order with the ID **ORD-9999**.

Could you please double-check your order ID and try again? (Valid order IDs usually look like `ORD-1001`.)

You > What is the difference between a Python list and a tuple?

[Gemini Tool Trace] No function call requested (direct reply).

TicketPilot > The main differences between a Python list and a tuple are:

1. **Mutability:** Lists are *mutable*, meaning you can modify, add, or remove elements after the list has been created. Tuples are *immutable*, so once they are created, their contents cannot be changed.
2. **Syntax:** Lists are defined using square brackets `[]`, while tuples are defined using parentheses `()`.
3. **Use Cases:** Lists are generally used for collections of homogeneous items where the order or contents might change. Tuples are often used for heterogeneous data (different types of data) and sometimes as keys in dictionaries because of their immutability.
```

---

## Running Tests

Run the automated test suite (uses mocked Gemini client responses so it runs offline with no API charges):

```bash
python -m unittest discover -s tests -v
```

What is tested:
- Hardcoded dataset integrity (6 orders, required fields)
- Known order lookups (including lowercase/whitespace normalization)
- Unknown order IDs (honest `found: False` response)
- Invalid order IDs (empty string, non-string, malformed ID)
- Missing or placeholder `GEMINI_API_KEY` handling (and CLI exit code `1`)
- Unrelated query (no tool call requested)
- Tool execution strictly **before** the second Gemini API call
- Preservation of `response.candidates[0].content` (including `thought_signature` for Gemini 3.x)
- Unexpected function call rejection (never executes unregistered tools)
- Gemini `APIError` handling on both initial and follow-up calls

### Live Smoke Test (After Adding Your `.env` Key)

Run `python main.py` and test these four prompts manually:
1. `What is the status of order ORD-1001?` *(known order — triggers tool)*
2. `Where is order ORD-9999?` *(unknown order — triggers tool, honest not-found reply)*
3. `What is 2 + 2?` *(unrelated question — no tool call)*
4. `Check order INVALID-123` *(invalid order format — handled cleanly)*

---

## Key Implementation Details

- **Explicit Schema (`gemini_client.py`)**: `LOOKUP_ORDER_DECLARATION` uses `types.FunctionDeclaration` and `types.Schema` to tell Gemini that `lookup_order_status` requires a string parameter `order_id`.
- **Manual Tool Loop (`gemini_client.py`)**: Setting `AutomaticFunctionCallingConfig(disable=True)` ensures our code extracts `response.function_calls`, prints a readable trace, runs `TOOL_REGISTRY[name](**args)`, and returns `types.Part.from_function_response(...)`.
- **Thought Signature Preservation (`gemini_client.py`)**: Gemini 3.x models attach an opaque `thought_signature` to function-call parts. By appending `candidates[0].content` untouched to `conversation_history`, multi-turn tool calls stay valid automatically.
- **Safe Dispatch (`tools.py`)**: `TOOL_REGISTRY` acts as an allowlist so the agent can only execute explicitly approved Python functions.

---

## Technologies Used

- **Python 3.11+**
- **Google Gemini API** via the official [`google-genai`](https://pypi.org/project/google-genai/) SDK
- **python-dotenv** for environment variable management
- **unittest** (Python standard library) for automated testing
- **Git & GitHub** for version control

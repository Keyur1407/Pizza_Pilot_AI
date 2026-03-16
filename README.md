# Pizza Agent AI (LangGraph + FastAPI + Groq)

Intermediate-level Pizza Ordering AI Agent with:
- LangGraph stateful workflow
- Tool-calling architecture
- Multi-turn conversational memory
- FastAPI backend
- Streamlit frontend

## Project Structure

```text
pizza-agent-ai/
|-- backend/
|   |-- __init__.py
|   |-- main.py
|   |-- graph.py
|   |-- tools.py
|   |-- state.py
|   |-- menu.py
|   |-- memory.py
|   |-- config.py
|   `-- utils.py
|-- frontend/
|   `-- app.py
|-- .env.example
|-- requirements.txt
`-- README.md
```

## System Architecture

- `FastAPI` receives user chat requests.
- Session state is loaded from in-memory session store (`memory.py`).
- `LangGraph` runs a state machine to plan, validate, execute tools, and respond.
- Tool functions (`tools.py`) use Pydantic inputs and structured outputs.
- Updated state is saved by `session_id`.

### Core State (AgentState)

`AgentState` carries:
- `messages`
- `cart`
- `current_order`
- `intent`
- `missing_fields`
- `total` / `total_price`
- `confirmation_status`
- `tool_calls`
- `tool_results`

## Agent Flow

Plan -> Validate -> Execute -> Reflect -> Respond

1. **Planner Node** (LLM): Detects intent + proposes tool call + extracts structured order data.
2. **Validation Node**: Checks required pizza fields and menu validity.
3. **Tool Node**: Executes Python tools.
4. **Cart Update Node**: Recomputes totals and updates state.
5. **Final Response Node** (LLM): Reflects on tool result/state and crafts assistant reply.

## LangGraph Design

### ASCII Graph Diagram

```text
          +-----------+
Start --> |  Planner  |
          +-----+-----+
                |
                v
          +-------------+
          | Validation  |
          +---+-----+---+
              |     |
      needs_tool    clarification/no_tool
              |     |
              v     v
       +----------+ +--------------+
       | Tool Exec| | FinalResponse|
       +----+-----+ +------+-------+
            |              |
            v              v
      +------------+      End
      | Cart Update|
      +-----+------+
            |
            v
      +--------------+
      | FinalResponse|
      +------+-------+
             |
             v
            End
```

## Tool Workflow

Implemented tools:
- `get_menu()`
- `add_to_cart(pizza_name, size, crust, toppings)`
- `calculate_total(cart)`
- `remove_from_cart(index)`
- `confirm_order(cart)`
- `cancel_order()`

Each tool:
- Validates with Pydantic model(s)
- Returns structured `ToolResult`
- Is routed from graph state (`tool_name`, `tool_args`)
- Updates graph state in Tool/Cart nodes

## Groq Integration

- LLM wrapper: `langchain_groq.ChatGroq`
- Default model: `llama3-70b-8192`
- Temperature: `0.2`
- Streaming: enabled
- API key via `GROQ_API_KEY`

## Setup Instructions

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create `.env` from `.env.example` and set your key:

```bash
GROQ_API_KEY=your_real_key
```

3. Run backend:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

4. Optional: override the backend URL used by the Streamlit app.

Local default:

```bash
http://localhost:8000/chat
```

To point the frontend at another backend:

```bash
set API_URL=https://your-backend-url/chat
```

5. Run frontend:

```bash
streamlit run frontend/app.py
```

## Push To GitHub

1. Create a new empty GitHub repository, for example `pizza-agent-ai`.
2. Initialize Git locally from the project root:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/pizza-agent-ai.git
git push -u origin main
```

Notes:
- `.env` is ignored and should not be committed.
- Python cache files are ignored by `.gitignore`.

## Deploy

Recommended setup:
- Deploy the `FastAPI` backend to Render.
- Deploy the `Streamlit` frontend to Streamlit Community Cloud.

### Deploy Backend On Render

1. Create a new Web Service from your GitHub repo.
2. Use these settings:

```bash
Build command: pip install -r requirements.txt
Start command: uvicorn backend.main:app --host 0.0.0.0 --port $PORT
```

3. Add environment variables in Render:

```bash
GROQ_API_KEY=your_real_key
GROQ_MODEL=llama3-70b-8192
GROQ_TEMPERATURE=0.2
```

4. After deploy, verify:

```bash
https://your-render-service.onrender.com/health
```

### Deploy Frontend On Streamlit Cloud

1. Create a new app from the same GitHub repo.
2. Set the app entrypoint to:

```bash
frontend/app.py
```

3. In Streamlit app secrets, add:

```toml
API_URL = "https://your-render-service.onrender.com/chat"
```

4. Deploy the app and test the chat flow from the browser.

## API Contract

### `POST /chat`

Request:

```json
{
  "session_id": "abc123",
  "message": "I want a large margherita"
}
```

Response:

```json
{
  "session_id": "abc123",
  "response": "What crust would you like?",
  "cart": [],
  "total_price": 0.0,
  "confirmation_status": "pending",
  "missing_fields": ["crust"],
  "tool_results": []
}
```

## Example Conversation

- User: `I want a large margherita`
- Agent: `Please provide crust type (thin, hand-tossed, stuffed).`
- User: `Make it thin crust and add extra cheese`
- Agent: `Added large margherita (thin) with extra cheese to your cart.`
- User: `Add one medium veggie stuffed crust`
- Agent: `Added medium veggie (stuffed) to your cart.`
- User: `Show cart`
- Agent: `Here is your cart with total ...`
- User: `Confirm order`
- Agent: `Order confirmed. ID: ...`

## Future Improvements

- Persistent memory (Redis/PostgreSQL) instead of in-process dictionary
- Auth + multi-tenant session scoping
- Human-in-the-loop approval for high-value orders
- Delivery address and payment tools
- Observability (LangSmith traces + structured logging)
- Unit/integration tests and contract tests for tools and graph routes

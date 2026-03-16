from __future__ import annotations

from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .graph import agent_graph
from .memory import session_memory


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    response: str
    cart: List[Dict[str, Any]]
    total_price: float
    confirmation_status: str
    missing_fields: List[str]
    tool_results: List[Dict[str, Any]]


app = FastAPI(title="Pizza Ordering AI Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    state = session_memory.get(request.session_id)
    state["user_message"] = message

    messages = list(state.get("messages", []))
    messages.append({"role": "user", "content": message})
    state["messages"] = messages

    try:
        updated_state = agent_graph.invoke(state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

    session_memory.save(request.session_id, updated_state)

    return ChatResponse(
        session_id=request.session_id,
        response=updated_state.get("final_response", ""),
        cart=updated_state.get("cart", []),
        total_price=float(updated_state.get("total_price", 0.0)),
        confirmation_status=updated_state.get("confirmation_status", "pending"),
        missing_fields=updated_state.get("missing_fields", []),
        tool_results=updated_state.get("tool_results", []),
    )

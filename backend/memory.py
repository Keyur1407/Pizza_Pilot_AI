from __future__ import annotations

from copy import deepcopy
from threading import Lock
from typing import Dict

from .state import AgentState, create_initial_state


class SessionMemory:
    def __init__(self) -> None:
        self._lock = Lock()
        self._store: Dict[str, AgentState] = {}

    def get(self, session_id: str) -> AgentState:
        with self._lock:
            if session_id not in self._store:
                self._store[session_id] = create_initial_state(session_id)
            return deepcopy(self._store[session_id])

    def save(self, session_id: str, state: AgentState) -> None:
        with self._lock:
            self._store[session_id] = deepcopy(state)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._store.pop(session_id, None)


session_memory = SessionMemory()

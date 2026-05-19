from collections import defaultdict
from copy import deepcopy
from threading import RLock

from app.models import ChatMessage, PromptTrace


class InMemoryChatStore:
    """Thread-safe process-local memory for chat history and prompt traces."""

    def __init__(self, max_messages: int) -> None:
        self._max_messages = max_messages
        self._messages: dict[str, list[ChatMessage]] = defaultdict(list)
        self._traces: dict[str, list[PromptTrace]] = defaultdict(list)
        self._lock = RLock()

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        with self._lock:
            return deepcopy(self._messages[session_id])

    def append_exchange(self, session_id: str, user_message: str, assistant_message: str) -> None:
        with self._lock:
            messages = self._messages[session_id]
            messages.append(ChatMessage(role="user", content=user_message))
            messages.append(ChatMessage(role="assistant", content=assistant_message))
            if len(messages) > self._max_messages:
                del messages[: len(messages) - self._max_messages]

    def get_traces(self, session_id: str) -> list[PromptTrace]:
        with self._lock:
            return deepcopy(self._traces[session_id])

    def append_trace(self, session_id: str, trace: PromptTrace) -> None:
        with self._lock:
            self._traces[session_id].append(trace)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._messages.pop(session_id, None)
            self._traces.pop(session_id, None)

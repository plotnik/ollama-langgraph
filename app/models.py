from typing import Literal

from pydantic import BaseModel, Field


MessageRole = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: MessageRole
    content: str


class TokenUsage(BaseModel):
    prompt_tokens: int | None = Field(
        default=None, description="Ollama prompt_eval_count when available."
    )
    completion_tokens: int | None = Field(
        default=None, description="Ollama eval_count when available."
    )
    total_tokens: int | None = Field(default=None)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(
        default="default",
        min_length=1,
        description="Conversation memory key. Reuse it to continue a chat.",
    )
    include_prompt_trace: bool = Field(
        default=False,
        description="Return the exact messages sent to Ollama in this response.",
    )


class ChatResponse(BaseModel):
    session_id: str
    response: str
    model: str
    response_time_ms: float
    token_usage: TokenUsage
    prompt_trace_id: str
    prompt_messages: list[ChatMessage] | None = None


class PromptTrace(BaseModel):
    trace_id: str
    session_id: str
    model: str
    created_at: str
    response_time_ms: float | None = None
    token_usage: TokenUsage | None = None
    prompt_messages: list[ChatMessage]
    response: str | None = None


class SessionHistory(BaseModel):
    session_id: str
    messages: list[ChatMessage]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    ollama_base_url: str
    model: str

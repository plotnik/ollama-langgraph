# FastAPI LangGraph Ollama Chat

FastAPI application that chats with an Ollama model through a LangGraph workflow.
It keeps per-session memory, records response times, tracks token counts returned by
Ollama, and stores the exact prompt messages sent to the LLM for each request.

## Run

```bash
pip install -r requirements.txt
invoke server
```

Swagger UI is available at:

```text
http://localhost:8000/docs
```

You can override host, port, or reload:

```bash
invoke server --host 127.0.0.1 --port 8080 --no-reload
```

## Configuration

Defaults are set for your Ollama notebook:

```bash
export OLLAMA_BASE_URL=http://192.168.1.188:11434
export OLLAMA_MODEL=gemma4:e4b
```

Optional settings:

```bash
export CHAT_SYSTEM_PROMPT="You are a helpful assistant."
export OLLAMA_TIMEOUT_SECONDS=120
export MEMORY_MAX_MESSAGES=30
```

## Example

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo","message":"Hello, remember that I like FastAPI."}'
```

Use `include_prompt_trace: true` to return the exact prompt messages in the chat
response. Prompt traces are always stored and can also be read from:

```text
GET /sessions/{session_id}/traces
```

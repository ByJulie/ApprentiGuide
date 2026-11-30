# ApprentiGuide Agent Instructions

## Key Development Commands
Only the tests may be run freely. The evaluation and check commands below use the Groq quota or need the database: ask before running them.

- **Run tests:** `python -m pytest -q`
- **Run RAG evaluation:** `python eval/eval.py --retrieval-only` (or full `python eval/eval.py`)
- **MCP server check:** `python -m eval.s3_mcp_check`
- **Agent verification checks:**
  - Memory: `python -m eval.agent_s4_check --part memory`
  - LangGraph agent: `python -m eval.agent_s5_check --search real`
  - Supervisor vs single agent: `python -m eval.agent_s6_check --search real`

## Setup & Services
- **Database:** PostgreSQL with `pgvector` (`docker compose --env-file .env -f db/docker-compose.yml up -d`).
- **Ingestion & Indexing:** `python -m ingest.load` then `python -m rag.index` (local `bge-m3` embeddings).
- **API Server:** `uvicorn api:app --app-dir app --host 127.0.0.1 --port 8001`
- **MCP Server:** `MCP_PORT=8765 python server.py` (exposes `deadline` and `search_texts`).

## Permissions & Restrictions (`opencode.json`)
- **Git operations:** `git commit` and `git push` are denied by policy (`"git commit*": "deny"`).
- **Sensitive files:** Reading/editing `*.env`, `*.env.*`, and `*data/private*` is denied.
- **Web access:** `webfetch` and `websearch` are disabled.

## Core Architecture
- **RAG & Retrieval:** `rag/` (`retrieve.py`, `models.py`, `index.py`) using hybrid search (FTS + `bge-m3` vectors + `bge-reranker-v2-m3`).
- **Agent Graph:** `app/agent.py` (LangGraph agent with tools in `app/tools.py`).
- **Memory & Guardrails:** `app/memory.py` (user facts), `app/guardrail.py` (input filtering), `app/api.py`.

## Rules
- Run python -m pytest -q after every change.
- Never modify existing tests to make them pass.
- Change only what the task asks for. Do not reformat existing code.
- Never read .env or data/private/.
- Never commit or push.
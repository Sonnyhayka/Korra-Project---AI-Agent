# Korra Project - Unified AI Agent

Korra is a single supervisor multi-agent built with LangGraph that combines every tool from the COMPE 475 microprocessor-inspired agent series into one codebase. A control-unit supervisor routes each request to four specialist agents modeled on processor units.

## Architecture

| Specialist | CPU analogy | Capabilities |
|------------|-------------|--------------|
| memory_agent | Load-Store Unit | SQLite storage and retrieval: conversations, students, courses, enrollments, files |
| code_agent | ALU | Static analysis of Python, C, and RISC-V code |
| decision_agent | Branch/Control Unit | Evaluate options, prioritize, compare trade-offs, route choices |
| io_agent | Fetch/I-O Unit | Web search (Tavily), file statistics, GitHub lookups (mock) |

The supervisor (Korra) routes queries, chains specialists for compound requests, and composes the final answer.

## Project structure

```
korra/
  graph.py            supervisor graph entrypoint
  langgraph.json      graph configuration
  pyproject.toml      dependencies
  uv.lock             pinned dependency lockfile
  prompts.py          supervisor and specialist prompts
  agents/             four specialist builders
  tools/              database, code analysis, decision, io tools
  tests/              pytest suite
```

## Prerequisites

- Python 3.11 or higher
- uv (https://docs.astral.sh/uv/)
- An OpenAI API key
- A Tavily API key (optional, enables real web search)

## Setup

Copy the environment template and set your keys:

```bash
cp .env.example .env
```

Edit `.env` and set at least `OPENAI_API_KEY`. Then create the environment:

```bash
cd korra
uv sync --extra dev
```

## Environment variables

| Variable | Required | Purpose |
|----------|----------|---------|
| OPENAI_API_KEY | Yes | Language model access |
| TAVILY_API_KEY | No | Enables real web search; without it search returns a not-configured message |
| LANGSMITH_PROJECT | No | LangSmith tracing project name |
| LANGSMITH_API_KEY | No | LangSmith tracing |

## Run

```bash
cd korra
uv run langgraph dev
```

Open LangGraph Studio at the URL printed by the dev server.

## Test

```bash
cd korra
uv run pytest
```

## Example prompts

| Goal | Prompt |
|------|--------|
| Student lookup | Find information about Alice Johnson |
| Course search | What courses are available with code COMPE475 |
| Enrollments | What courses is student S001 enrolled in |
| Store memory | Store this message with session demo123: hello |
| Analyze code | Analyze this Python function: def add(a, b): return a + b |
| Decision | Compare trade-offs between option A and option B on cost and speed |
| File stats | Get file statistics for graph.py |

## Security

See [SECURITY.md](SECURITY.md). Never commit `.env` or API keys. Database files (`*.db`) are gitignored.

## License

Educational use for COMPE 475 Microprocessors coursework.

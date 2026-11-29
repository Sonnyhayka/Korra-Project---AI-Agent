# Korra

Korra is a LangGraph agent from my COMPE 475 (Microprocessors) class. One supervisor agent reads your request and hands it to one of four helper agents, each named after a part of a CPU.

| Agent | Like a CPU's | What it does |
|-------|--------------|--------------|
| memory_agent | load/store unit | Saves and looks up chats, students, courses, enrollments and text files in SQLite |
| code_agent | ALU | Checks Python, C and RISC-V code |
| decision_agent | control unit | Compares options and ranks things |
| io_agent | I/O unit | Web search (Tavily), local file stats, and GitHub lookups (fake sample data for now) |

## Setup

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and an OpenAI API key. A Tavily key is optional and turns on real web search.

```bash
cp .env.example .env
```

Put your keys in `.env`, then:

```bash
cd korra
uv sync --extra dev
```

## Run

```bash
cd korra
uv run langgraph dev
```

Open the LangGraph Studio link it prints and start chatting.

Things to try:

- Find information about Alice Johnson
- What courses is student S001 enrolled in
- Analyze this Python function: def add(a, b): return a + b
- Get file statistics for graph.py

## Tests

```bash
cd korra
uv run pytest
```

## Layout

- `korra/graph.py` builds the supervisor
- `korra/agents/` the four helper agents
- `korra/tools/` the tools they call
- `korra/tests/` tests

Never commit `.env` or the `*.db` files. See [SECURITY.md](SECURITY.md).

## License

Educational use for COMPE 475 Microprocessors coursework.

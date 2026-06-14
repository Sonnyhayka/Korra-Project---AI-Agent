# Korra Unified Agent — Design Spec

Date: 2026-06-14
Status: Approved (pending spec review)

## Goal

Refactor the ~20 separated LangGraph agent sections (Project06–Project10) into a single, functional, unified Korra agent that combines every skill/tool into one runnable graph using a supervisor multi-agent architecture. The separated section folders are deleted; the unified agent lives in one clean `korra/` subfolder.

Out of scope: landing page, sign-in/auth, web frontend. (Explicitly dropped by user.)

## Architecture

A supervisor multi-agent built with `langgraph-supervisor`. Korra is the supervisor (CPU control unit). It routes each user query to one of four specialist ReAct sub-agents (`create_react_agent`), receives their results, and composes the final answer. Specialists return control to Korra, which may chain multiple specialists for compound queries.

```
                ┌──────────────────────────┐
   user ───────▶│   KORRA  (supervisor)    │◀──── final answer
                │   = CPU Control Unit      │
                └──────────┬───────────────┘
            handoff ┌──────┼───────┬───────────┐
                    ▼      ▼       ▼           ▼
              memory_agent code_agent decision_agent  io_agent
                 (LSU)      (ALU)     (Branch Unit)   (Fetch/I-O)
```

Model: `gpt-4o-mini` for the supervisor and all specialists (consistency with existing sections). Supervisor low temperature; decision_agent ~0.7; others low.

## Specialists

| Specialist | CPU analogy | Tools | Source |
|---|---|---|---|
| memory_agent | Load-Store Unit | store_conversation, retrieve_conversation_history, query_student_info, query_course_catalog, get_student_enrollments, save_file_to_database, retrieve_file_from_database, list_all_sessions, list_all_files_in_database, search_database | Project10_Section1 |
| code_agent | ALU | analyze_python_code, analyze_c_code, analyze_riscv_code | Project10_Section2 |
| decision_agent | Branch/Control | evaluate_decision, prioritize_items, analyze_tradeoffs, route_query | Project10_Section3 |
| io_agent | Fetch/I-O | tavily_search (real, graceful fallback), file_stats (pure-Python), GitHub mock tools: search_repositories, get_repo_info, list_issues, get_file_contents | Project06–09 |

The memory_agent is backed by a SQLite database (`korra_memory.db`) seeded with the existing sample students and courses.

## Integration decisions

- Tavily web search: real. Reads `TAVILY_API_KEY`. If absent, `tavily_search` returns a "search not configured" message and the rest of the agent keeps working.
- GitHub: mock tools only (no token/Docker required). They return canned, well-formed data.
- file_stats: pure-Python implementation (no C compilation required).
- Checkpointing: none in code. Persistence is provided by the `langgraph dev` / LangGraph Studio platform, which is the correct pattern for that runtime.
- Human-in-the-loop interrupts: not included (kept smooth; can be added later).

## Configuration & security

`.env.example` is rewritten to match the unified agent's actual needs (placeholders only, never real values):

```
OPENAI_API_KEY=
TAVILY_API_KEY=
LANGSMITH_PROJECT=korra
LANGSMITH_API_KEY=
```

- `OPENAI_API_KEY` required; `TAVILY_API_KEY` enables real web search; `LANGSMITH_*` optional tracing. `GITHUB_TOKEN` is removed (GitHub is mocked).
- Real secrets live only in `.env`, which is already gitignored (`.env`, `**/.env`). `.env.example` is the single source of truth for what keys exist, and all code reads them via `os.getenv` after `load_dotenv()`. No key is ever hardcoded.
- Fail fast on a missing required key with a clear message that never prints the key value. Secrets are never logged.

Standard security practices baked into the build:
- SQLite access uses parameterized queries only (no string-interpolated SQL), preventing injection in the memory_agent tools.
- Code analysis tools are static-only: parse/inspect (e.g. `ast.parse` for Python) and never `exec`/`eval`/compile-and-run untrusted input.
- The pure-Python `file_stats` reads metadata defensively, handling missing/permission-denied paths without leaking stack traces.
- Tool errors are returned as readable strings, not raised, so internal details never surface to the model output uncontrolled.
- `*.db` / `*.sqlite` already gitignored, so `korra_memory.db` and its seeded data never get committed.

## Repository cleanup (migration)

The old separated agents are removed and their working capabilities are consolidated into the new `korra/` codebase.

Delete:
- All `Project06_Section*` … `Project10_Section*` directories (graph.py files, tools, PNG screenshots, notebooks, C files, Dockerfiles, pyproject.toml's).
- Empty `agent-chat-ui/` folder.
- `Notes.txt`.

Keep and reuse:
- `README.md` (rewritten for the unified agent), `SECURITY.md`, `.env.example`, `.gitignore`, `docs/` (this spec).

All deleted content remains recoverable through git history.

## Project layout (single subfolder)

The unified codebase lives in `korra/`; `README.md`, `SECURITY.md`, `.env.example`, `.gitignore`, and `docs/` stay at the repo root.

```
korra/
├── graph.py            entrypoint: builds the supervisor, exports `graph`
├── langgraph.json      { "graphs": { "korra": "./graph.py:graph" } }
├── pyproject.toml      deps: langgraph, langgraph-supervisor, langchain-openai, langchain-tavily, python-dotenv
├── agents/
│   ├── __init__.py
│   ├── memory_agent.py     build_memory_agent()
│   ├── code_agent.py       build_code_agent()
│   ├── decision_agent.py   build_decision_agent()
│   └── io_agent.py         build_io_agent()
├── tools/
│   ├── __init__.py
│   ├── database.py     SQLite tools + schema + seed
│   ├── code_analysis.py
│   ├── decision.py
│   └── io_tools.py     tavily, file_stats (python), github mocks
├── prompts.py          supervisor + per-specialist system prompts
├── tests/              pytest unit + smoke tests
└── korra_memory.db     created at runtime, gitignored
```

Rationale for modular layout (not a single graph.py): four agents plus ~20 tools in one file would be too large to reason about or test cleanly. Each module has one clear purpose.

## Data flow

1. User message → Korra supervisor (LLM with handoff tools).
2. Korra selects a specialist and issues a handoff (handled by `langgraph-supervisor`).
3. The specialist runs its ReAct loop over its own tools and returns its result to Korra.
4. Korra optionally hands off to another specialist (compound queries), then writes the final response.
5. Persistence handled by the runtime platform.

## Error handling

- Missing `OPENAI_API_KEY`: fail fast at startup with a clear message (existing pattern).
- Missing `TAVILY_API_KEY`: `tavily_search` returns a "search not configured" message; agent still works.
- DB / file / code tools: catch exceptions internally, return readable error strings, never crash the graph.
- GitHub mocks: always return canned, well-formed data.

## Tool descriptions (constraint)

Code-style rules forbid docstrings, but the tool decorator requires a description for routing. All tools are built with `StructuredTool.from_function(func=..., name=..., description=...)`, supplying the description as a plain short string argument. No docstrings.

## Code-style requirements (apply to all new and ported code)

1. No comments.
2. No decorative dashes / separator lines; no em-dashes in code.
3. No docstrings.
4. No icons / emojis.
5. No vertical alignment padding. Write `import math` and `x = 1`. Keep code compact.

These also apply when porting existing section code (strip comments/docstrings/alignment).

## Testing (TDD)

- Unit tests (pytest, no LLM): every pure tool — DB CRUD + seed, the three code analyzers, the four decision tools, the file_stats fallback, the GitHub mocks, and the Tavily graceful-fallback path.
- Graph smoke test: assert the supervisor graph compiles and exposes the four specialist nodes.
- Optional integration test: one end-to-end routing check per specialist, auto-skipped when no API key is present.

## Run & docs

- `cd korra && pip install -e . && langgraph dev`, then open LangGraph Studio.
- Rewrite the root `README.md` to document the unified agent (currently only documents Section 1).

## Open items / future

- Human-in-the-loop interrupts (deferred).
- Real GitHub MCP (currently mocked).
- C-based file_stats (currently pure-Python).

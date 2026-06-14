# Korra Unified Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the ~20 separated LangGraph sections with one unified Korra supervisor agent in a single `korra/` codebase that combines every tool.

**Architecture:** A `langgraph-supervisor` graph where Korra (supervisor) routes to four `create_react_agent` specialists: memory_agent (SQLite), code_agent (Python/C/RISC-V analysis), decision_agent (evaluation/routing), io_agent (Tavily web search + pure-Python file stats + mock GitHub). Specialists return to the supervisor, which composes the final answer.

**Tech Stack:** Python 3.11+, langgraph, langgraph-supervisor, langchain-openai (gpt-4o-mini), langchain-tavily, langchain-core, python-dotenv, pytest, SQLite.

**Branch:** Work happens on the existing `korra-unified-agent` branch.

**Code-style rules (apply to every file):** no comments, no docstrings, no decorative dashes/separator lines, no icons/emojis, no vertical-alignment padding. Tool descriptions are supplied via `StructuredTool.from_function(func=..., name=..., description=...)`, never docstrings.

---

## File Structure

```
korra/
├── graph.py            build_graph(); exports compiled `graph`
├── langgraph.json      graph entrypoint + env pointer
├── pyproject.toml      deps, packaging, pytest config
├── prompts.py          SUPERVISOR_PROMPT + 4 specialist prompts (plain strings)
├── __init__.py         empty
├── agents/
│   ├── __init__.py     empty
│   ├── memory_agent.py     build_memory_agent()
│   ├── code_agent.py       build_code_agent()
│   ├── decision_agent.py   build_decision_agent()
│   └── io_agent.py         build_io_agent()
├── tools/
│   ├── __init__.py     empty
│   ├── database.py     SQLite schema, seed, 10 tools, DATABASE_TOOLS
│   ├── code_analysis.py    3 static analyzers, CODE_TOOLS
│   ├── decision.py     4 decision tools, DECISION_TOOLS
│   └── io_tools.py     tavily_search, file_stats, 4 github mocks, IO_TOOLS
└── tests/
    ├── __init__.py     empty
    ├── conftest.py     session env defaults
    ├── test_database.py
    ├── test_code_analysis.py
    ├── test_decision.py
    ├── test_io_tools.py
    ├── test_prompts.py
    ├── test_agents.py
    └── test_graph.py
```

Root keeps: `README.md` (rewritten), `SECURITY.md`, `.env.example` (rewritten), `.gitignore`, `docs/`.

---

## Task 1: Scaffold the `korra/` package

**Files:**
- Create: `korra/pyproject.toml`
- Create: `korra/langgraph.json`
- Create: `korra/__init__.py` (empty)
- Create: `korra/agents/__init__.py` (empty)
- Create: `korra/tools/__init__.py` (empty)
- Create: `korra/tests/__init__.py` (empty)
- Create: `korra/tests/conftest.py`

- [ ] **Step 1: Create `korra/pyproject.toml`**

```toml
[project]
name = "korra"
version = "1.0.0"
description = "Korra unified supervisor agent"
requires-python = ">=3.11"
dependencies = [
    "langgraph>=0.2.50",
    "langgraph-supervisor>=0.0.9",
    "langchain-openai>=0.2.0",
    "langchain-tavily>=0.1.0",
    "langchain-core>=0.3.0",
    "python-dotenv>=1.0.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
py-modules = ["graph", "prompts"]
packages = ["agents", "tools"]

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

- [ ] **Step 2: Create `korra/langgraph.json`**

```json
{
    "dependencies": ["."],
    "graphs": {
        "korra": "./graph.py:graph"
    },
    "env": "../.env"
}
```

- [ ] **Step 3: Create the empty package files**

Create `korra/__init__.py`, `korra/agents/__init__.py`, `korra/tools/__init__.py`, `korra/tests/__init__.py`, each as an empty file (zero bytes).

- [ ] **Step 4: Create `korra/tests/conftest.py`**

```python
import os
import tempfile

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("KORRA_DB_PATH", os.path.join(tempfile.gettempdir(), "korra_test_default.db"))
```

- [ ] **Step 5: Verify the package installs**

Run: `cd korra && pip install -e .`
Expected: installs without error (top-level modules `graph`/`prompts` will not import yet because they do not exist; that is fine, install only registers packaging).

- [ ] **Step 6: Commit**

```bash
git add korra/pyproject.toml korra/langgraph.json korra/__init__.py korra/agents/__init__.py korra/tools/__init__.py korra/tests/__init__.py korra/tests/conftest.py
git commit -m "Scaffold korra unified package"
```

---

## Task 2: Database tools (memory unit)

**Files:**
- Create: `korra/tools/database.py`
- Test: `korra/tests/test_database.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from tools import database

@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("KORRA_DB_PATH", str(tmp_path / "test.db"))
    database._INITIALIZED.clear()
    database.initialize_database()
    database.seed_sample_data()
    return database

def test_seed_loads_students(db):
    out = db.query_student_info.invoke({"search_term": "Alice"})
    assert "Alice Johnson" in out
    assert "S001" in out

def test_course_catalog_search(db):
    out = db.query_course_catalog.invoke({"search_term": "COMPE475"})
    assert "Microprocessors" in out

def test_enrollments(db):
    out = db.get_student_enrollments.invoke({"student_id": "S001"})
    assert "COMPE475" in out

def test_store_and_retrieve_conversation(db):
    db.store_conversation.invoke({"session_id": "s1", "role": "user", "content": "hello"})
    out = db.retrieve_conversation_history.invoke({"session_id": "s1"})
    assert "hello" in out

def test_list_sessions(db):
    db.store_conversation.invoke({"session_id": "s2", "role": "user", "content": "hi"})
    out = db.list_all_sessions.invoke({})
    assert "s2" in out

def test_save_and_retrieve_file(db):
    db.save_file_to_database.invoke({"filename": "a.txt", "content": "data"})
    out = db.retrieve_file_from_database.invoke({"filename": "a.txt"})
    assert "data" in out

def test_list_files(db):
    db.save_file_to_database.invoke({"filename": "b.txt", "content": "x"})
    out = db.list_all_files_in_database.invoke({})
    assert "b.txt" in out

def test_search_database(db):
    out = db.search_database.invoke({"query": "Alice"})
    assert "Alice" in out

def test_empty_input_is_handled(db):
    out = db.query_student_info.invoke({"search_term": ""})
    assert "empty" in out.lower()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd korra && pytest tests/test_database.py -v`
Expected: FAIL (module `tools.database` has no such attributes).

- [ ] **Step 3: Implement `korra/tools/database.py`**

```python
import os
import sqlite3
import threading
import mimetypes
from langchain_core.tools import StructuredTool

LOCK = threading.Lock()
_INITIALIZED = set()

def _db_path():
    return os.getenv("KORRA_DB_PATH", "korra_memory.db")

def initialize_database():
    with sqlite3.connect(_db_path()) as conn:
        cur = conn.cursor()
        cur.execute("CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
        cur.execute("CREATE TABLE IF NOT EXISTS students (id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT UNIQUE NOT NULL, name TEXT NOT NULL, major TEXT NOT NULL, gpa REAL NOT NULL, enrollment_year INTEGER NOT NULL, email TEXT)")
        cur.execute("CREATE TABLE IF NOT EXISTS courses (id INTEGER PRIMARY KEY AUTOINCREMENT, course_code TEXT UNIQUE NOT NULL, course_name TEXT NOT NULL, department TEXT NOT NULL, credits INTEGER NOT NULL, instructor TEXT, schedule TEXT)")
        cur.execute("CREATE TABLE IF NOT EXISTS enrollments (id INTEGER PRIMARY KEY AUTOINCREMENT, student_id TEXT NOT NULL, course_code TEXT NOT NULL, semester TEXT NOT NULL, grade TEXT)")
        cur.execute("CREATE TABLE IF NOT EXISTS files (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT UNIQUE NOT NULL, content TEXT NOT NULL, file_size INTEGER NOT NULL, file_type TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
        conn.commit()
    _INITIALIZED.add(_db_path())

def _ensure():
    if _db_path() not in _INITIALIZED:
        initialize_database()

def seed_sample_data():
    _ensure()
    with sqlite3.connect(_db_path()) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM students")
        if cur.fetchone()[0] == 0:
            students = [
                ("S001", "Alice Johnson", "Computer Engineering", 3.85, 2022, "alice.johnson@sdsu.edu"),
                ("S002", "Bob Smith", "Electrical Engineering", 3.45, 2021, "bob.smith@sdsu.edu"),
                ("S003", "Carol Williams", "Computer Science", 3.92, 2023, "carol.williams@sdsu.edu"),
                ("S004", "David Brown", "Computer Engineering", 3.67, 2022, "david.brown@sdsu.edu"),
                ("S005", "Eva Martinez", "Electrical Engineering", 3.78, 2021, "eva.martinez@sdsu.edu"),
            ]
            cur.executemany("INSERT INTO students (student_id, name, major, gpa, enrollment_year, email) VALUES (?, ?, ?, ?, ?, ?)", students)
        cur.execute("SELECT COUNT(*) FROM courses")
        if cur.fetchone()[0] == 0:
            courses = [
                ("COMPE475", "Microprocessors", "Computer Engineering", 3, "Dr. Smith", "MWF 10:00-10:50"),
                ("COMPE375", "Digital Design", "Computer Engineering", 3, "Dr. Jones", "TTh 14:00-15:15"),
                ("CS530", "Systems Programming", "Computer Science", 3, "Dr. Lee", "MWF 11:00-11:50"),
                ("EE440", "Signals and Systems", "Electrical Engineering", 3, "Dr. Chen", "TTh 9:30-10:45"),
                ("COMPE560", "Computer Architecture", "Computer Engineering", 3, "Dr. Garcia", "MWF 13:00-13:50"),
            ]
            cur.executemany("INSERT INTO courses (course_code, course_name, department, credits, instructor, schedule) VALUES (?, ?, ?, ?, ?, ?)", courses)
        cur.execute("SELECT COUNT(*) FROM enrollments")
        if cur.fetchone()[0] == 0:
            enrollments = [
                ("S001", "COMPE475", "Fall 2025", "A"),
                ("S001", "COMPE375", "Fall 2025", "A-"),
                ("S002", "COMPE475", "Fall 2025", "B+"),
                ("S002", "EE440", "Fall 2025", "A"),
                ("S003", "CS530", "Fall 2025", "A"),
                ("S003", "COMPE475", "Fall 2025", "A"),
                ("S004", "COMPE475", "Fall 2025", "B"),
                ("S004", "COMPE560", "Fall 2025", "B+"),
                ("S005", "EE440", "Fall 2025", "A-"),
            ]
            cur.executemany("INSERT INTO enrollments (student_id, course_code, semester, grade) VALUES (?, ?, ?, ?)", enrollments)
        conn.commit()

def _store_conversation(session_id: str, role: str, content: str) -> str:
    if not session_id.strip() or not role.strip() or not content:
        return "Error: session_id, role, and content cannot be empty"
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        conn.execute("INSERT INTO conversations (session_id, role, content) VALUES (?, ?, ?)", (session_id.strip(), role.strip(), content))
        conn.commit()
    return f"Stored message for session '{session_id.strip()}'"

def _retrieve_conversation_history(session_id: str) -> str:
    if not session_id.strip():
        return "Error: session_id cannot be empty"
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT role, content, timestamp FROM conversations WHERE session_id = ? ORDER BY timestamp ASC", (session_id.strip(),)).fetchall()
    if not rows:
        return f"No history for session '{session_id.strip()}'"
    out = f"History for session {session_id.strip()} ({len(rows)} messages)\n"
    for role, content, ts in rows:
        out += f"[{ts}] {role}: {content}\n"
    return out

def _list_all_sessions() -> str:
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT session_id, COUNT(*) FROM conversations GROUP BY session_id ORDER BY MAX(timestamp) DESC").fetchall()
    if not rows:
        return "No sessions found"
    out = f"Sessions ({len(rows)})\n"
    for session_id, count in rows:
        out += f"{session_id}: {count} messages\n"
    return out

def _query_student_info(search_term: str) -> str:
    if not search_term.strip():
        return "Error: search term cannot be empty"
    term = f"%{search_term.strip()}%"
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT student_id, name, major, gpa, enrollment_year, email FROM students WHERE student_id LIKE ? OR name LIKE ? OR major LIKE ?", (term, term, term)).fetchall()
    if not rows:
        return f"No students match '{search_term.strip()}'"
    out = f"Students ({len(rows)})\n"
    for sid, name, major, gpa, year, email in rows:
        out += f"{name} ({sid}) major {major} gpa {gpa:.2f} year {year} email {email}\n"
    return out

def _query_course_catalog(search_term: str) -> str:
    if not search_term.strip():
        return "Error: search term cannot be empty"
    term = f"%{search_term.strip()}%"
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT course_code, course_name, department, credits, instructor, schedule FROM courses WHERE course_code LIKE ? OR course_name LIKE ? OR department LIKE ?", (term, term, term)).fetchall()
    if not rows:
        return f"No courses match '{search_term.strip()}'"
    out = f"Courses ({len(rows)})\n"
    for code, name, dept, credits, instructor, schedule in rows:
        out += f"{code} {name} dept {dept} credits {credits} instructor {instructor} schedule {schedule}\n"
    return out

def _get_student_enrollments(student_id: str) -> str:
    if not student_id.strip():
        return "Error: student_id cannot be empty"
    sid = student_id.strip()
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        student = conn.execute("SELECT name FROM students WHERE student_id = ?", (sid,)).fetchone()
        if not student:
            return f"Student '{sid}' not found"
        rows = conn.execute("SELECT e.course_code, c.course_name, e.semester, e.grade FROM enrollments e JOIN courses c ON e.course_code = c.course_code WHERE e.student_id = ? ORDER BY e.semester DESC", (sid,)).fetchall()
    if not rows:
        return f"No enrollments for {student[0]} ({sid})"
    out = f"Enrollments for {student[0]} ({sid})\n"
    for code, name, semester, grade in rows:
        out += f"{code} {name} {semester} grade {grade or 'In Progress'}\n"
    return out

def _save_file_to_database(filename: str, content: str) -> str:
    if not filename.strip() or not content:
        return "Error: filename and content cannot be empty"
    name = filename.strip()
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        if conn.execute("SELECT id FROM files WHERE filename = ?", (name,)).fetchone():
            return f"File '{name}' already exists"
        size = len(content.encode("utf-8"))
        ftype = mimetypes.guess_type(name)[0] or "unknown"
        conn.execute("INSERT INTO files (filename, content, file_size, file_type) VALUES (?, ?, ?, ?)", (name, content, size, ftype))
        conn.commit()
    return f"Saved '{name}' ({size} bytes, {ftype})"

def _retrieve_file_from_database(filename: str) -> str:
    if not filename.strip():
        return "Error: filename cannot be empty"
    name = filename.strip()
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        row = conn.execute("SELECT content, file_size, file_type, created_at FROM files WHERE filename = ?", (name,)).fetchone()
    if not row:
        return f"File '{name}' not found"
    content, size, ftype, created = row
    return f"File {name} ({size} bytes, {ftype}, created {created})\n{content}"

def _list_all_files_in_database() -> str:
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT filename, file_size, file_type, created_at FROM files ORDER BY created_at DESC").fetchall()
    if not rows:
        return "No files stored"
    out = f"Files ({len(rows)})\n"
    for name, size, ftype, created in rows:
        out += f"{name} {size} bytes {ftype} created {created}\n"
    return out

def _search_database(query: str, table: str = "all") -> str:
    if not query.strip():
        return "Error: query cannot be empty"
    term = f"%{query.strip()}%"
    table = table.strip().lower()
    results = []
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        if table in ("students", "all"):
            results += [("Student", r[0], r[1], r[2]) for r in conn.execute("SELECT student_id, name, major, '' FROM students WHERE student_id LIKE ? OR name LIKE ? OR major LIKE ?", (term, term, term)).fetchall()]
        if table in ("courses", "all"):
            results += [("Course", r[0], r[1], r[2]) for r in conn.execute("SELECT course_code, course_name, department, '' FROM courses WHERE course_code LIKE ? OR course_name LIKE ? OR department LIKE ?", (term, term, term)).fetchall()]
        if table in ("files", "all"):
            results += [("File", r[0], r[1], "") for r in conn.execute("SELECT filename, file_type, '', '' FROM files WHERE filename LIKE ? OR content LIKE ?", (term, term)).fetchall()]
        if table in ("conversations", "all"):
            results += [("Conversation", r[0], r[1], r[2]) for r in conn.execute("SELECT session_id, role, substr(content, 1, 50), '' FROM conversations WHERE content LIKE ? OR session_id LIKE ?", (term, term)).fetchall()]
    if not results:
        return f"No results for '{query.strip()}'"
    out = f"Results for '{query.strip()}' ({len(results)})\n"
    for kind, a, b, c in results:
        out += f"[{kind}] {a}: {b} {c}\n"
    return out

store_conversation = StructuredTool.from_function(func=_store_conversation, name="store_conversation", description="Store a conversation message by session id, role, and content")
retrieve_conversation_history = StructuredTool.from_function(func=_retrieve_conversation_history, name="retrieve_conversation_history", description="Retrieve all messages for a session id")
list_all_sessions = StructuredTool.from_function(func=_list_all_sessions, name="list_all_sessions", description="List all conversation sessions with message counts")
query_student_info = StructuredTool.from_function(func=_query_student_info, name="query_student_info", description="Find students by id, name, or major")
query_course_catalog = StructuredTool.from_function(func=_query_course_catalog, name="query_course_catalog", description="Search courses by code, name, or department")
get_student_enrollments = StructuredTool.from_function(func=_get_student_enrollments, name="get_student_enrollments", description="List course enrollments for a student id")
save_file_to_database = StructuredTool.from_function(func=_save_file_to_database, name="save_file_to_database", description="Save a text file by filename and content")
retrieve_file_from_database = StructuredTool.from_function(func=_retrieve_file_from_database, name="retrieve_file_from_database", description="Retrieve a stored file by filename")
list_all_files_in_database = StructuredTool.from_function(func=_list_all_files_in_database, name="list_all_files_in_database", description="List all stored files")
search_database = StructuredTool.from_function(func=_search_database, name="search_database", description="Search students, courses, files, and conversations by keyword")

DATABASE_TOOLS = [store_conversation, retrieve_conversation_history, list_all_sessions, query_student_info, query_course_catalog, get_student_enrollments, save_file_to_database, retrieve_file_from_database, list_all_files_in_database, search_database]
```

- [ ] **Step 4: Run to verify pass**

Run: `cd korra && pytest tests/test_database.py -v`
Expected: PASS (9 passed).

- [ ] **Step 5: Commit**

```bash
git add korra/tools/database.py korra/tests/test_database.py
git commit -m "Add database memory tools with tests"
```

---

## Task 3: Code analysis tools (ALU)

**Files:**
- Create: `korra/tools/code_analysis.py`
- Test: `korra/tests/test_code_analysis.py`

- [ ] **Step 1: Write the failing tests**

```python
from tools import code_analysis as ca

def test_python_valid():
    out = ca.analyze_python_code.invoke({"code": "def f(x):\n    return x + 1\n"})
    assert "Syntax: valid" in out
    assert "Functions: 1" in out

def test_python_syntax_error():
    out = ca.analyze_python_code.invoke({"code": "def f(:\n"})
    assert "Syntax error" in out

def test_c_leak_warning():
    out = ca.analyze_c_code.invoke({"code": "int *p = malloc(8);\n"})
    assert "leak" in out.lower()

def test_c_balanced():
    out = ca.analyze_c_code.invoke({"code": "int *p = malloc(8);\nfree(p);\n"})
    assert "balanced" in out.lower()

def test_riscv_classifies_r_type():
    out = ca.analyze_riscv_code.invoke({"code": "add x1, x2, x3\n"})
    assert "R-type: 1" in out
    assert "Instructions: 1" in out
```

- [ ] **Step 2: Run to verify failure**

Run: `cd korra && pytest tests/test_code_analysis.py -v`
Expected: FAIL (no such attributes).

- [ ] **Step 3: Implement `korra/tools/code_analysis.py`**

```python
import ast
import re
from langchain_core.tools import StructuredTool

def _analyze_python_code(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"Python analysis\nSyntax error at line {e.lineno}: {e.msg}"
    nodes = list(ast.walk(tree))
    functions = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in nodes)
    classes = sum(isinstance(n, ast.ClassDef) for n in nodes)
    loops = sum(isinstance(n, (ast.For, ast.While)) for n in nodes)
    conditionals = sum(isinstance(n, ast.If) for n in nodes)
    imports = sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes)
    out = "Python analysis\n"
    out += "Syntax: valid\n"
    out += f"Lines: {len(code.splitlines())}\n"
    out += f"Functions: {functions}\n"
    out += f"Classes: {classes}\n"
    out += f"Loops: {loops}\n"
    out += f"Conditionals: {conditionals}\n"
    out += f"Imports: {imports}"
    return out

def _analyze_c_code(code: str) -> str:
    allocations = len(re.findall(r"\b(malloc|calloc|realloc)\b", code))
    frees = len(re.findall(r"\bfree\b", code))
    pointers = len(re.findall(r"\*", code))
    includes = len(re.findall(r"#\s*include", code))
    out = "C analysis\n"
    out += f"Lines: {len(code.splitlines())}\n"
    out += f"Includes: {includes}\n"
    out += f"Allocations: {allocations}\n"
    out += f"Frees: {frees}\n"
    out += f"Pointer tokens: {pointers}\n"
    if allocations > frees:
        out += "Warning: more allocations than frees, possible memory leak"
    else:
        out += "Allocation and free counts look balanced"
    return out

def _analyze_riscv_code(code: str) -> str:
    r_type = {"add", "sub", "and", "or", "xor", "sll", "srl", "sra", "slt", "sltu"}
    i_type = {"addi", "andi", "ori", "xori", "slli", "srli", "lw", "lb", "lh", "jalr"}
    s_type = {"sw", "sb", "sh"}
    b_type = {"beq", "bne", "blt", "bge", "bltu", "bgeu"}
    counts = {"R": 0, "I": 0, "S": 0, "B": 0, "other": 0}
    instructions = 0
    for raw in code.splitlines():
        line = raw.split("#")[0].strip()
        if not line or line.endswith(":"):
            continue
        mnemonic = line.replace(",", " ").split()[0].lower()
        instructions += 1
        if mnemonic in r_type:
            counts["R"] += 1
        elif mnemonic in i_type:
            counts["I"] += 1
        elif mnemonic in s_type:
            counts["S"] += 1
        elif mnemonic in b_type:
            counts["B"] += 1
        else:
            counts["other"] += 1
    out = "RISC-V analysis\n"
    out += f"Instructions: {instructions}\n"
    out += f"R-type: {counts['R']}\n"
    out += f"I-type: {counts['I']}\n"
    out += f"S-type: {counts['S']}\n"
    out += f"B-type: {counts['B']}\n"
    out += f"Other: {counts['other']}"
    return out

analyze_python_code = StructuredTool.from_function(func=_analyze_python_code, name="analyze_python_code", description="Statically analyze Python code for syntax and structure")
analyze_c_code = StructuredTool.from_function(func=_analyze_c_code, name="analyze_c_code", description="Statically analyze C code for memory allocation and pointers")
analyze_riscv_code = StructuredTool.from_function(func=_analyze_riscv_code, name="analyze_riscv_code", description="Classify RISC-V assembly instructions by type")

CODE_TOOLS = [analyze_python_code, analyze_c_code, analyze_riscv_code]
```

- [ ] **Step 4: Run to verify pass**

Run: `cd korra && pytest tests/test_code_analysis.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add korra/tools/code_analysis.py korra/tests/test_code_analysis.py
git commit -m "Add code analysis tools with tests"
```

---

## Task 4: Decision tools (Branch unit)

**Files:**
- Create: `korra/tools/decision.py`
- Test: `korra/tests/test_decision.py`

- [ ] **Step 1: Write the failing tests**

```python
from tools import decision as d

def test_evaluate_decision():
    out = d.evaluate_decision.invoke({"options": ["A", "B"], "criteria": ["cost"], "context": "pick one"})
    assert "A" in out and "cost" in out

def test_prioritize_items():
    out = d.prioritize_items.invoke({"items": ["task1", "task2"], "priority_factors": "urgency"})
    assert "task1" in out and "urgency" in out

def test_analyze_tradeoffs():
    out = d.analyze_tradeoffs.invoke({"option_a": "X", "option_b": "Y", "comparison_aspects": ["speed"]})
    assert "X" in out and "Y" in out and "speed" in out

def test_route_query():
    out = d.route_query.invoke({"query": "where to go", "available_strategies": ["s1", "s2"]})
    assert "where to go" in out and "s1" in out
```

- [ ] **Step 2: Run to verify failure**

Run: `cd korra && pytest tests/test_decision.py -v`
Expected: FAIL (no such attributes).

- [ ] **Step 3: Implement `korra/tools/decision.py`**

```python
from langchain_core.tools import StructuredTool

def _evaluate_decision(options: list[str], criteria: list[str], context: str) -> str:
    out = "Decision evaluation\n"
    out += f"Context: {context}\n"
    out += "Options:\n"
    for i, opt in enumerate(options, 1):
        out += f"{i}. {opt}\n"
    out += "Criteria:\n"
    for i, crit in enumerate(criteria, 1):
        out += f"{i}. {crit}\n"
    out += "Evaluation matrix ready"
    return out

def _prioritize_items(items: list[str], priority_factors: str) -> str:
    out = "Priority assessment\n"
    out += f"Factors: {priority_factors}\n"
    out += "Items:\n"
    for i, item in enumerate(items, 1):
        out += f"{i}. {item}\n"
    out += "Ready for ranking"
    return out

def _analyze_tradeoffs(option_a: str, option_b: str, comparison_aspects: list[str]) -> str:
    out = "Trade-off analysis\n"
    out += f"Option A: {option_a}\n"
    out += f"Option B: {option_b}\n"
    out += "Aspects:\n"
    for aspect in comparison_aspects:
        out += f"{aspect}\n"
    out += "Ready for evaluation"
    return out

def _route_query(query: str, available_strategies: list[str]) -> str:
    out = "Query routing\n"
    out += f"Query: {query}\n"
    out += "Strategies:\n"
    for i, strategy in enumerate(available_strategies, 1):
        out += f"{i}. {strategy}\n"
    out += "Ready to select path"
    return out

evaluate_decision = StructuredTool.from_function(func=_evaluate_decision, name="evaluate_decision", description="Evaluate options against criteria for a decision")
prioritize_items = StructuredTool.from_function(func=_prioritize_items, name="prioritize_items", description="Prioritize items by given factors")
analyze_tradeoffs = StructuredTool.from_function(func=_analyze_tradeoffs, name="analyze_tradeoffs", description="Compare two options across aspects")
route_query = StructuredTool.from_function(func=_route_query, name="route_query", description="Route a query among available strategies")

DECISION_TOOLS = [evaluate_decision, prioritize_items, analyze_tradeoffs, route_query]
```

- [ ] **Step 4: Run to verify pass**

Run: `cd korra && pytest tests/test_decision.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add korra/tools/decision.py korra/tests/test_decision.py
git commit -m "Add decision tools with tests"
```

---

## Task 5: IO tools (Fetch/I-O unit)

**Files:**
- Create: `korra/tools/io_tools.py`
- Test: `korra/tests/test_io_tools.py`

- [ ] **Step 1: Write the failing tests**

```python
from tools import io_tools as io

def test_tavily_fallback(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    out = io.tavily_search.invoke({"query": "anything"})
    assert "not configured" in out.lower()

def test_file_stats_text(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("alpha beta\ngamma\n", encoding="utf-8")
    out = io.file_stats.invoke({"path": str(f)})
    assert "Lines: 2" in out
    assert "Words: 3" in out

def test_file_stats_missing():
    out = io.file_stats.invoke({"path": "no_such_file_12345.txt"})
    assert "not found" in out.lower()

def test_github_search_mock():
    out = io.search_repositories.invoke({"query": "langgraph"})
    assert "langgraph" in out

def test_github_repo_info_mock():
    out = io.get_repo_info.invoke({"owner": "octocat", "repo": "hello"})
    assert "octocat/hello" in out

def test_github_issues_mock():
    out = io.list_issues.invoke({"owner": "octocat", "repo": "hello"})
    assert "octocat/hello" in out

def test_github_file_contents_mock():
    out = io.get_file_contents.invoke({"owner": "octocat", "repo": "hello", "path": "README.md"})
    assert "README.md" in out
```

- [ ] **Step 2: Run to verify failure**

Run: `cd korra && pytest tests/test_io_tools.py -v`
Expected: FAIL (no such attributes).

- [ ] **Step 3: Implement `korra/tools/io_tools.py`**

```python
import os
from pathlib import Path
from langchain_core.tools import StructuredTool

def _tavily_search(query: str) -> str:
    if not os.getenv("TAVILY_API_KEY"):
        return "Web search is not configured. Set TAVILY_API_KEY to enable it."
    from langchain_tavily import TavilySearch
    search = TavilySearch(max_results=3)
    return str(search.invoke({"query": query}))

def _file_stats(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return f"Path not found: {path}"
    try:
        st = p.stat()
    except PermissionError:
        return f"Permission denied: {path}"
    if p.is_dir():
        try:
            entries = sum(1 for _ in p.iterdir())
        except PermissionError:
            return f"Permission denied: {path}"
        return f"Directory: {path}\nEntries: {entries}\nSize bytes: {st.st_size}"
    try:
        text = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, PermissionError):
        return f"File: {path}\nSize bytes: {st.st_size}\nBinary or unreadable, no text stats"
    return f"File: {path}\nSize bytes: {st.st_size}\nLines: {len(text.splitlines())}\nWords: {len(text.split())}\nChars: {len(text)}"

def _search_repositories(query: str) -> str:
    return f"GitHub search results for '{query}'\n1. {query}-core stars 1500 language Python\n2. {query}-examples stars 820 language Python"

def _get_repo_info(owner: str, repo: str) -> str:
    return f"Repository {owner}/{repo}\nDescription: sample repository\nStars: 1200\nForks: 240\nLanguage: Python\nOpen issues: 5"

def _list_issues(owner: str, repo: str) -> str:
    return f"Open issues for {owner}/{repo}\n1. Fix typo in README (open)\n2. Add unit tests (open)\n3. Improve error handling (open)"

def _get_file_contents(owner: str, repo: str, path: str) -> str:
    return f"Contents of {path} in {owner}/{repo}\nSample File\nprint('hello from korra')"

tavily_search = StructuredTool.from_function(func=_tavily_search, name="tavily_search", description="Search the web for current information")
file_stats = StructuredTool.from_function(func=_file_stats, name="file_stats", description="Report size and line, word, and character counts for a local path")
search_repositories = StructuredTool.from_function(func=_search_repositories, name="search_repositories", description="Search GitHub repositories by keyword")
get_repo_info = StructuredTool.from_function(func=_get_repo_info, name="get_repo_info", description="Get summary info for a GitHub repository")
list_issues = StructuredTool.from_function(func=_list_issues, name="list_issues", description="List open issues for a GitHub repository")
get_file_contents = StructuredTool.from_function(func=_get_file_contents, name="get_file_contents", description="Get the contents of a file in a GitHub repository")

IO_TOOLS = [tavily_search, file_stats, search_repositories, get_repo_info, list_issues, get_file_contents]
```

- [ ] **Step 4: Run to verify pass**

Run: `cd korra && pytest tests/test_io_tools.py -v`
Expected: PASS (7 passed).

- [ ] **Step 5: Commit**

```bash
git add korra/tools/io_tools.py korra/tests/test_io_tools.py
git commit -m "Add io tools with tests"
```

---

## Task 6: Prompts module

**Files:**
- Create: `korra/prompts.py`
- Test: `korra/tests/test_prompts.py`

- [ ] **Step 1: Write the failing test**

```python
import prompts

def test_prompts_present():
    for name in ["SUPERVISOR_PROMPT", "MEMORY_PROMPT", "CODE_PROMPT", "DECISION_PROMPT", "IO_PROMPT"]:
        value = getattr(prompts, name)
        assert isinstance(value, str) and len(value) > 20
```

- [ ] **Step 2: Run to verify failure**

Run: `cd korra && pytest tests/test_prompts.py -v`
Expected: FAIL (module `prompts` not found).

- [ ] **Step 3: Implement `korra/prompts.py`**

```python
SUPERVISOR_PROMPT = (
    "You are Korra, the control unit of a microprocessor-inspired multi-agent system for COMPE 475. "
    "Route each user request to the right specialist and synthesize a clear final answer. "
    "memory_agent handles database storage and retrieval of students, courses, enrollments, conversations, and files. "
    "code_agent analyzes Python, C, and RISC-V code. "
    "decision_agent evaluates options, prioritizes, compares trade-offs, and routes choices. "
    "io_agent does web search, file statistics, and GitHub lookups. "
    "Hand off to more than one specialist when a request needs it. Do not perform specialist work yourself."
)

MEMORY_PROMPT = (
    "You are Korra's memory unit. Use the database tools to store and retrieve conversations, students, "
    "courses, enrollments, and files. Return clear, structured results and confirm writes."
)

CODE_PROMPT = (
    "You are Korra's code analysis unit. Use the analysis tools to inspect Python, C, and RISC-V code, "
    "then report syntax, structure, and likely issues in plain language."
)

DECISION_PROMPT = (
    "You are Korra's decision unit. Use the decision tools to evaluate options, prioritize items, compare "
    "trade-offs, and route choices, then give a clear recommendation with reasoning."
)

IO_PROMPT = (
    "You are Korra's input output unit. Use web search, file statistics, and GitHub tools to fetch external "
    "information. Clearly state when a capability is not configured."
)
```

- [ ] **Step 4: Run to verify pass**

Run: `cd korra && pytest tests/test_prompts.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add korra/prompts.py korra/tests/test_prompts.py
git commit -m "Add agent prompts"
```

---

## Task 7: Specialist agents

**Files:**
- Create: `korra/agents/memory_agent.py`
- Create: `korra/agents/code_agent.py`
- Create: `korra/agents/decision_agent.py`
- Create: `korra/agents/io_agent.py`
- Test: `korra/tests/test_agents.py`

- [ ] **Step 1: Write the failing tests**

```python
from agents.memory_agent import build_memory_agent
from agents.code_agent import build_code_agent
from agents.decision_agent import build_decision_agent
from agents.io_agent import build_io_agent

def test_memory_agent_name():
    assert build_memory_agent().name == "memory_agent"

def test_code_agent_name():
    assert build_code_agent().name == "code_agent"

def test_decision_agent_name():
    assert build_decision_agent().name == "decision_agent"

def test_io_agent_name():
    assert build_io_agent().name == "io_agent"
```

The session `conftest.py` already sets a dummy `OPENAI_API_KEY` and a `KORRA_DB_PATH`, so constructing the agents performs no network calls.

- [ ] **Step 2: Run to verify failure**

Run: `cd korra && pytest tests/test_agents.py -v`
Expected: FAIL (modules not found).

- [ ] **Step 3: Implement `korra/agents/memory_agent.py`**

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from tools.database import DATABASE_TOOLS, initialize_database, seed_sample_data
from prompts import MEMORY_PROMPT

def build_memory_agent():
    initialize_database()
    seed_sample_data()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    return create_react_agent(llm, DATABASE_TOOLS, prompt=MEMORY_PROMPT, name="memory_agent")
```

- [ ] **Step 4: Implement `korra/agents/code_agent.py`**

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from tools.code_analysis import CODE_TOOLS
from prompts import CODE_PROMPT

def build_code_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    return create_react_agent(llm, CODE_TOOLS, prompt=CODE_PROMPT, name="code_agent")
```

- [ ] **Step 5: Implement `korra/agents/decision_agent.py`**

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from tools.decision import DECISION_TOOLS
from prompts import DECISION_PROMPT

def build_decision_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    return create_react_agent(llm, DECISION_TOOLS, prompt=DECISION_PROMPT, name="decision_agent")
```

- [ ] **Step 6: Implement `korra/agents/io_agent.py`**

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from tools.io_tools import IO_TOOLS
from prompts import IO_PROMPT

def build_io_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    return create_react_agent(llm, IO_TOOLS, prompt=IO_PROMPT, name="io_agent")
```

- [ ] **Step 7: Run to verify pass**

Run: `cd korra && pytest tests/test_agents.py -v`
Expected: PASS (4 passed).

- [ ] **Step 8: Commit**

```bash
git add korra/agents/memory_agent.py korra/agents/code_agent.py korra/agents/decision_agent.py korra/agents/io_agent.py korra/tests/test_agents.py
git commit -m "Add specialist react agents"
```

---

## Task 8: Supervisor graph

**Files:**
- Create: `korra/graph.py`
- Test: `korra/tests/test_graph.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest

def test_graph_builds():
    import graph
    assert graph.graph is not None

def test_missing_key_raises(monkeypatch):
    import graph
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        graph.build_graph()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd korra && pytest tests/test_graph.py -v`
Expected: FAIL (module `graph` not found).

- [ ] **Step 3: Implement `korra/graph.py`**

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph_supervisor import create_supervisor
from agents.memory_agent import build_memory_agent
from agents.code_agent import build_code_agent
from agents.decision_agent import build_decision_agent
from agents.io_agent import build_io_agent
from prompts import SUPERVISOR_PROMPT

load_dotenv()

def build_graph():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required. Set it in your .env file.")
    specialists = [build_memory_agent(), build_code_agent(), build_decision_agent(), build_io_agent()]
    supervisor_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    workflow = create_supervisor(specialists, model=supervisor_model, prompt=SUPERVISOR_PROMPT)
    return workflow.compile()

graph = build_graph()
```

- [ ] **Step 4: Run to verify pass**

Run: `cd korra && pytest tests/test_graph.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Run the whole suite**

Run: `cd korra && pytest -v`
Expected: PASS (all tests green).

- [ ] **Step 6: Commit**

```bash
git add korra/graph.py korra/tests/test_graph.py
git commit -m "Add Korra supervisor graph"
```

---

## Task 9: Rewrite `.env.example`

**Files:**
- Modify: `.env.example` (repo root)

- [ ] **Step 1: Replace the contents of `.env.example`**

```
OPENAI_API_KEY=
TAVILY_API_KEY=
LANGSMITH_PROJECT=korra
LANGSMITH_API_KEY=
```

- [ ] **Step 2: Confirm `.env` is gitignored**

Run: `git check-ignore .env`
Expected: prints `.env` (already ignored).

- [ ] **Step 3: Commit**

```bash
git add .env.example
git commit -m "Update env example for unified agent"
```

---

## Task 10: Repository cleanup

**Files:**
- Delete: all `Project06_Section*`, `Project07_Section*`, `Project08_Section*`, `Project09_Section*`, `Project10_Section*` directories
- Delete: `agent-chat-ui/`
- Delete: `Notes.txt`

- [ ] **Step 1: Remove the separated sections and cruft**

```bash
git rm -r "Project06_Section1" "Project06_Section2" "Project06_Section3" "Project06_Section4" "Project06_Section5" "Project06_Section6" "Project06_Section7" "Project06_Section8" "Project06_Section9" "Project07_Section2" "Project07_Section3" "Project08_Section1" "Project08_Section2" "Project08_Section3" "Project09_Section1" "Project09_Section2" "Project09_Section3" "Project10_Section1" "Project10_Section2" "Project10_Section3"
git rm -r "Notes.txt"
```

The empty `agent-chat-ui/` folder is untracked by git (it holds no files), so remove it from disk:

Run: `rmdir "agent-chat-ui"` (PowerShell) or confirm it is already gone.

- [ ] **Step 2: Verify what remains**

Run: `git status` and `ls`
Expected: top level shows `korra/`, `docs/`, `README.md`, `SECURITY.md`, `.env.example`, `.gitignore` and no `Project*` directories.

- [ ] **Step 3: Commit**

```bash
git commit -m "Remove separated agent sections, consolidate into korra"
```

---

## Task 11: Rewrite `README.md`

**Files:**
- Modify: `README.md` (repo root)

- [ ] **Step 1: Replace `README.md` with unified documentation**

````markdown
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
  prompts.py          supervisor and specialist prompts
  agents/             four specialist builders
  tools/              database, code analysis, decision, io tools
  tests/              pytest suite
```

## Prerequisites

- Python 3.11 or higher
- An OpenAI API key
- A Tavily API key (optional, enables real web search)

## Setup

```bash
cp .env.example .env
```

Edit `.env` and set at least `OPENAI_API_KEY`. Then install:

```bash
cd korra
pip install -e .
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
langgraph dev
```

Open LangGraph Studio at the URL printed by the dev server.

## Test

```bash
cd korra
pip install -e ".[dev]"
pytest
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
| Web and files | Get file statistics for korra/graph.py |

## Security

See [SECURITY.md](SECURITY.md). Never commit `.env` or API keys. Database files (`*.db`) are gitignored.

## License

Educational use for COMPE 475 Microprocessors coursework.
````

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "Rewrite README for unified Korra agent"
```

---

## Task 12: Final verification

- [ ] **Step 1: Run the full test suite from a clean state**

Run: `cd korra && pip install -e ".[dev]" && pytest -v`
Expected: all tests pass.

- [ ] **Step 2: Verify the graph imports as the langgraph entrypoint**

Run: `cd korra && python -c "import graph; print(type(graph.graph).__name__)"`
Expected: prints a compiled graph type name (for example `CompiledStateGraph`) with no error.

- [ ] **Step 3: Confirm no stray Project directories remain**

Run: `ls` at repo root
Expected: `korra/`, `docs/`, `README.md`, `SECURITY.md`, `.env.example`, `.gitignore` only.

- [ ] **Step 4: Final commit if anything is outstanding**

```bash
git status
git add -A
git commit -m "Finalize Korra unified agent"
```

---

## Self-Review Notes

- Spec coverage: supervisor + 4 specialists (Tasks 7, 8), all tool groups (Tasks 2-5), Tavily real with fallback and GitHub mock and pure-Python file_stats (Task 5), prompts (Task 6), env/key management and security via parameterized SQL + static-only analyzers + readable error strings + gitignored secrets/db (Tasks 2, 3, 5, 9), repository cleanup (Task 10), README (Task 11), tests for every tool plus graph smoke test (all tasks), run instructions (Task 11, 12). All spec sections map to tasks.
- Type/name consistency: tool list names (`DATABASE_TOOLS`, `CODE_TOOLS`, `DECISION_TOOLS`, `IO_TOOLS`), agent builder names and `.name` values (`memory_agent`, `code_agent`, `decision_agent`, `io_agent`), and `build_graph`/`graph` are used consistently across tasks.
- No placeholders: every code and test step contains complete content.

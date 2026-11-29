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

def _like_pattern(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"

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
        rows = conn.execute("SELECT role, content, timestamp FROM conversations WHERE session_id = ? ORDER BY timestamp ASC, id ASC", (session_id.strip(),)).fetchall()
    if not rows:
        return f"No history for session '{session_id.strip()}'"
    out = f"History for session {session_id.strip()} ({len(rows)} messages)\n"
    for role, content, ts in rows:
        out += f"[{ts}] {role}: {content}\n"
    return out

def _list_all_sessions() -> str:
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT session_id, COUNT(*) FROM conversations GROUP BY session_id ORDER BY MAX(timestamp) DESC, MAX(id) DESC").fetchall()
    if not rows:
        return "No sessions found"
    out = f"Sessions ({len(rows)})\n"
    for session_id, count in rows:
        out += f"{session_id}: {count} messages\n"
    return out

def _query_student_info(search_term: str) -> str:
    if not search_term.strip():
        return "Error: search term cannot be empty"
    term = _like_pattern(search_term.strip())
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT student_id, name, major, gpa, enrollment_year, email FROM students WHERE student_id LIKE ? ESCAPE '\\' OR name LIKE ? ESCAPE '\\' OR major LIKE ? ESCAPE '\\'", (term, term, term)).fetchall()
    if not rows:
        return f"No students match '{search_term.strip()}'"
    out = f"Students ({len(rows)})\n"
    for sid, name, major, gpa, year, email in rows:
        out += f"{name} ({sid}) major {major} gpa {gpa:.2f} year {year} email {email}\n"
    return out

def _query_course_catalog(search_term: str) -> str:
    if not search_term.strip():
        return "Error: search term cannot be empty"
    term = _like_pattern(search_term.strip())
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        rows = conn.execute("SELECT course_code, course_name, department, credits, instructor, schedule FROM courses WHERE course_code LIKE ? ESCAPE '\\' OR course_name LIKE ? ESCAPE '\\' OR department LIKE ? ESCAPE '\\'", (term, term, term)).fetchall()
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
        rows = conn.execute("SELECT filename, file_size, file_type, created_at FROM files ORDER BY created_at DESC, id DESC").fetchall()
    if not rows:
        return "No files stored"
    out = f"Files ({len(rows)})\n"
    for name, size, ftype, created in rows:
        out += f"{name} {size} bytes {ftype} created {created}\n"
    return out

def _search_database(query: str, table: str = "all") -> str:
    if not query.strip():
        return "Error: query cannot be empty"
    term = _like_pattern(query.strip())
    table = table.strip().lower()
    results = []
    _ensure()
    with LOCK, sqlite3.connect(_db_path()) as conn:
        if table in ("students", "all"):
            results += [("Student", r[0], r[1], r[2]) for r in conn.execute("SELECT student_id, name, major, '' FROM students WHERE student_id LIKE ? ESCAPE '\\' OR name LIKE ? ESCAPE '\\' OR major LIKE ? ESCAPE '\\'", (term, term, term)).fetchall()]
        if table in ("courses", "all"):
            results += [("Course", r[0], r[1], r[2]) for r in conn.execute("SELECT course_code, course_name, department, '' FROM courses WHERE course_code LIKE ? ESCAPE '\\' OR course_name LIKE ? ESCAPE '\\' OR department LIKE ? ESCAPE '\\'", (term, term, term)).fetchall()]
        if table in ("files", "all"):
            results += [("File", r[0], r[1], "") for r in conn.execute("SELECT filename, file_type, '', '' FROM files WHERE filename LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\'", (term, term)).fetchall()]
        if table in ("conversations", "all"):
            results += [("Conversation", r[0], r[1], r[2]) for r in conn.execute("SELECT session_id, role, substr(content, 1, 50), '' FROM conversations WHERE content LIKE ? ESCAPE '\\' OR session_id LIKE ? ESCAPE '\\'", (term, term)).fetchall()]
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

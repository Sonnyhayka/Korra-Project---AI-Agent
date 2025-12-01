#!/usr/bin/env python3
"""
File: database_tool.py
Author: Sonny 
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 10 – Korra – Multi-Agent Specialization
Section: 1 – Database Search Agent (Memory/Load-Store Unit)
Date Created: November 30, 2025
Version: 6.0
License: Educational Use
"""

import sqlite3
import os
import logging
import threading
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
import mimetypes
import json

from langchain_core.tools import tool

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
db_log = logging.getLogger("database_tool")

DATABASE_PATH = "korra_memory.db"
LOCK = threading.Lock()

def initialize_database() -> None:
    with sqlite3.connect(DATABASE_PATH) as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                major TEXT NOT NULL,
                gpa REAL NOT NULL,
                enrollment_year INTEGER NOT NULL,
                email TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course_code TEXT UNIQUE NOT NULL,
                course_name TEXT NOT NULL,
                department TEXT NOT NULL,
                credits INTEGER NOT NULL,
                instructor TEXT,
                schedule TEXT
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                course_code TEXT NOT NULL,
                semester TEXT NOT NULL,
                grade TEXT,
                FOREIGN KEY (student_id) REFERENCES students(student_id),
                FOREIGN KEY (course_code) REFERENCES courses(course_code)
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT UNIQUE NOT NULL,
                content TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_type TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_session_id ON conversations(session_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_student_id ON students(student_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_course_code ON courses(course_code)")
        
        conn.commit()
        db_log.info("Database initialized successfully")

def seed_sample_data() -> None:
    with sqlite3.connect(DATABASE_PATH) as conn:
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM students")
        if cursor.fetchone()[0] == 0:
            students = [
                ("S001", "Alice Johnson", "Computer Engineering", 3.85, 2022, "alice.johnson@sdsu.edu"),
                ("S002", "Bob Smith", "Electrical Engineering", 3.45, 2021, "bob.smith@sdsu.edu"),
                ("S003", "Carol Williams", "Computer Science", 3.92, 2023, "carol.williams@sdsu.edu"),
                ("S004", "David Brown", "Computer Engineering", 3.67, 2022, "david.brown@sdsu.edu"),
                ("S005", "Eva Martinez", "Electrical Engineering", 3.78, 2021, "eva.martinez@sdsu.edu"),
            ]
            cursor.executemany(
                "INSERT INTO students (student_id, name, major, gpa, enrollment_year, email) VALUES (?, ?, ?, ?, ?, ?)",
                students
            )
            db_log.info("Seeded %d sample students", len(students))
        
        cursor.execute("SELECT COUNT(*) FROM courses")
        if cursor.fetchone()[0] == 0:
            courses = [
                ("COMPE475", "Microprocessors", "Computer Engineering", 3, "Dr. Smith", "MWF 10:00-10:50"),
                ("COMPE375", "Digital Design", "Computer Engineering", 3, "Dr. Jones", "TTh 14:00-15:15"),
                ("CS530", "Systems Programming", "Computer Science", 3, "Dr. Lee", "MWF 11:00-11:50"),
                ("EE440", "Signals and Systems", "Electrical Engineering", 3, "Dr. Chen", "TTh 9:30-10:45"),
                ("COMPE560", "Computer Architecture", "Computer Engineering", 3, "Dr. Garcia", "MWF 13:00-13:50"),
            ]
            cursor.executemany(
                "INSERT INTO courses (course_code, course_name, department, credits, instructor, schedule) VALUES (?, ?, ?, ?, ?, ?)",
                courses
            )
            db_log.info("Seeded %d sample courses", len(courses))
        
        cursor.execute("SELECT COUNT(*) FROM enrollments")
        if cursor.fetchone()[0] == 0:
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
            cursor.executemany(
                "INSERT INTO enrollments (student_id, course_code, semester, grade) VALUES (?, ?, ?, ?)",
                enrollments
            )
            db_log.info("Seeded %d sample enrollments", len(enrollments))
        
        conn.commit()

@tool
def store_conversation(session_id: str, role: str, content: str) -> str:
    """
    Store a conversation message in the database for later retrieval.
    
    Args:
        session_id: Unique identifier for the conversation session
        role: The role of the message sender (user or assistant)
        content: The message content to store
    
    Returns:
        str: Success message or error description
    """
    if not session_id or not session_id.strip():
        return "❌ Error: Session ID cannot be empty"
    if not role or not role.strip():
        return "❌ Error: Role cannot be empty"
    if not content:
        return "❌ Error: Content cannot be empty"
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversations (session_id, role, content) VALUES (?, ?, ?)",
                (session_id.strip(), role.strip(), content)
            )
            conn.commit()
            db_log.info("Stored conversation message for session: %s", session_id)
            return f"✅ Conversation message stored successfully for session '{session_id}'"

@tool
def retrieve_conversation_history(session_id: str) -> str:
    """
    Retrieve all conversation messages for a specific session.
    
    Args:
        session_id: Unique identifier for the conversation session
    
    Returns:
        str: Formatted conversation history or error message
    """
    if not session_id or not session_id.strip():
        return "❌ Error: Session ID cannot be empty"
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT role, content, timestamp FROM conversations WHERE session_id = ? ORDER BY timestamp ASC",
                (session_id.strip(),)
            )
            messages = cursor.fetchall()
            
            if not messages:
                return f"📭 No conversation history found for session '{session_id}'"
            
            response = f"📜 Conversation History for Session: {session_id}\n"
            response += f"📊 Total Messages: {len(messages)}\n"
            response += "=" * 50 + "\n"
            
            for role, content, timestamp in messages:
                response += f"\n[{timestamp}] {role.upper()}:\n{content}\n"
            
            db_log.info("Retrieved %d messages for session: %s", len(messages), session_id)
            return response

@tool
def list_all_sessions() -> str:
    """
    List all conversation sessions stored in the database.
    
    Returns:
        str: Formatted list of all sessions with message counts
    """
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT session_id, COUNT(*) as msg_count, 
                       MIN(timestamp) as first_msg, MAX(timestamp) as last_msg
                FROM conversations 
                GROUP BY session_id 
                ORDER BY last_msg DESC
            """)
            sessions = cursor.fetchall()
            
            if not sessions:
                return "📭 No conversation sessions found in database"
            
            response = f"📊 Found {len(sessions)} Conversation Sessions\n"
            response += "=" * 50 + "\n"
            
            for session_id, msg_count, first_msg, last_msg in sessions:
                response += f"\n📁 Session: {session_id}"
                response += f"\n   Messages: {msg_count}"
                response += f"\n   First: {first_msg}"
                response += f"\n   Last: {last_msg}\n"
            
            return response

@tool
def query_student_info(search_term: str) -> str:
    """
    Query student information by student ID, name, or major.
    
    Args:
        search_term: Student ID, name, or major to search for
    
    Returns:
        str: Formatted student information or error message
    """
    if not search_term or not search_term.strip():
        return "❌ Error: Search term cannot be empty"
    
    search_term = search_term.strip()
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT student_id, name, major, gpa, enrollment_year, email
                FROM students 
                WHERE student_id LIKE ? OR name LIKE ? OR major LIKE ?
            """, (f"%{search_term}%", f"%{search_term}%", f"%{search_term}%"))
            
            students = cursor.fetchall()
            
            if not students:
                return f"📭 No students found matching '{search_term}'"
            
            response = f"🎓 Found {len(students)} Student(s)\n"
            response += "=" * 50 + "\n"
            
            for student_id, name, major, gpa, enrollment_year, email in students:
                response += f"\n👤 {name} ({student_id})"
                response += f"\n   📚 Major: {major}"
                response += f"\n   📊 GPA: {gpa:.2f}"
                response += f"\n   📅 Enrolled: {enrollment_year}"
                response += f"\n   📧 Email: {email}\n"
            
            db_log.info("Found %d students matching: %s", len(students), search_term)
            return response

@tool
def query_course_catalog(search_term: str) -> str:
    """
    Search the course catalog by course code, name, or department.
    
    Args:
        search_term: Course code, name, or department to search for
    
    Returns:
        str: Formatted course information or error message
    """
    if not search_term or not search_term.strip():
        return "❌ Error: Search term cannot be empty"
    
    search_term = search_term.strip()
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT course_code, course_name, department, credits, instructor, schedule
                FROM courses 
                WHERE course_code LIKE ? OR course_name LIKE ? OR department LIKE ?
            """, (f"%{search_term}%", f"%{search_term}%", f"%{search_term}%"))
            
            courses = cursor.fetchall()
            
            if not courses:
                return f"📭 No courses found matching '{search_term}'"
            
            response = f"📚 Found {len(courses)} Course(s)\n"
            response += "=" * 50 + "\n"
            
            for course_code, course_name, department, credits, instructor, schedule in courses:
                response += f"\n📖 {course_code}: {course_name}"
                response += f"\n   🏛️ Department: {department}"
                response += f"\n   📊 Credits: {credits}"
                response += f"\n   👨‍🏫 Instructor: {instructor}"
                response += f"\n   🕐 Schedule: {schedule}\n"
            
            db_log.info("Found %d courses matching: %s", len(courses), search_term)
            return response

@tool
def get_student_enrollments(student_id: str) -> str:
    """
    Get all course enrollments for a specific student.
    
    Args:
        student_id: The student's ID
    
    Returns:
        str: Formatted enrollment information or error message
    """
    if not student_id or not student_id.strip():
        return "❌ Error: Student ID cannot be empty"
    
    student_id = student_id.strip()
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT name FROM students WHERE student_id = ?", (student_id,))
            student = cursor.fetchone()
            
            if not student:
                return f"❌ Error: Student '{student_id}' not found"
            
            student_name = student[0]
            
            cursor.execute("""
                SELECT e.course_code, c.course_name, e.semester, e.grade
                FROM enrollments e
                JOIN courses c ON e.course_code = c.course_code
                WHERE e.student_id = ?
                ORDER BY e.semester DESC
            """, (student_id,))
            
            enrollments = cursor.fetchall()
            
            if not enrollments:
                return f"📭 No enrollments found for student '{student_name}' ({student_id})"
            
            response = f"📋 Enrollments for {student_name} ({student_id})\n"
            response += "=" * 50 + "\n"
            
            for course_code, course_name, semester, grade in enrollments:
                response += f"\n📖 {course_code}: {course_name}"
                response += f"\n   📅 Semester: {semester}"
                response += f"\n   📊 Grade: {grade or 'In Progress'}\n"
            
            db_log.info("Found %d enrollments for student: %s", len(enrollments), student_id)
            return response

@tool
def save_file_to_database(filename: str, content: str) -> str:
    """
    Save a file to the database for persistent storage.
    
    Args:
        filename: Name of the file to save
        content: Text content of the file
    
    Returns:
        str: Success message or error description
    """
    if not filename or not filename.strip():
        return "❌ Error: Filename cannot be empty"
    if not content:
        return "❌ Error: Content cannot be empty"
    
    filename = filename.strip()
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT id FROM files WHERE filename = ?", (filename,))
            if cursor.fetchone():
                return f"❌ Error: File '{filename}' already exists. Use update operation instead."
            
            file_size = len(content.encode('utf-8'))
            mime_type, _ = mimetypes.guess_type(filename)
            file_type = mime_type or 'unknown'
            
            cursor.execute(
                "INSERT INTO files (filename, content, file_size, file_type) VALUES (?, ?, ?, ?)",
                (filename, content, file_size, file_type)
            )
            conn.commit()
            
            db_log.info("File saved: %s (%d bytes)", filename, file_size)
            return f"✅ File '{filename}' saved successfully! Size: {file_size} bytes, Type: {file_type}"

@tool
def retrieve_file_from_database(filename: str) -> str:
    """
    Retrieve a file's content from the database.
    
    Args:
        filename: Name of the file to retrieve
    
    Returns:
        str: File content with metadata or error message
    """
    if not filename or not filename.strip():
        return "❌ Error: Filename cannot be empty"
    
    filename = filename.strip()
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT content, file_size, file_type, created_at, updated_at FROM files WHERE filename = ?",
                (filename,)
            )
            result = cursor.fetchone()
            
            if not result:
                return f"❌ Error: File '{filename}' not found in database"
            
            content, file_size, file_type, created_at, updated_at = result
            
            response = f"📄 File: {filename} ({file_size} bytes, {file_type})\n"
            response += f"📅 Created: {created_at}\n"
            response += f"📅 Updated: {updated_at}\n"
            response += f"\n📝 Content:\n{content}"
            
            db_log.info("File retrieved: %s", filename)
            return response

@tool
def list_all_files_in_database() -> str:
    """
    List all files stored in the database.
    
    Returns:
        str: Formatted list of all files with metadata
    """
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT filename, file_size, file_type, created_at FROM files ORDER BY created_at DESC"
            )
            files = cursor.fetchall()
            
            if not files:
                return "📊 Database is empty. No files stored yet."
            
            total_files = len(files)
            total_size = sum(f[1] for f in files)
            
            response = f"📊 Database contains {total_files} file(s) ({total_size} bytes total)\n"
            response += "=" * 50 + "\n"
            
            for filename, file_size, file_type, created_at in files:
                response += f"\n📄 {filename} ({file_size} bytes, {file_type})"
                response += f"\n   📅 Created: {created_at}\n"
            
            return response

@tool
def search_database(query: str, table: str = "all") -> str:
    """
    Perform a general search across database tables.
    
    Args:
        query: The search term to look for
        table: Table to search in (students, courses, files, conversations, or all)
    
    Returns:
        str: Search results or error message
    """
    if not query or not query.strip():
        return "❌ Error: Search query cannot be empty"
    
    query = query.strip()
    table = table.strip().lower()
    
    results = []
    
    with LOCK:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            
            if table in ["students", "all"]:
                cursor.execute("""
                    SELECT 'Student' as type, student_id, name, major 
                    FROM students 
                    WHERE student_id LIKE ? OR name LIKE ? OR major LIKE ?
                """, (f"%{query}%", f"%{query}%", f"%{query}%"))
                results.extend(cursor.fetchall())
            
            if table in ["courses", "all"]:
                cursor.execute("""
                    SELECT 'Course' as type, course_code, course_name, department 
                    FROM courses 
                    WHERE course_code LIKE ? OR course_name LIKE ? OR department LIKE ?
                """, (f"%{query}%", f"%{query}%", f"%{query}%"))
                results.extend(cursor.fetchall())
            
            if table in ["files", "all"]:
                cursor.execute("""
                    SELECT 'File' as type, filename, file_type, '' 
                    FROM files 
                    WHERE filename LIKE ? OR content LIKE ?
                """, (f"%{query}%", f"%{query}%"))
                results.extend(cursor.fetchall())
            
            if table in ["conversations", "all"]:
                cursor.execute("""
                    SELECT 'Conversation' as type, session_id, role, substr(content, 1, 50) 
                    FROM conversations 
                    WHERE content LIKE ? OR session_id LIKE ?
                """, (f"%{query}%", f"%{query}%"))
                results.extend(cursor.fetchall())
    
    if not results:
        return f"📭 No results found for '{query}' in {table}"
    
    response = f"🔍 Search Results for '{query}'\n"
    response += f"📊 Found {len(results)} result(s)\n"
    response += "=" * 50 + "\n"
    
    for result in results:
        response += f"\n[{result[0]}] {result[1]}: {result[2]}"
        if result[3]:
            response += f" - {result[3]}"
        response += "\n"
    
    db_log.info("Search found %d results for: %s", len(results), query)
    return response

initialize_database()
seed_sample_data()

__all__ = [
    'store_conversation',
    'retrieve_conversation_history',
    'list_all_sessions',
    'query_student_info',
    'query_course_catalog',
    'get_student_enrollments',
    'save_file_to_database',
    'retrieve_file_from_database',
    'list_all_files_in_database',
    'search_database'
]

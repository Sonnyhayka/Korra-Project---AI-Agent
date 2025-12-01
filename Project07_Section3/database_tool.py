"""
File: database_tool.py
Author: Son Huynh
Email: shuynh7815@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 07 – Korra – SQL Database Integration
Date Created: November 9, 2025
Version: 1.0
License: Educational Use

Description:
    This file implements a comprehensive SQL database integration tool for
    Module 07, Section 3 of COMPE 475. Students learn to combine knowledge
    from Module 06 (custom tools, LangGraph integration) with new database
    persistence capabilities using SQLite.
    
    Key features implemented:
        • SQLite database backend for file storage
        • Complete CRUD (Create, Read, Update, Delete) operations
        • Comprehensive error handling and validation
        • Thread-safe database operations
        • Automatic schema creation and migration
        • Professional logging and debugging
        • Integration with LangGraph tool architecture
        
    Database Schema:
        CREATE TABLE files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE NOT NULL,
            content TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            file_type TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
    CRUD Operations Available:
        1. CREATE: save_file_to_database(filename, content)
        2. READ: retrieve_file_from_database(filename)
        3. UPDATE: update_file_in_database(filename, new_content)
        4. DELETE: delete_file_from_database(filename)
        5. LIST: list_all_files_in_database()
        
    Integration with Module 06 Knowledge:
        • Custom tool creation patterns (@tool decorator)
        • LangGraph tool node architecture
        • Separated tool execution environment
        • Professional error handling and logging
        • Function documentation standards
        
    Architecture Integration:
        User Query → Korra (LLM) → Database Tool Decision
                                        ↓
                    SQLite Database ← Database Operations
                                        ↓
                    Results → Formatted Response → User
                                        
    This demonstrates advanced AI agent capabilities:
        • Persistent data storage beyond conversation memory
        • File management through natural language
        • Database operations via conversational interface
        • Integration of multiple knowledge domains
        • Professional software development practices
        
Usage Examples:
    "Save this Python code to a file called 'hello.py'"
    "Show me all files in the database"
    "Retrieve the contents of 'hello.py'"
    "Update 'hello.py' with new code"
    "Delete the file 'hello.py'"
    
Learning Objectives:
    • SQL database design and implementation
    • CRUD operation development
    • Database integration with AI agents
    • Error handling in database operations
    • Thread-safe programming practices
    • Professional tool documentation
"""

# ============================================================
# IMPORTS
# ============================================================

import sqlite3
import os
import logging
import threading
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
import mimetypes

from langchain_core.tools import tool

# ============================================================
# LOGGING SETUP
# ============================================================

# Configure logging for database operations
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
db_log = logging.getLogger("database_tool")

# ============================================================
# DATABASE CONFIGURATION
# ============================================================

# Database file path - store in current working directory
DATABASE_PATH = "korra_files.db"
LOCK = threading.Lock()  # Thread safety for concurrent operations

# ============================================================
# DATABASE SCHEMA AND INITIALIZATION
# ============================================================

def initialize_database() -> None:
    """
    Initialize the SQLite database and create the files table if it doesn't exist.
    
    This function creates the database schema following best practices:
        • Primary key with auto-increment for unique identification
        • Unique constraint on filename to prevent duplicates
        • Timestamps for audit trail (created_at, updated_at)
        • File metadata storage (size, type)
        • Proper NULL constraints for data integrity
        
    The schema is designed for:
        • File content storage and retrieval
        • Version tracking with timestamps
        • File type identification for proper handling
        • Efficient querying with indexed filename
        
    Raises:
        sqlite3.Error: If database creation or schema setup fails
        
    Returns:
        None
    """
    try:
        with sqlite3.connect(DATABASE_PATH) as conn:
            cursor = conn.cursor()
            
            # Create files table with comprehensive schema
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
            
            # Create index on filename for efficient lookups
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_filename ON files(filename)
            """)
            
            # Create index on timestamps for chronological queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_created_at ON files(created_at)
            """)
            
            conn.commit()
            db_log.info("Database initialized successfully with files table")
            
    except sqlite3.Error as e:
        db_log.error("Failed to initialize database: %s", e)
        raise


def get_file_type(filename: str) -> str:
    """
    Determine the MIME type of a file based on its extension.
    
    Uses Python's mimetypes module to identify file types, which helps
    with proper file handling and display in the application.
    
    Args:
        filename (str): The name of the file including extension
        
    Returns:
        str: MIME type string (e.g., 'text/plain', 'application/json')
             or 'unknown' if type cannot be determined
             
    Examples:
        get_file_type("script.py") → "text/x-python"
        get_file_type("data.json") → "application/json"
        get_file_type("document.txt") → "text/plain"
    """
    mime_type, _ = mimetypes.guess_type(filename)
    return mime_type or 'unknown'


# ============================================================
# CRUD OPERATIONS - CREATE
# ============================================================

@tool
def save_file_to_database(filename: str, content: str) -> str:
    """
    Save a new file to the database with comprehensive validation and error handling.
    
    This tool creates a new file record in the database, storing the filename,
    content, and metadata. It prevents duplicate filenames and validates input
    data before insertion.
    
    Features:
        • Input validation for filename and content
        • Duplicate filename prevention
        • Automatic file size calculation
        • MIME type detection and storage
        • Timestamp tracking for audit trail
        • Thread-safe database operations
        • Comprehensive error reporting
        
    Args:
        filename (str): Name of the file to save (must be unique)
        content (str): Text content of the file
        
    Returns:
        str: Success message with file details or error description
        
    Raises:
        ValueError: If filename or content is empty/invalid
        sqlite3.IntegrityError: If filename already exists
        sqlite3.Error: For other database operation failures
        
    Examples:
        save_file_to_database("hello.py", "print('Hello, World!')")
        → "✅ File 'hello.py' saved successfully! Size: 22 bytes, Type: text/x-python"
        
        save_file_to_database("", "content")
        → "❌ Error: Filename cannot be empty"
        
        save_file_to_database("existing.py", "new content")
        → "❌ Error: File 'existing.py' already exists. Use update operation instead."
    """
    # Input validation
    if not filename or not filename.strip():
        return "❌ Error: Filename cannot be empty"
    
    if not content:
        return "❌ Error: Content cannot be empty"
    
    # Clean filename (remove extra whitespace)
    filename = filename.strip()
    
    try:
        with LOCK:  # Thread safety
            with sqlite3.connect(DATABASE_PATH) as conn:
                cursor = conn.cursor()
                
                # Check if file already exists
                cursor.execute("SELECT id FROM files WHERE filename = ?", (filename,))
                if cursor.fetchone():
                    return f"❌ Error: File '{filename}' already exists. Use update operation instead."
                
                # Calculate file metadata
                file_size = len(content.encode('utf-8'))
                file_type = get_file_type(filename)
                
                # Insert new file record
                cursor.execute("""
                    INSERT INTO files (filename, content, file_size, file_type)
                    VALUES (?, ?, ?, ?)
                """, (filename, content, file_size, file_type))
                
                conn.commit()
                
                # Log successful operation
                db_log.info("File saved: %s (%d bytes)", filename, file_size)
                
                return (f"✅ File '{filename}' saved successfully! "
                       f"Size: {file_size} bytes, Type: {file_type}")
                
    except sqlite3.IntegrityError as e:
        error_msg = f"❌ Database constraint error: {e}"
        db_log.error("Integrity error saving file %s: %s", filename, e)
        return error_msg
        
    except sqlite3.Error as e:
        error_msg = f"❌ Database error: {e}"
        db_log.error("Database error saving file %s: %s", filename, e)
        return error_msg
        
    except Exception as e:
        error_msg = f"❌ Unexpected error: {e}"
        db_log.error("Unexpected error saving file %s: %s", filename, e)
        return error_msg


# ============================================================
# CRUD OPERATIONS - READ
# ============================================================

@tool
def retrieve_file_from_database(filename: str) -> str:
    """
    Retrieve a file's content and metadata from the database.
    
    This tool fetches a file by its filename and returns the content along
    with useful metadata like creation time, file size, and type.
    
    Features:
        • Case-sensitive filename matching
        • Complete file metadata retrieval
        • Formatted output with file information
        • Error handling for missing files
        • Thread-safe database access
        
    Args:
        filename (str): Name of the file to retrieve
        
    Returns:
        str: File content with metadata or error message
        
    Examples:
        retrieve_file_from_database("hello.py")
        → "📄 File: hello.py (22 bytes, text/x-python)
           📅 Created: 2025-11-09 10:30:45
           📝 Content:
           print('Hello, World!')"
           
        retrieve_file_from_database("missing.txt")
        → "❌ Error: File 'missing.txt' not found in database"
    """
    # Input validation
    if not filename or not filename.strip():
        return "❌ Error: Filename cannot be empty"
    
    filename = filename.strip()
    
    try:
        with LOCK:  # Thread safety
            with sqlite3.connect(DATABASE_PATH) as conn:
                cursor = conn.cursor()
                
                # Fetch file with all metadata
                cursor.execute("""
                    SELECT content, file_size, file_type, created_at, updated_at
                    FROM files 
                    WHERE filename = ?
                """, (filename,))
                
                result = cursor.fetchone()
                
                if not result:
                    return f"❌ Error: File '{filename}' not found in database"
                
                content, file_size, file_type, created_at, updated_at = result
                
                # Format response with metadata
                response = f"""📄 File: {filename} ({file_size} bytes, {file_type})
📅 Created: {created_at}
📅 Updated: {updated_at}

📝 Content:
{content}"""
                
                db_log.info("File retrieved: %s", filename)
                return response
                
    except sqlite3.Error as e:
        error_msg = f"❌ Database error: {e}"
        db_log.error("Database error retrieving file %s: %s", filename, e)
        return error_msg
        
    except Exception as e:
        error_msg = f"❌ Unexpected error: {e}"
        db_log.error("Unexpected error retrieving file %s: %s", filename, e)
        return error_msg


# ============================================================
# CRUD OPERATIONS - UPDATE
# ============================================================

@tool
def update_file_in_database(filename: str, new_content: str) -> str:
    """
    Update an existing file's content in the database.
    
    This tool modifies the content of an existing file while preserving
    the creation timestamp and updating the modification timestamp.
    
    Features:
        • Existence validation before update
        • Content validation and size recalculation
        • Automatic timestamp update
        • File type re-evaluation (in case extension changed)
        • Complete audit trail maintenance
        
    Args:
        filename (str): Name of the file to update
        new_content (str): New content for the file
        
    Returns:
        str: Success message with updated details or error description
        
    Examples:
        update_file_in_database("hello.py", "print('Hello, Updated World!')")
        → "✅ File 'hello.py' updated successfully! New size: 31 bytes"
        
        update_file_in_database("missing.py", "content")
        → "❌ Error: File 'missing.py' not found. Use save operation instead."
    """
    # Input validation
    if not filename or not filename.strip():
        return "❌ Error: Filename cannot be empty"
    
    if new_content is None:  # Allow empty content updates
        return "❌ Error: Content cannot be None"
    
    filename = filename.strip()
    
    try:
        with LOCK:  # Thread safety
            with sqlite3.connect(DATABASE_PATH) as conn:
                cursor = conn.cursor()
                
                # Check if file exists
                cursor.execute("SELECT id FROM files WHERE filename = ?", (filename,))
                if not cursor.fetchone():
                    return f"❌ Error: File '{filename}' not found. Use save operation instead."
                
                # Calculate new file metadata
                new_file_size = len(new_content.encode('utf-8'))
                new_file_type = get_file_type(filename)
                
                # Update file with new content and metadata
                cursor.execute("""
                    UPDATE files 
                    SET content = ?, 
                        file_size = ?, 
                        file_type = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE filename = ?
                """, (new_content, new_file_size, new_file_type, filename))
                
                conn.commit()
                
                # Log successful operation
                db_log.info("File updated: %s (new size: %d bytes)", filename, new_file_size)
                
                return (f"✅ File '{filename}' updated successfully! "
                       f"New size: {new_file_size} bytes")
                
    except sqlite3.Error as e:
        error_msg = f"❌ Database error: {e}"
        db_log.error("Database error updating file %s: %s", filename, e)
        return error_msg
        
    except Exception as e:
        error_msg = f"❌ Unexpected error: {e}"
        db_log.error("Unexpected error updating file %s: %s", filename, e)
        return error_msg


# ============================================================
# CRUD OPERATIONS - DELETE
# ============================================================

@tool
def delete_file_from_database(filename: str) -> str:
    """
    Delete a file from the database permanently.
    
    This tool removes a file record completely from the database.
    The operation is irreversible, so it includes confirmation in the response.
    
    Features:
        • Existence validation before deletion
        • Safe deletion with transaction support
        • Confirmation message with file details
        • Audit logging for security
        • Thread-safe operations
        
    Args:
        filename (str): Name of the file to delete
        
    Returns:
        str: Success confirmation or error message
        
    Examples:
        delete_file_from_database("old_script.py")
        → "✅ File 'old_script.py' deleted successfully!"
        
        delete_file_from_database("missing.py")
        → "❌ Error: File 'missing.py' not found"
    """
    # Input validation
    if not filename or not filename.strip():
        return "❌ Error: Filename cannot be empty"
    
    filename = filename.strip()
    
    try:
        with LOCK:  # Thread safety
            with sqlite3.connect(DATABASE_PATH) as conn:
                cursor = conn.cursor()
                
                # Check if file exists before deletion
                cursor.execute("SELECT file_size FROM files WHERE filename = ?", (filename,))
                result = cursor.fetchone()
                
                if not result:
                    return f"❌ Error: File '{filename}' not found"
                
                file_size = result[0]
                
                # Delete the file
                cursor.execute("DELETE FROM files WHERE filename = ?", (filename,))
                conn.commit()
                
                # Log successful deletion
                db_log.info("File deleted: %s (%d bytes)", filename, file_size)
                
                return f"✅ File '{filename}' deleted successfully!"
                
    except sqlite3.Error as e:
        error_msg = f"❌ Database error: {e}"
        db_log.error("Database error deleting file %s: %s", filename, e)
        return error_msg
        
    except Exception as e:
        error_msg = f"❌ Unexpected error: {e}"
        db_log.error("Unexpected error deleting file %s: %s", filename, e)
        return error_msg


# ============================================================
# CRUD OPERATIONS - LIST/QUERY
# ============================================================

@tool
def list_all_files_in_database() -> str:
    """
    List all files stored in the database with their metadata.
    
    This tool provides a comprehensive overview of all stored files,
    including file count, total storage used, and detailed file information.
    
    Features:
        • Complete file inventory
        • Storage statistics calculation
        • Sorted output by creation date (newest first)
        • File type categorization
        • Empty database handling
        • Formatted tabular output
        
    Returns:
        str: Formatted list of all files with metadata or empty message
        
    Examples:
        list_all_files_in_database()
        → "📊 Database contains 3 files (245 bytes total)
           
           📄 hello.py (22 bytes, text/x-python)
              📅 Created: 2025-11-09 10:30:45
           
           📄 data.json (156 bytes, application/json)
              📅 Created: 2025-11-09 10:25:30
           
           📄 readme.txt (67 bytes, text/plain)
              📅 Created: 2025-11-09 10:20:15"
    """
    try:
        with LOCK:  # Thread safety
            with sqlite3.connect(DATABASE_PATH) as conn:
                cursor = conn.cursor()
                
                # Get all files with metadata, sorted by creation date (newest first)
                cursor.execute("""
                    SELECT filename, file_size, file_type, created_at, updated_at
                    FROM files 
                    ORDER BY created_at DESC
                """)
                
                files = cursor.fetchall()
                
                if not files:
                    return "📊 Database is empty. No files stored yet."
                
                # Calculate statistics
                total_files = len(files)
                total_size = sum(file[1] for file in files)
                
                # Build formatted response
                response = f"📊 Database contains {total_files} file{'s' if total_files != 1 else ''} ({total_size} bytes total)\n"
                
                for filename, file_size, file_type, created_at, updated_at in files:
                    response += f"\n📄 {filename} ({file_size} bytes, {file_type})"
                    response += f"\n   📅 Created: {created_at}"
                    
                    # Show update time only if different from creation time
                    if updated_at != created_at:
                        response += f"\n   📅 Updated: {updated_at}"
                
                db_log.info("Listed %d files from database", total_files)
                return response
                
    except sqlite3.Error as e:
        error_msg = f"❌ Database error: {e}"
        db_log.error("Database error listing files: %s", e)
        return error_msg
        
    except Exception as e:
        error_msg = f"❌ Unexpected error: {e}"
        db_log.error("Unexpected error listing files: %s", e)
        return error_msg


# ============================================================
# DATABASE UTILITY FUNCTIONS
# ============================================================

def get_database_stats() -> Dict[str, Any]:
    """
    Get comprehensive database statistics for monitoring and debugging.
    
    This utility function provides detailed information about the database
    state, useful for system monitoring and troubleshooting.
    
    Returns:
        Dict[str, Any]: Database statistics including file counts, sizes, types
        
    Example:
        {
            'total_files': 5,
            'total_size_bytes': 1024,
            'file_types': {'text/x-python': 3, 'text/plain': 2},
            'database_size_kb': 4.2,
            'oldest_file': '2025-11-09 10:00:00',
            'newest_file': '2025-11-09 10:30:00'
        }
    """
    try:
        with LOCK:
            with sqlite3.connect(DATABASE_PATH) as conn:
                cursor = conn.cursor()
                
                # Basic counts and sizes
                cursor.execute("SELECT COUNT(*), SUM(file_size) FROM files")
                total_files, total_size = cursor.fetchone()
                total_size = total_size or 0
                
                # File type distribution
                cursor.execute("""
                    SELECT file_type, COUNT(*) 
                    FROM files 
                    GROUP BY file_type
                """)
                file_types = dict(cursor.fetchall())
                
                # Date range
                cursor.execute("""
                    SELECT MIN(created_at), MAX(created_at) 
                    FROM files
                """)
                oldest, newest = cursor.fetchone()
                
                # Database file size
                db_size_bytes = os.path.getsize(DATABASE_PATH) if os.path.exists(DATABASE_PATH) else 0
                
                return {
                    'total_files': total_files,
                    'total_size_bytes': total_size,
                    'file_types': file_types,
                    'database_size_kb': round(db_size_bytes / 1024, 2),
                    'oldest_file': oldest,
                    'newest_file': newest
                }
                
    except Exception as e:
        db_log.error("Error getting database stats: %s", e)
        return {'error': str(e)}


# ============================================================
# INITIALIZATION
# ============================================================

# Initialize database when module is imported
try:
    initialize_database()
    db_log.info("Database tool initialized successfully")
    
    # Log current database status
    stats = get_database_stats()
    if 'error' not in stats:
        db_log.info("Database stats: %d files, %d bytes total", 
                   stats['total_files'], stats['total_size_bytes'])
    
except Exception as e:
    db_log.error("Failed to initialize database tool: %s", e)
    raise

# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    'save_file_to_database',
    'retrieve_file_from_database',
    'update_file_in_database',
    'delete_file_from_database',
    'list_all_files_in_database',
    'get_database_stats',
    'initialize_database'
]
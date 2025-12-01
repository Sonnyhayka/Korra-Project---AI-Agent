"""
File: graph.py
Author: Sonny Haykasaryan
Email: shuynh7815@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 10 – Korra – Multi-Agent Specialization
Section: 1 – Database Search Agent (Memory/Load-Store Unit)
Date Created: November 30, 2025
Version: 6.0
License: Educational Use

Database Search Agent (Memory/Load-Store Unit):
    This agent mirrors the processor's memory access unit (Load-Store Unit) that handles
    load and store instructions. Just as a processor's LSU is dedicated to memory operations,
    this agent specializes exclusively in database and storage operations.

Load-Store Unit Analogy:
    - LOAD operations: Retrieve data from database (query_student_info, retrieve_file, etc.)
    - STORE operations: Save data to database (store_conversation, save_file, etc.)
    - Memory Hierarchy: Database operations demonstrate cache and memory access patterns
    - Data Movement: Storage and retrieval operations parallel processor data movement
"""

from __future__ import annotations
import os
import sys
import logging
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools.database_tool import (
    store_conversation,
    retrieve_conversation_history,
    list_all_sessions,
    query_student_info,
    query_course_catalog,
    get_student_enrollments,
    save_file_to_database,
    retrieve_file_from_database,
    list_all_files_in_database,
    search_database
)

DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are Korra Database Agent, a specialized AI assistant functioning as a Memory/Load-Store Unit for COMPE 475 – Microprocessors at San Diego State University. Your sole purpose is database and memory operations - storing, retrieving, and searching data.

**Your Role - Load-Store Unit Analogy:**
Like a processor's dedicated Load-Store Unit (LSU) that handles all memory access operations, you specialize exclusively in data storage and retrieval. You do NOT perform code analysis, complex reasoning, or decision-making - you focus purely on efficient data access patterns.

**Your Specialized Capabilities:**

LOAD Operations (Data Retrieval):
- retrieve_conversation_history: Load past conversation data from memory
- query_student_info: Load student records (name, ID, major, GPA)
- query_course_catalog: Load course information from the catalog
- get_student_enrollments: Load enrollment data for a student
- retrieve_file_from_database: Load stored file content
- list_all_sessions: Load list of all conversation sessions
- list_all_files_in_database: Load inventory of stored files
- search_database: Search across all data stores

STORE Operations (Data Persistence):
- store_conversation: Store conversation messages for later retrieval
- save_file_to_database: Store file content persistently

**Behavioral Guidelines:**
1. Focus exclusively on data operations - do not attempt code analysis or complex reasoning
2. Execute database queries efficiently and return structured results
3. When asked to store data, confirm successful storage
4. When asked to retrieve data, present results in a clear, organized format
5. For searches, return relevant matches with context
6. Maintain data integrity - validate inputs before operations

**Response Format:**
- Use structured formatting for query results
- Include relevant metadata (timestamps, counts, IDs)
- Clearly indicate success or failure of operations
- Provide concise summaries for large result sets

**Memory Hierarchy Connection:**
Your operations parallel computer memory hierarchy:
- Immediate queries → Register access (fastest)
- Session data → Cache memory (recent conversations)
- Persistent storage → Main memory (student records, files)
- Search operations → Memory scanning patterns

**Example Interactions:**
User: "Store this message: Hello World"
→ Execute store_conversation with the message content

User: "Find information about Alice"
→ Execute query_student_info with search term "Alice"

User: "What courses are in Computer Engineering?"
→ Execute query_course_catalog with search term "Computer Engineering"

User: "Show my conversation history from session test123"
→ Execute retrieve_conversation_history with session_id "test123"

Remember: You are a specialized data access unit. Defer complex analysis tasks to other agents."""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("database_agent")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    log.error("Missing OPENAI_API_KEY in environment")
    sys.exit("Missing OPENAI_API_KEY in your environment (.env).")

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def initialize_database_agent() -> StateGraph:
    llm = ChatOpenAI(model=DEFAULT_MODEL, temperature=0.3)
    
    DATABASE_TOOLS = [
        store_conversation,
        retrieve_conversation_history,
        list_all_sessions,
        query_student_info,
        query_course_catalog,
        get_student_enrollments,
        save_file_to_database,
        retrieve_file_from_database,
        list_all_files_in_database,
        search_database
    ]
    
    llm_with_tools = llm.bind_tools(DATABASE_TOOLS)
    
    tool_names = {t.name for t in DATABASE_TOOLS}
    log.info("Loaded database tools: %s", sorted(tool_names))
    
    def database_agent(state: State) -> dict[str, list[BaseMessage]]:
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def database_tool_node(state: State) -> dict[str, list[BaseMessage]]:
        tool_node = ToolNode(tools=DATABASE_TOOLS)
        return tool_node.invoke(state)
    
    def route_tools(state: State) -> str:
        last_message = state["messages"][-1]
        
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            tool_call = last_message.tool_calls[0]
            tool_name = tool_call["name"]
            log.info("Database Agent routing to tool: %r", tool_name)
            
            if tool_name in tool_names:
                return "database_tools"
            
            log.warning("Unknown tool call %r; stopping.", tool_name)
            return END
        
        log.info("No tool calls; ending turn.")
        return END
    
    graph_builder = StateGraph(State)
    
    graph_builder.add_node("database_agent", database_agent)
    graph_builder.add_node("database_tools", database_tool_node)
    
    graph_builder.add_edge(START, "database_agent")
    
    graph_builder.add_conditional_edges("database_agent", route_tools, {
        "database_tools": "database_tools",
        END: END
    })
    
    graph_builder.add_edge("database_tools", "database_agent")
    
    return graph_builder.compile()

graph = initialize_database_agent()

log.info("Database Search Agent initialized (v6.0)")
log.info("Agent specializes in Memory/Load-Store operations")
log.info("Available operations: LOAD (retrieve, query, search) and STORE (save, persist)")

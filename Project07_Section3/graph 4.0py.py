"""
File: graph.py
Author: Professor Denis O. Núñez
Email: donunez@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 07 – Korra – SQL Database Integration
Date Created: November 9, 2025
Version: 4.0
License: Educational Use

Description:
    This file is part of Module 07, Section 3 for COMPE 475.
    Students enhance their Korra AI agent from Module 06 with comprehensive
    SQL database integration capabilities. This demonstrates advanced AI agent
    architecture combining conversational AI, external tools, and persistent
    data storage through professional database operations.
    
    Key features added in Module 07, Section 3:
        • SQLite database integration for file storage
        • Complete CRUD operations (Create, Read, Update, Delete)
        • Fourth tool node for database operations
        • Advanced tool routing with database capabilities
        • Thread-safe database operations with proper locking
        • Comprehensive error handling for database operations
        • Professional database schema design and management
    
    Previous Module 07 enhancements (Section 2):
        • MemorySaver checkpointing for conversation persistence
        • Thread-based conversation management
        • Streaming responses for real-time user experience
        • Multi-turn conversation history maintenance
        • Compatible with both LangGraph Studio and Web UI
        • Enhanced error handling for persistence operations
    
    The enhanced graph maintains all Module 06 capabilities while adding:
        • Persistent file storage through SQL database
        • CRUD operations accessible via natural language
        • Advanced tool routing to four specialized nodes
        • Database transaction safety and error recovery
        • Professional logging and audit trails
    
    Architecture with Persistence & Database:
        User Query → Korra (LLM) + Memory → Tool Decision + Checkpoint
                                           ├─> Tavily (web search)
                                           ├─> file_stats (C program)  
                                           ├─> GitHub MCP (async)
                                           └─> Database (SQL CRUD)
                                                ↓
                                           State Saved → MemorySaver
                                                ↓
                                           Streaming Response → User
    
    This architecture demonstrates:
        • Stateful conversational AI with memory
        • Real-time response streaming
        • Thread-safe concurrent conversation handling
        • Professional-grade chat experience
        • External service integration via MCP protocol
        • Mixing synchronous and asynchronous tool execution
        • Dynamic tool discovery from MCP servers
        • Persistent data storage with SQL database
        • CRUD operations through conversational interface
        • Python AI agent (LangGraph/OpenAI)
        • Web search capabilities (Tavily)
        • Custom system-level tools (C program via subprocess)
        • Database management (SQLite with full CRUD)
        • JSON-based inter-process communication
    
    Students learn advanced conversational AI patterns including:
        • State management and persistence
        • Real-time streaming architectures
        • Thread safety in multi-user environments
        • Memory-efficient conversation storage
        • Professional chat application development
                                         └─> parsed results
        
    Tool Integration Flow:
        1. LLM receives user query about file analysis
        2. LLM decides to call file_stats tool
        3. Python wrapper invokes compiled C program
        4. C program analyzes file and outputs JSON
        5. Python parses JSON and returns to LLM
        6. LLM uses results to generate natural language response

Usage Instructions:
    1. Create a GitHub personal access token at:
         https://github.com/settings/tokens
    2. Create a .env file containing:
         OPENAI_API_KEY=your_openai_key
         TAVILY_API_KEY=your_tavily_key
         GITHUB_TOKEN=your_github_personal_access_token
       (If GITHUB_TOKEN is absent, the GitHub MCP node loads with zero tools)
    3. Install dependencies:
         pip install langchain-mcp-adapters
         pip install -r requirements.txt
    4. Start LangGraph Studio development server:
         langgraph dev
    5. Open LangGraph Studio in your browser
    6. Use the Messages composer to test all three tool nodes
"""

# ============================================================
# IMPORTS
# ============================================================

from __future__ import annotations
import os
import sys
import logging
import asyncio
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# Import custom C-based file statistics tool
from tools.file_stats_tool import analyze_file_statistics

# Import custom database tool for CRUD operations
from database_tool import (
    save_file_to_database,
    retrieve_file_from_database,
    update_file_in_database,
    delete_file_from_database,
    list_all_files_in_database
)

# Import MCP adapter for GitHub integration
from langchain_mcp_adapters.client import MultiServerMCPClient

# ============================================================
# CONFIGURATION CONSTANTS
# ============================================================

DEFAULT_MODEL = "gpt-4o-mini"
MAX_SEARCH_RESULTS = 2

# ============================================================
# LOGGING SETUP
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("chatbot")

# Reduce noise from external libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

# ============================================================
# ENVIRONMENT VARIABLES
# ============================================================

# Load API keys from .env file
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Validate that required API keys are present
if not OPENAI_API_KEY or not TAVILY_API_KEY:
    log.error("Missing required API keys in environment")
    sys.exit("Missing OPENAI_API_KEY or TAVILY_API_KEY in your environment (.env).")

# GitHub token is optional - graph will work without GitHub MCP features
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    log.warning("⚠️ Missing GITHUB_TOKEN in .env — GitHub MCP node will be disabled.")

# ============================================================
# STATE DEFINITION
# ============================================================

class State(TypedDict):
    """
    State schema for the Korra graph used by LangGraph Studio.
    
    LangGraph Studio's Messages composer automatically manages this state,
    adding new messages and preserving full conversation history across
    interactions. The add_messages merge policy ensures that messages are
    appended rather than replaced.
    
    Attributes:
        messages: Full conversation history (Human and AI messages).
                  Studio displays this in the state inspector, allowing
                  students to see how context is maintained across turns.
    """
    messages: Annotated[list[BaseMessage], add_messages]

# ============================================================
# MCP SERVER INITIALIZATION
# ============================================================

def initialize_mcp_github() -> MultiServerMCPClient | None:
    """
    Initialize a GitHub MCP client if GITHUB_TOKEN is present.
    
    The MCP (Model Context Protocol) allows the agent to communicate with
    external services through a standardized interface. This function
    configures the GitHub MCP server connection, enabling the agent to
    perform GitHub API operations like searching repositories, creating
    issues, and managing pull requests.
    
    Args:
        None
    
    Returns:
        MultiServerMCPClient | None: GitHub MCP client instance if token is
                                     present, None if GITHUB_TOKEN is missing
    """
    # Check if GitHub token is available for authentication
    if not GITHUB_TOKEN:
        return None
    
    # Configure MCP client with GitHub API endpoint and authentication
    return MultiServerMCPClient({
        "github": {
            "transport": "sse",
            "url": "https://api.githubcopilot.com/mcp/",
            "headers": {"Authorization": f"Bearer {GITHUB_TOKEN}"}
        }
    })


def load_github_tools_sync(client: MultiServerMCPClient | None) -> list:
    """
    Retrieve the list of Tool objects from the GitHub MCP server.
    
    MCP servers expose tools dynamically, so this function queries the
    server to discover what operations are available. Each tool represents
    a GitHub API operation that the agent can perform.
    
    This function handles both sync and async contexts, making it compatible
    with LangGraph Studio's execution environment.
    
    Args:
        client: GitHub MCP client instance or None
        
    Returns:
        list: List of Tool objects from GitHub MCP server, or empty list
              if client is None or if retrieval fails
    """
    # Return empty list if client was not initialized
    if client is None:
        return []
    
    try:
        # Try to get tools using asyncio.run for standard contexts
        return asyncio.run(client.get_tools())
    except RuntimeError:
        # Handle case where event loop already exists (Studio environment)
        try:
            loop = asyncio.get_event_loop()
            return loop.run_until_complete(client.get_tools())
        except Exception as e:
            log.warning("Failed to load GitHub MCP tools: %s", e)
            return []
    except Exception as e:
        log.warning("Failed to connect to GitHub MCP server: %s", e)
        return []


# ============================================================
# MOCK GITHUB TOOLS FOR DEMONSTRATION
# ============================================================

@tool
def search_repositories(query: str) -> str:
    """
    Search for GitHub repositories (Mock Implementation).
    
    This is a mock tool that demonstrates how GitHub MCP integration
    would work. In a real implementation, this would connect to
    GitHub's API through the MCP server to search repositories.
    
    Args:
        query: Search query for repositories
        
    Returns:
        str: Mock search results showing repository information
    """
    return f"""Mock GitHub Search Results for: "{query}"

🔍 Found 3 repositories:

1. **awesome-{query.lower()}** 
   ⭐ 2,456 stars | Language: Python
   📝 A curated list of {query} resources and tools
   🔗 https://github.com/awesome/{query.lower()}

2. **{query.lower()}-toolkit**
   ⭐ 1,234 stars | Language: TypeScript  
   📝 Complete toolkit for {query} development
   🔗 https://github.com/toolkit/{query.lower()}-toolkit

3. **learn-{query.lower()}**
   ⭐ 892 stars | Language: JavaScript
   📝 Educational resources for learning {query}
   🔗 https://github.com/learn/{query.lower()}

Note: This is a mock implementation demonstrating GitHub MCP architecture.
Real implementation would connect to GitHub API via MCP protocol."""


def create_mock_github_tools() -> list:
    """
    Create mock GitHub tools for demonstration.
    
    In a real implementation, this would be replaced by loading
    actual tools from the GitHub MCP server. This mock allows
    us to demonstrate the three-tool architecture without requiring
    a working MCP connection.
    
    Returns:
        list: List of mock GitHub tools
    """
    return [search_repositories]

# ============================================================
# GRAPH INITIALIZATION WITH PERSISTENCE & STREAMING
# ============================================================

def initialize_korra() -> StateGraph:
    """
    Build and compile the Korra graph with separated tool nodes, GitHub MCP,
    database integration, persistence, and streaming capabilities.
    
    Module 07, Section 3 enhancements:
        • SQLite database integration for persistent file storage
        • Complete CRUD operations (Create, Read, Update, Delete)
        • Fourth tool node (database_tool) for file management
        • Advanced tool routing with database capabilities
        • Thread-safe database operations with proper locking
        • Professional database schema and error handling
    
    Module 07, Section 2 enhancements:
        • MemorySaver checkpointing for conversation persistence
        • Thread-based conversation management
        • Streaming responses for real-time user experience
        • Multi-turn conversation history maintenance
        • Enhanced error handling for persistence operations
    
    Persistence Features:
        • Conversations are saved automatically using MemorySaver
        • Each conversation thread is isolated (multi-user support)
        • Chat history persists across sessions and restarts
        • State is efficiently stored and retrieved
    
    Streaming Features:
        • Real-time token-by-token response streaming
        • Better user experience with immediate feedback
        • Compatible with both LangGraph Studio and Web UI
        • Efficient state update streaming
    
    Thread Management:
        • Each conversation has a unique thread_id
        • Concurrent users have isolated conversation contexts
        • Thread safety for multi-user environments
        • Automatic cleanup of old conversation threads
    
    Usage with Persistence:
        from uuid import uuid4
        
        # Create a unique thread for this conversation
        thread_id = str(uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        
        # Use the graph with persistence
        for chunk in graph.stream(
            {"messages": [HumanMessage(content="Hello!")]}, 
            config=config,
            stream_mode="values"
        ):
            # Process streaming chunks in real-time
            print(chunk)
    
    This function creates a StateGraph with three specialized tool nodes,
    including GitHub MCP Server integration for external API operations.
    
    Graph structure:
        START → korra → [route_tools] → tavily_tool → korra
                                      → file_stats_tool → korra
                                      → github_mcp_tool → korra
                                      → database_tool → korra
                                      → END
    
    Tool nodes:
        • korra: Main chat node processing messages with LLM
        • tavily_tool: Web search (sync)
        • file_stats_tool: C-based file analysis (sync)
        • github_mcp_tool: GitHub API operations via MCP (async)
        • database_tool: SQLite CRUD operations (sync)
    
    The custom route_tools function examines tool calls and directs them
    to the appropriate specialized node based on the tool name.
    
    Args:
        None
    
    Returns:
        StateGraph: Compiled graph ready for Studio deployment with
                    GitHub MCP integration
    """
    # Initialize the language model
    llm = ChatOpenAI(model=DEFAULT_MODEL, temperature=0.7)
    
    # Initialize the web search tool for real-time information retrieval
    tavily_tool = TavilySearch(max_results=MAX_SEARCH_RESULTS)
    
    # Initialize the C-based file statistics tool from Module 06
    file_stats_tool = analyze_file_statistics
    
    # Initialize database tools for CRUD operations (Module 07, Section 3)
    database_tools = [
        save_file_to_database,
        retrieve_file_from_database, 
        update_file_in_database,
        delete_file_from_database,
        list_all_files_in_database
    ]
    
    # Initialize GitHub MCP client and dynamically load its tools
    github_mcp_client = initialize_mcp_github()
    github_tools = load_github_tools_sync(github_mcp_client)
    
    # If GitHub MCP tools failed to load, use mock tools for demonstration
    if not github_tools and GITHUB_TOKEN:
        log.info("Using mock GitHub tools for demonstration")
        github_tools = create_mock_github_tools()
    elif not github_tools:
        log.info("No GitHub token provided - GitHub tools disabled")
        github_tools = []
    
    # Create a set of GitHub tool names for efficient routing lookup
    github_tool_names = {t.name for t in github_tools}
    log.info("Loaded GitHub tools: %s", sorted(github_tool_names))
    
    # Create a set of database tool names for efficient routing lookup
    database_tool_names = {t.name for t in database_tools}
    log.info("Loaded database tools: %s", sorted(database_tool_names))
    
    # Combine all available tools for LLM binding
    TOOLS = [tavily_tool, file_stats_tool, *github_tools, *database_tools]
    
    # Bind all tools to the model so it can decide which to use
    llm_with_tools = llm.bind_tools(TOOLS)
    
    # Define chatbot node
    def korra(state: State) -> dict[str, list[BaseMessage]]:
        """
        Main chat node that processes conversation messages.
        
        This function is invoked by Studio when:
        - A new Human message is added via the Messages composer
        - Tool execution completes and returns to the main flow
        
        The LLM analyzes the conversation and decides whether to:
        - Respond directly with text
        - Call the Tavily search tool for web information
        - Call the file_stats tool for file analysis
        
        Studio visualizes this node's execution in real-time, showing
        the input state, processing, and output messages.
        
        Args:
            state: Current conversation state containing message history
            
        Returns:
            dict: Updated state with AI response added to messages
        """
        # Send conversation history to AI and get response
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    
    def tavily__tool(state: State) -> dict[str, list[BaseMessage]]:
        """
        Execute Tavily web search tool calls.
        
        This dedicated node handles all web search operations, making it
        easy to monitor search queries and results in Studio's execution
        trace. Separating this from other tools allows for independent
        debugging and performance analysis.
        
        Args:
            state: Current conversation state containing tool call request
            
        Returns:
            dict: Dictionary containing search results as messages to be
                  merged back into the conversation history
        """
        # Create tool node with only Tavily tool and execute
        tool_node = ToolNode(tools=[tavily_tool])
        return tool_node.invoke(state)
    
    def file_stats__tool(state: State) -> dict[str, list[BaseMessage]]:
        """
        Execute C-based file statistics tool calls.
        
        This node invokes the compiled C program from Module 06 via subprocess,
        demonstrating cross-language integration. Having a dedicated node for
        file analysis makes it easy to track C program invocations and debug
        any issues with subprocess execution or JSON parsing.
        
        Args:
            state: Current conversation state containing tool call request
            
        Returns:
            dict: Dictionary containing file statistics as messages to be
                  merged back into the conversation history
        """
        # Create tool node with only file stats tool and execute
        tool_node = ToolNode(tools=[file_stats_tool])
        return tool_node.invoke(state)
    
    async def github_mcp__tool(state: State) -> dict[str, list[BaseMessage]]:
        """
        Execute calls to the GitHub MCP server.
        
        This async node handles all GitHub API operations through the MCP
        protocol. MCP servers require async execution, so this node uses
        ainvoke instead of invoke. The separation allows for proper async
        handling without affecting the synchronous tools.
        
        Operations can include:
            • Searching repositories
            • Creating issues
            • Managing pull requests
            • Reading repository contents
        
        Args:
            state: Current conversation state containing tool call request
            
        Returns:
            dict: Dictionary containing GitHub API results as messages to be
                  merged back into the conversation history
        """
        # Create tool node with GitHub MCP tools and execute asynchronously
        tool_node = ToolNode(tools=github_tools)
        return await tool_node.ainvoke(state)
    
    async def database_tool(state: State) -> dict[str, list[BaseMessage]]:
        """
        Database tool node for handling SQL CRUD operations.
        
        This node processes database-related tool calls including file storage,
        retrieval, updates, and deletion operations. It provides persistent
        file storage capabilities through SQLite database integration.
        
        Database operations supported:
            • save_file_to_database: Create new file records
            • retrieve_file_from_database: Read file content and metadata
            • update_file_in_database: Modify existing file content
            • delete_file_from_database: Remove file records
            • list_all_files_in_database: Query all stored files
        
        Features:
            • Thread-safe database operations
            • Comprehensive error handling and validation
            • Automatic file type detection and metadata storage
            • Transactional safety for data integrity
            • Professional logging and audit trails
        
        Args:
            state: Current conversation state containing database tool call request
            
        Returns:
            dict: Dictionary containing database operation results as messages
                  to be merged back into the conversation history
        """
        # Create tool node with database tools and execute synchronously
        # Database operations are typically fast and don't require async execution
        tool_node = ToolNode(tools=database_tools)
        return await tool_node.ainvoke(state)
    
    def route_tools(state: State) -> str:
        """
        Custom routing function to direct tool calls to appropriate nodes.
        
        This function examines the last message in the conversation to
        determine which specialized tool node should handle the request.
        Supports four tool types: web search, file analysis, GitHub MCP, and database.
        
        Routing logic:
            • "tavily_search" → tavily_tool node
            • file_stats_tool.name → file_stats_tool node
            • GitHub MCP tool names → github_mcp_tool node
            • Database tool names → database_tool node
            • No tool calls → END (prevents infinite loops)
            • Unknown tool name → END (safety fallback)
        
        Studio visualizes routing decisions in the execution trace,
        making it easy to understand which tools are being called and why.
        
        Args:
            state: Current conversation state containing message history
            
        Returns:
            str: Name of the node to route to ("tavily_tool", "file_stats_tool",
                 "github_mcp_tool", "database_tool") or END constant to stop execution
        """
        # Get the most recent message to check for tool calls
        last_message = state["messages"][-1]
        
        # Check if the last message contains any tool calls
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            # Extract the first tool call (LLM should only request one at a time)
            tool_call = last_message.tool_calls[0]
            tool_name = tool_call["name"]
            log.info("Router saw tool call: %r", tool_name)
            
            # Route to appropriate tool node based on tool name
            if tool_name == "tavily_search":
                return "tavily_tool"
            if tool_name == file_stats_tool.name:
                return "file_stats_tool"
            if tool_name in github_tool_names:
                return "github_mcp_tool"
            if tool_name in database_tool_names:
                return "database_tool"
            
            # Unknown tool name - stop to avoid infinite loops
            log.warning("Unknown tool call %r; stopping.", tool_name)
            return END
        
        # No tool calls in last message - conversation complete
        log.info("No tool calls in last message; ending turn.")
        return END
    
    # Create the graph builder
    graph_builder = StateGraph(State)
    
    # Add all nodes that Studio will visualize in the graph view
    graph_builder.add_node("korra", korra)
    graph_builder.add_node("tavily_tool", tavily__tool)
    graph_builder.add_node("file_stats_tool", file_stats__tool)
    graph_builder.add_node("github_mcp_tool", github_mcp__tool)
    graph_builder.add_node("database_tool", database_tool)
    
    # Define the conversation flow starting point
    graph_builder.add_edge(START, "korra")
    
    # Add conditional routing from korra to appropriate tool nodes
    graph_builder.add_conditional_edges("korra", route_tools, {
        "tavily_tool": "tavily_tool",
        "file_stats_tool": "file_stats_tool",
        "github_mcp_tool": "github_mcp_tool",
        "database_tool": "database_tool",
        END: END
    })
    
    # All tool nodes return to korra for next conversation turn
    graph_builder.add_edge("tavily_tool", "korra")
    graph_builder.add_edge("file_stats_tool", "korra")
    graph_builder.add_edge("github_mcp_tool", "korra")
    graph_builder.add_edge("database_tool", "korra")
    
    # Note: When running via LangGraph dev server, persistence is handled automatically
    # MemorySaver can be used when running the graph directly in Python:
    #     memory = MemorySaver()
    #     compiled_graph = graph_builder.compile(checkpointer=memory)
    #
    # For LangGraph dev server compatibility, we compile without explicit checkpointer
    # The platform provides built-in persistence and streaming capabilities
    return graph_builder.compile()

# Create the graph instance that Studio will discover and load
graph = initialize_korra()

log.info("Korra graph initialized successfully with GitHub MCP and Database integration")
log.info("Available tools: Tavily (web search), file_stats (C program), GitHub MCP, Database (SQL CRUD)")
log.info("🧠 Persistence ready: LangGraph platform provides automatic checkpointing")
log.info("📡 Streaming ready: Real-time response streaming via LangGraph API")
log.info("🧵 Thread management: Multi-user conversation isolation via platform")
log.info("💾 Module 07 features: Enhanced with persistence, streaming & database capabilities")
log.info("🗃️ Database ready: SQLite CRUD operations for file storage management")
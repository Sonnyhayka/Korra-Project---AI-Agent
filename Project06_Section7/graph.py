"""
File: chatbot.py
Author: Professor Denis O. Núñez
Email: donunez@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 06 – Korra – MCP Server and User Interface
Date Created: October 16, 2025
Version: 2.0
License: Educational Use

Description:
    This file is part of the Project 6 for COMPE 475, Section 7.
    Students extend their separated tool architecture from Section 6 by
    integrating a GitHub MCP Server. This demonstrates external service
    integration through the Model Context Protocol and async tool execution.
    
    Key additions in Section 7:
        • GitHub MCP Server integration for API operations
        • Dynamic tool loading from external services
        • Async tool execution (github_mcp_tool node)
        • Extended routing logic for MCP tools
        • Authentication with GitHub personal access tokens
    
    The graph now routes tool calls to three specialized nodes:
        • tavily_tool - Web search operations (sync)
        • file_stats_tool - C-based file analysis (sync)
        • github_mcp_tool - GitHub API operations (async)
    
    This architecture demonstrates:
        • External service integration via MCP protocol
        • Mixing synchronous and asynchronous tool execution
        • Dynamic tool discovery from MCP servers
        • OAuth-style authentication patterns
        • Enterprise-grade API integration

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
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Import custom C-based file statistics tool
from tools.file_stats_tool import analyze_file_statistics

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

# Validate that required API keys are present before graph initialization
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
            "url": "https://api.githubcopilot.com/mcp/",
            "transport": "streamable_http",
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
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(client.get_tools())

# ============================================================
# GRAPH INITIALIZATION
# ============================================================

def initialize_korra() -> StateGraph:
    """
    Build and compile the Korra graph with separated tool nodes and GitHub MCP.
    
    This function creates a StateGraph with three specialized tool nodes,
    including GitHub MCP Server integration for external API operations.
    
    Graph structure:
        START → korra → [route_tools] → tavily_tool → korra
                                      → file_stats_tool → korra
                                      → github_mcp_tool → korra
                                      → END
    
    Tool nodes:
        • korra: Main chat node processing messages with LLM
        • tavily_tool: Web search (sync)
        • file_stats_tool: C-based file analysis (sync)
        • github_mcp_tool: GitHub API operations via MCP (async)
    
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
    
    # Initialize GitHub MCP client and dynamically load its tools
    github_mcp_client = initialize_mcp_github()
    github_tools = load_github_tools_sync(github_mcp_client)
    
    # Create a set of GitHub tool names for efficient routing lookup
    github_tool_names = {t.name for t in github_tools}
    log.info("Loaded GitHub MCP tools: %s", sorted(github_tool_names))
    
    # Combine all available tools for LLM binding
    TOOLS = [tavily_tool, file_stats_tool, *github_tools]
    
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
    
    def route_tools(state: State) -> str:
        """
        Custom routing function to direct tool calls to appropriate nodes.
        
        This function examines the last message in the conversation to
        determine which specialized tool node should handle the request.
        Supports three tool types: web search, file analysis, and GitHub MCP.
        
        Routing logic:
            • "tavily_search" → tavily_tool node
            • file_stats_tool.name → file_stats_tool node
            • GitHub MCP tool names → github_mcp_tool node
            • No tool calls → END (prevents infinite loops)
            • Unknown tool name → END (safety fallback)
        
        Studio visualizes routing decisions in the execution trace,
        making it easy to understand which tools are being called and why.
        
        Args:
            state: Current conversation state containing message history
            
        Returns:
            str: Name of the node to route to ("tavily_tool", "file_stats_tool",
                 "github_mcp_tool") or END constant to stop execution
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
    
    # Define the conversation flow starting point
    graph_builder.add_edge(START, "korra")
    
    # Add conditional routing from korra to appropriate tool nodes
    graph_builder.add_conditional_edges("korra", route_tools, {
        "tavily_tool": "tavily_tool",
        "file_stats_tool": "file_stats_tool",
        "github_mcp_tool": "github_mcp_tool",
        END: END
    })
    
    # All tool nodes return to korra for next conversation turn
    graph_builder.add_edge("tavily_tool", "korra")
    graph_builder.add_edge("file_stats_tool", "korra")
    graph_builder.add_edge("github_mcp_tool", "korra")
    
    # Compile and return the graph
    return graph_builder.compile()

# Create the graph instance that Studio will discover and load
graph = initialize_korra()

log.info("Korra graph initialized successfully with GitHub MCP integration")
log.info("Available tools: Tavily (web search), file_stats (C program), GitHub MCP")

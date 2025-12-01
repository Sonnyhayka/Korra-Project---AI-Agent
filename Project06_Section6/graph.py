"""
File: chatbot.py
Author: Professor Denis O. Núñez
Email: donunez@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 06 – Korra – MCP Server and User Interface
Date Created: October 16, 2025
Version: 1.0
License: Educational Use

Description:
    This file is part of the Project 6 for COMPE 475, Section 6.
    Students extend their LangGraph Studio chatbot from Section 5 by
    separating tools into individual nodes and integrating a GitHub MCP
    Server. This demonstrates advanced graph architecture patterns and
    external service integration.
    
    Key architectural changes from Section 5:
        • Separate tool nodes instead of single ToolNode
        • Custom routing function for intelligent tool selection
        • GitHub MCP Server integration for API operations
        • Async tool execution for MCP server calls
        • Dynamic tool loading from external services
    
    The graph routes tool calls to specialized nodes:
        • tavily_tool - Web search operations
        • file_stats_tool - C-based file analysis
        • github_mcp_tool - GitHub API operations via MCP
    
    This architecture demonstrates:
        • Graph design patterns for multi-tool systems
        • Integration of external services (MCP protocol)
        • Custom routing logic for tool selection
        • Mixing sync and async tool execution
        • Fallback handling for missing credentials

Usage Instructions:
    1. Create a .env file containing:
         OPENAI_API_KEY=your_openai_key
         TAVILY_API_KEY=your_tavily_key
         GITHUB_TOKEN=your_github_personal_access_token
       (If GITHUB_TOKEN is absent, the GitHub MCP node loads with zero tools)
    2. Install dependencies:
         pip install -r requirements.txt
    3. Start the local dev server for Studio:
         langgraph dev
    4. In Studio, open this graph and use the Messages composer to chat
"""

# ============================================================
# IMPORTS
# ============================================================

from __future__ import annotations
import os
import sys
import logging
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv

from langchain_tavily import TavilySearch
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Import custom C-based file statistics tool
from tools.file_stats_tool import analyze_file_statistics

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
# GRAPH INITIALIZATION
# ============================================================

def initialize_korra() -> StateGraph:
    """
    Build and compile the Korra graph with separated tool nodes and custom routing.
    
    This function creates a StateGraph with dedicated nodes for each tool
    instead of a single generic tool node. Each tool type gets its own node,
    allowing for:
        • Better visualization in LangGraph Studio
        • Independent monitoring and debugging per tool
        • Custom execution logic for each tool type
        • Clearer separation of concerns
    
    Graph structure:
        START → korra → [route_tools] → tavily_tool → korra
                                      → file_stats_tool → korra
                                      → END
    
    The custom route_tools function examines tool calls and directs them
    to the appropriate specialized node based on the tool name.
    
    Args:
        None
    
    Returns:
        StateGraph: Compiled graph ready for LangGraph Studio deployment
                    with separated tool nodes and custom routing
    """
    # Initialize the language model
    llm = ChatOpenAI(model=DEFAULT_MODEL, temperature=0.7)
    
    # Initialize the web search tool for real-time information retrieval
    tavily_tool = TavilySearch(max_results=MAX_SEARCH_RESULTS)
    
    # Initialize the C-based file statistics tool from Module 06
    file_stats_tool = analyze_file_statistics
    
    # Combine all available tools into a list for the agent
    TOOLS = [tavily_tool, file_stats_tool]
    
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
    
    def route_tools(state: State) -> str:
        """
        Custom routing function to direct tool calls to appropriate nodes.
        
        This function examines the last message in the conversation to
        determine which specialized tool node should handle the request.
        Unlike the generic tools_condition from Section 5, this custom
        router provides fine-grained control over tool execution flow.
        
        Routing logic:
            • "tavily_search" → tavily_tool node
            • file_stats_tool.name → file_stats_tool node
            • No tool calls → END (prevents infinite loops)
            • Unknown tool name → END (safety fallback)
        
        Studio visualizes routing decisions in the execution trace,
        making it easy to understand which tools are being called and why.
        
        Args:
            state: Current conversation state containing message history
            
        Returns:
            str: Name of the node to route to ("tavily_tool", "file_stats_tool")
                 or END constant to stop execution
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
    
    # Define the conversation flow starting point
    graph_builder.add_edge(START, "korra")
    
    # Add conditional routing from korra to appropriate tool nodes
    graph_builder.add_conditional_edges("korra", route_tools, {
        "tavily_tool": "tavily_tool",
        "file_stats_tool": "file_stats_tool",
        END: END
    })
    
    # All tool nodes return to korra for next conversation turn
    graph_builder.add_edge("tavily_tool", "korra")
    graph_builder.add_edge("file_stats_tool", "korra")
    
    # Compile and return the graph
    return graph_builder.compile()

# Create the graph instance that Studio will discover and load
graph = initialize_korra()

log.info("Korra graph initialized successfully with separated tool nodes")
log.info("Available tools: Tavily (web search), file_stats (C program)")

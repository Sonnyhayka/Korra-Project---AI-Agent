"""
File: chatbot.py
Author: Professor Denis O. Núñez
Email: donunez@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 06 – Korra - Tools
Date Created: November 30, 2025
Version: 3.0
License: Educational Use

Description:
    This file is part of the Project 6 for COMPE 475, Section 4.
    Students extend their LangGraph Studio chatbot from Section 3 by
    integrating a custom C-based tool for file analysis. This demonstrates
    the complete integration pipeline:
        • Python AI agent (LangGraph/OpenAI)
        • Web search capabilities (Tavily)
        • Custom system-level tools (C program via subprocess)
        • JSON-based inter-process communication
    
    This version showcases how AI agents can leverage compiled system
    programs, combining high-level AI reasoning with efficient low-level
    file processing. Students learn how different layers of the software
    stack communicate and integrate.
    
    Architecture:
        User Query → Korra (LLM) → Tool Decision
                                    ├─> Tavily (web search)
                                    └─> file_stats (C program)
                                         ├─> subprocess call
                                         ├─> JSON communication
                                         └─> parsed results
        
    Tool Integration Flow:
        1. LLM receives user query about file analysis
        2. LLM decides to call file_stats tool
        3. Python wrapper invokes compiled C program
        4. C program analyzes file and outputs JSON
        5. Python parses JSON and returns to LLM
        6. LLM uses results to generate natural language response

Usage Instructions:
    1. Copy file_stats.c and file_stats_tool.py from Module 06
    2. Compile file_stats.c in bin/ directory
    3. Create a .env file containing:
         OPENAI_API_KEY=your_openai_key
         TAVILY_API_KEY=your_tavily_key
    4. Install dependencies:
         pip install -r requirements.txt
    5. Start LangGraph Studio development server:
         langgraph dev
    6. Open LangGraph Studio in your browser
    7. Use the Messages composer to ask about file statistics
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
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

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
    Build and compile the Korra graph with integrated C tool.
    
    This function creates a StateGraph with three tool capabilities:
    1. Web search (Tavily) - For real-time information retrieval
    2. File analysis (C program) - For efficient file statistics
    
    The integration of a C-based tool demonstrates:
    - Cross-language interoperability (Python ↔ C)
    - Subprocess management for external programs
    - JSON as a universal data exchange format
    - Extending AI capabilities with system-level tools
    
    Studio visualizes both tools in the graph, making it easy to see
    when the LLM chooses web search vs. file analysis.
    
    Args:
        None
    
    Returns:
        StateGraph: Compiled graph ready for Studio deployment with
                    both web search and file analysis capabilities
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
    
    # Define tools node
    def tools(state: State) -> dict[str, list[BaseMessage]]:
        """
        Tool execution node that runs external tools when requested.
        
        This node handles execution of both types of tools:
        1. Tavily web search - Makes HTTP requests to search API
        2. File statistics - Invokes compiled C program via subprocess
        
        The ToolNode automatically routes to the correct tool based on
        the LLM's tool call request. Studio displays both tool types
        differently in the execution trace:
        - Web searches show HTTP requests and responses
        - File stats show subprocess calls and JSON parsing
        
        This makes it easy to debug issues with either tool type and
        understand how the agent decides which tool to use.
        """
        # Create tool node with both web search and file analysis tools
        tool_node = ToolNode(tools=TOOLS)
        return tool_node.invoke(state)
    
    # Create the graph builder
    graph_builder = StateGraph(State)
    
    # Add nodes to the graph
    graph_builder.add_node("korra", korra)
    graph_builder.add_node("tools", tools)
    
    # Define the conversation flow
    graph_builder.add_edge(START, "korra")
    graph_builder.add_conditional_edges("korra", tools_condition)
    graph_builder.add_edge("tools", "korra")
    
    # Compile and return the graph
    return graph_builder.compile()

# Create the graph instance that Studio will discover and load
graph = initialize_korra()

log.info("Korra graph initialized successfully with C tool integration")
log.info("Available tools: Tavily (web search), file_stats (C program)")

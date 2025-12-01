"""
File: chatbot.py
Author: Professor Denis O. Núñez
Email: donunez@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 06 – Korra - Tools
Date Created: November 30, 2025
Version: 2.0
License: Educational Use

Description:
    This file is part of the Project 6 for COMPE 475, Section 3.
    Students modify their chatbot from Module 05 to integrate with LangGraph
    Studio, a visual development environment for building and testing AI agents.
    This version focuses on Studio compatibility and demonstrates how to build
    graphs that work seamlessly in the Studio environment.
    
    LangGraph Studio provides a visual interface where students can:
        • See the graph structure visually
        • Test conversations interactively using the Messages composer
        • Debug state transitions between nodes
        • Monitor tool calls and responses in real-time
        • Inspect conversation history at each step
    
    Key differences from Module 05 chatbot:
        • Designed specifically for Studio's development server
        • Uses Messages composer instead of CLI input
        • Graph structure optimized for Studio visualization
        • State management visible in Studio's state inspector
        • No interactive CLI loop (Studio handles interaction)

Usage Instructions:
    1. Create a .env file containing:
         OPENAI_API_KEY=your_openai_key
         TAVILY_API_KEY=your_tavily_key
    2. Install dependencies:
         pip install -r requirements.txt
    3. Start LangGraph Studio development server:
         langgraph dev
    4. Open LangGraph Studio in your browser
    5. Use the Messages composer to interact with Korra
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
    Build and compile the Korra graph for LangGraph Studio.
    
    This function creates a StateGraph with two primary nodes:
    1. korra - The main chat node that processes messages
    2. tools - The tool execution node for external capabilities
    
    The graph uses conditional routing to determine when tools should
    be invoked based on the LLM's response. Studio visualizes this
    flow, helping students understand agent decision-making.
    
    Returns:
        StateGraph: Compiled graph ready for conversation
    """
    # Initialize the language model
    llm = ChatOpenAI(model=DEFAULT_MODEL, temperature=0.7)
    
    # Initialize the search tool
    tool = TavilySearch(max_results=MAX_SEARCH_RESULTS)
    
    # Bind the tool to the language model
    llm_with_tools = llm.bind_tools([tool])
    
    # Define chatbot node
    def korra(state: State) -> dict[str, list[BaseMessage]]:
        """
        Main chat node that processes conversation messages.
        
        This function is invoked by Studio when:
        - A new Human message is added via the Messages composer
        - Tool execution completes and returns to the main flow
        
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
        Execute tool calls and return results.
        
        Args:
            state: Current conversation state with tool call requests
            
        Returns:
            dict: Updated state with tool execution results
        """
        # Create and invoke the tool node
        tool_node = ToolNode(tools=[tool])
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

log.info("Korra graph initialized successfully for LangGraph Studio")

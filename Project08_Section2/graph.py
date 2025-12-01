"""
File: graph.py
Author: Sonny 
Email: shuynh7815@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 08 – Korra – Human-in-the-Loop Integration
Date Created: November 30, 2025
Version: 3.0
License: Educational Use

Description:
    This file is part of Module 08, Section 2 for COMPE 475.
    Students enhance their Korra AI agent with human-in-the-loop (HITL)
    capabilities for oversight and approval of critical operations.
    
    Key features added in Module 08, Section 2:
        • Interrupt nodes for human approval before tool execution
        • Breakpoints before critical operations (file_stats, GitHub MCP)
        • Approval workflow mechanisms with resume functionality
        • Human oversight integration with LangGraph Studio
        • Interrupt handling and state preservation
    
    Architecture with Human-in-the-Loop:
        User Query → Korra (LLM) → Tool Decision
                                    ├─> Tavily (web search) - No approval needed
                                    ├─> human_approval → file_stats (C program)
                                    └─> human_approval → GitHub MCP (async)
                                         ↓
                                    Human Reviews → Approve/Reject
                                         ↓
                                    Tool Execution or Cancellation
    
    Human-in-the-Loop Features:
        • interrupt_before on critical tool nodes
        • State preservation during interrupts
        • Resume functionality after human approval
        • Rejection handling with graceful cancellation
"""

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
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from tools.file_stats_tool import analyze_file_statistics
from langchain_mcp_adapters.client import MultiServerMCPClient

DEFAULT_MODEL = "gpt-4o-mini"
MAX_SEARCH_RESULTS = 2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("chatbot")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not OPENAI_API_KEY or not TAVILY_API_KEY:
    log.error("Missing required API keys in environment")
    sys.exit("Missing OPENAI_API_KEY or TAVILY_API_KEY in your environment (.env).")

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
if not GITHUB_TOKEN:
    log.warning("⚠️ Missing GITHUB_TOKEN in .env — GitHub MCP node will be disabled.")

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def initialize_mcp_github() -> MultiServerMCPClient | None:
    if not GITHUB_TOKEN:
        return None
    return MultiServerMCPClient({
        "github": {
            "transport": "sse",
            "url": "https://api.githubcopilot.com/mcp/",
            "headers": {"Authorization": f"Bearer {GITHUB_TOKEN}"}
        }
    })

def load_github_tools_sync(client: MultiServerMCPClient | None) -> list:
    if client is None:
        return []
    try:
        return asyncio.run(client.get_tools())
    except RuntimeError:
        try:
            loop = asyncio.get_event_loop()
            return loop.run_until_complete(client.get_tools())
        except Exception as e:
            log.warning("Failed to load GitHub MCP tools: %s", e)
            return []
    except Exception as e:
        log.warning("Failed to connect to GitHub MCP server: %s", e)
        return []

@tool
def search_repositories(query: str) -> str:
    """Search for GitHub repositories (Mock Implementation)."""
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

Note: This is a mock implementation demonstrating GitHub MCP architecture."""

def create_mock_github_tools() -> list:
    return [search_repositories]

def initialize_korra() -> StateGraph:
    llm = ChatOpenAI(model=DEFAULT_MODEL, temperature=0.7)
    tavily_tool = TavilySearch(max_results=MAX_SEARCH_RESULTS)
    file_stats_tool = analyze_file_statistics
    
    github_mcp_client = initialize_mcp_github()
    github_tools = load_github_tools_sync(github_mcp_client)
    
    if not github_tools and GITHUB_TOKEN:
        log.info("Using mock GitHub tools for demonstration")
        github_tools = create_mock_github_tools()
    elif not github_tools:
        log.info("No GitHub token provided - GitHub tools disabled")
        github_tools = []
    
    github_tool_names = {t.name for t in github_tools}
    log.info("Loaded GitHub tools: %s", sorted(github_tool_names))
    
    TOOLS = [tavily_tool, file_stats_tool, *github_tools]
    llm_with_tools = llm.bind_tools(TOOLS)
    
    def korra(state: State) -> dict[str, list[BaseMessage]]:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    
    def tavily__tool(state: State) -> dict[str, list[BaseMessage]]:
        tool_node = ToolNode(tools=[tavily_tool])
        return tool_node.invoke(state)
    
    def file_stats__tool(state: State) -> dict[str, list[BaseMessage]]:
        log.info("🔐 Human approval granted - executing file_stats tool")
        tool_node = ToolNode(tools=[file_stats_tool])
        return tool_node.invoke(state)
    
    async def github_mcp__tool(state: State) -> dict[str, list[BaseMessage]]:
        log.info("🔐 Human approval granted - executing GitHub MCP tool")
        tool_node = ToolNode(tools=github_tools)
        return await tool_node.ainvoke(state)
    
    def route_tools(state: State) -> str:
        last_message = state["messages"][-1]
        
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            tool_call = last_message.tool_calls[0]
            tool_name = tool_call["name"]
            log.info("Router saw tool call: %r", tool_name)
            
            if tool_name == "tavily_search":
                return "tavily_tool"
            if tool_name == file_stats_tool.name:
                log.info("⏸️ Routing to file_stats_tool - REQUIRES HUMAN APPROVAL")
                return "file_stats_tool"
            if tool_name in github_tool_names:
                log.info("⏸️ Routing to github_mcp_tool - REQUIRES HUMAN APPROVAL")
                return "github_mcp_tool"
            
            log.warning("Unknown tool call %r; stopping.", tool_name)
            return END
        
        log.info("No tool calls in last message; ending turn.")
        return END
    
    graph_builder = StateGraph(State)
    
    graph_builder.add_node("korra", korra)
    graph_builder.add_node("tavily_tool", tavily__tool)
    graph_builder.add_node("file_stats_tool", file_stats__tool)
    graph_builder.add_node("github_mcp_tool", github_mcp__tool)
    
    graph_builder.add_edge(START, "korra")
    
    graph_builder.add_conditional_edges("korra", route_tools, {
        "tavily_tool": "tavily_tool",
        "file_stats_tool": "file_stats_tool",
        "github_mcp_tool": "github_mcp_tool",
        END: END
    })
    
    graph_builder.add_edge("tavily_tool", "korra")
    graph_builder.add_edge("file_stats_tool", "korra")
    graph_builder.add_edge("github_mcp_tool", "korra")
    
    return graph_builder.compile(
        interrupt_before=["file_stats_tool", "github_mcp_tool"]
    )

graph = initialize_korra()

log.info("Korra graph initialized with Human-in-the-Loop capabilities")
log.info("Available tools: Tavily (web search), file_stats (C program), GitHub MCP")
log.info("🛑 Interrupt nodes: file_stats_tool, github_mcp_tool require human approval")
log.info("✅ Tavily search executes without approval (low-risk operation)")
log.info("🔄 Resume functionality: Approve in LangGraph Studio to continue execution")

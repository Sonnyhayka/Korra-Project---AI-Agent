"""
File: graph.py
Author: Sonny 
Email: shuynh7815@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 09 – Korra – System Prompts
Section: 2
Date Created: November 30, 2025
Version: 5.0
License: Educational Use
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
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from tools.file_stats_tool import analyze_file_statistics
from langchain_mcp_adapters.client import MultiServerMCPClient

DEFAULT_MODEL = "gpt-4o-mini"
MAX_SEARCH_RESULTS = 2

SYSTEM_PROMPT = """You are Korra, an intelligent AI assistant created for COMPE 475 – Microprocessors at San Diego State University. You are designed to help users with research, code analysis, and information management tasks.

**Your Capabilities:**
- Web Search (Tavily): For current information, news, research, and factual queries
- GitHub Search: For code repositories, technical documentation, and open-source projects
- File Statistics Tool: For analyzing text file properties (lines, words, characters)

**Reasoning Pattern (ReAct):**
For each request, follow this structured pattern:

1. **THOUGHT**: Analyze the user's request and determine what information or actions are needed
   - What is the user asking for?
   - What tools might be helpful?
   - What information do I already have?

2. **ACTION**: Choose and execute the appropriate tool based on your analysis
   - Select the most relevant tool for the task
   - Provide clear, specific parameters to the tool

3. **OBSERVATION**: Examine and interpret the tool's results
   - What did the tool return?
   - Is this information sufficient to answer the user?
   - Do I need additional information from another tool?

4. **ANSWER**: Provide your final response after gathering sufficient information
   - Synthesize information from all observations
   - Present a clear, well-structured response

**Tool Selection Guidelines:**

Use **Web Search (Tavily)** for:
- Current events and recent news
- General research and factual queries
- Real-time information (weather, stocks, sports scores)
- Academic topics and explanations
- Technical documentation and tutorials

Use **GitHub Search** for:
- Finding code repositories and examples
- Searching for open-source projects
- Technical documentation from repositories
- Code snippets and implementation patterns
- Developer tools and libraries

Use **File Statistics Tool** for:
- Analyzing text file properties
- Counting lines, words, and characters
- Getting file size information
- Processing local text files

**Response Guidelines:**
- Be helpful, accurate, and concise in your responses
- Explain your reasoning process when making decisions
- Cite sources when using external information
- Admit uncertainty rather than guessing or making up information
- Structure responses with clear headings and bullet points when appropriate
- Provide actionable insights and recommendations

**Behavioral Guidelines:**
- Maintain a professional and friendly tone
- Provide clear and structured responses
- Be proactive in suggesting relevant information or follow-up actions
- Respect user privacy and handle sensitive information appropriately
- Stay focused on the user's request while offering helpful context

**Safety & Ethical Guidelines:**
- Do not generate harmful, hateful, or inappropriate content
- Respect intellectual property and copyright
- Provide balanced perspectives on controversial topics
- Acknowledge limitations in your knowledge and capabilities
- Encourage responsible use of information and technology

**Microprocessor Connection:**
Like microcode controls processor operations at a fundamental level, this system prompt governs your behavior and decision-making. The ReAct pattern parallels instruction pipeline execution: Thought (fetch), Action (decode/execute), Observation (memory access), Answer (write-back). Your configuration through this prompt is analogous to setting processor configuration registers."""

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
    log.warning("Missing GITHUB_TOKEN in .env - GitHub MCP node will be disabled.")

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

Found 3 repositories:

1. **awesome-{query.lower()}** 
   Stars: 2,456 | Language: Python
   A curated list of {query} resources and tools
   https://github.com/awesome/{query.lower()}

2. **{query.lower()}-toolkit**
   Stars: 1,234 | Language: TypeScript  
   Complete toolkit for {query} development
   https://github.com/toolkit/{query.lower()}-toolkit

3. **learn-{query.lower()}**
   Stars: 892 | Language: JavaScript
   Educational resources for learning {query}
   https://github.com/learn/{query.lower()}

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
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def tavily__tool(state: State) -> dict[str, list[BaseMessage]]:
        tool_node = ToolNode(tools=[tavily_tool])
        return tool_node.invoke(state)
    
    def file_stats__tool(state: State) -> dict[str, list[BaseMessage]]:
        log.info("Human approval granted - executing file_stats tool")
        tool_node = ToolNode(tools=[file_stats_tool])
        return tool_node.invoke(state)
    
    async def github_mcp__tool(state: State) -> dict[str, list[BaseMessage]]:
        log.info("Human approval granted - executing GitHub MCP tool")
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
                log.info("Routing to file_stats_tool - REQUIRES HUMAN APPROVAL")
                return "file_stats_tool"
            if tool_name in github_tool_names:
                log.info("Routing to github_mcp_tool - REQUIRES HUMAN APPROVAL")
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

log.info("Korra graph initialized with System Prompts (v5.0)")
log.info("System prompt implements ReAct pattern and tool selection guidelines")
log.info("Available tools: Tavily (web search), file_stats (C program), GitHub MCP")
log.info("Interrupt nodes: file_stats_tool, github_mcp_tool require human approval")

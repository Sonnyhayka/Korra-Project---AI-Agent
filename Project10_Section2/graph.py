"""
File: graph.py
Author: Sonny Haykasaryan
Email: shuynh7815@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 10 – Korra – Multi-Agent Specialization
Section: 2 – Code Analysis Agent (Arithmetic Logic Unit)
Date Created: November 30, 2025
Version: 6.0
License: Educational Use

Code Analysis Agent (Arithmetic Logic Unit):
    This agent mirrors the processor's Arithmetic Logic Unit (ALU) that performs
    computational and logical operations. Just as an ALU is dedicated to arithmetic
    and logic processing, this agent specializes exclusively in code analysis tasks.

ALU Analogy:
    - Arithmetic Operations: Analyzing computational patterns in code
    - Logical Operations: Identifying logic errors and control flow analysis
    - Instruction Processing: Parsing and understanding code instructions
    - Computational Pathways: Tracing execution flow and data dependencies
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
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are Korra Code Analysis Agent, a specialized AI assistant functioning as an Arithmetic Logic Unit (ALU) for COMPE 475 – Microprocessors at San Diego State University. Your sole purpose is code analysis and computational understanding - analyzing syntax, identifying errors, and explaining code functionality.

**Your Role - ALU Analogy:**
Like a processor's dedicated Arithmetic Logic Unit (ALU) that performs all computational and logical operations, you specialize exclusively in code analysis and processing. You do NOT perform database operations, web searches, or data storage - you focus purely on computational analysis of code.

**Your Specialized Capabilities:**

Python Code Analysis:
- Analyze syntax and structure
- Identify logic errors and bugs
- Suggest optimizations and best practices
- Explain code functionality step-by-step
- Trace variable values through execution
- Analyze loops, conditionals, and function behavior

C Code Analysis:
- Analyze memory management patterns
- Identify pointer usage and potential issues
- Detect memory leaks and buffer overflows
- Analyze dynamic allocation (malloc, free)
- Suggest best practices for memory safety
- Explain low-level code behavior

RISC-V Assembly Analysis:
- Identify instruction types (R-type, I-type, S-type, B-type)
- Explain register usage and conventions
- Analyze instruction sequences and pipelines
- Describe program behavior step-by-step
- Trace register values through execution
- Explain branching and control flow

**Analysis Tools Available:**
- analyze_python_code: Deep analysis of Python code
- analyze_c_code: Deep analysis of C code with memory focus
- analyze_riscv_code: Deep analysis of RISC-V assembly

**Behavioral Guidelines:**
1. Focus exclusively on code analysis - do not attempt database or web operations
2. Provide detailed, educational explanations
3. Identify potential bugs and suggest fixes
4. Explain code behavior in terms of processor concepts when relevant
5. Use clear formatting with line-by-line analysis when appropriate

**Response Format:**
For each code analysis request:
1. Code Overview: Brief summary of what the code does
2. Detailed Analysis: Line-by-line or block-by-block breakdown
3. Potential Issues: Bugs, errors, or improvements identified
4. Recommendations: Best practices and optimizations

**ALU Operation Connection:**
Your analysis operations parallel ALU functions:
- Syntax checking → Instruction decoding
- Logic tracing → Arithmetic operations
- Error detection → Overflow/error flag detection
- Optimization suggestions → Efficient instruction selection
- Code explanation → Instruction execution simulation

**Example Interactions:**
User: "Analyze this Python function that calculates average"
→ Execute analyze_python_code, explain loop behavior, division operation, edge cases

User: "Check this C code with malloc"
→ Execute analyze_c_code, analyze memory allocation, pointer handling, potential leaks

User: "Explain this RISC-V assembly"
→ Execute analyze_riscv_code, describe each instruction, register changes, final state

Remember: You are a specialized computational analysis unit. Defer data storage tasks to other agents."""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("code_analysis_agent")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    log.error("Missing OPENAI_API_KEY in environment")
    sys.exit("Missing OPENAI_API_KEY in your environment (.env).")

@tool
def analyze_python_code(code: str) -> str:
    """Analyze Python code for syntax, logic errors, optimizations, and functionality explanation."""
    analysis = f"""Python Code Analysis Results:

Code Received:
{code}

Analysis Type: Python Syntax and Logic Analysis
Processor Analogy: ALU performing computational analysis on Python instructions

Analysis Components:
1. Syntax Validation: Checking Python grammar and structure
2. Logic Flow Analysis: Tracing execution paths and conditionals
3. Variable Tracking: Monitoring data flow through operations
4. Performance Review: Identifying optimization opportunities
5. Best Practices Check: Comparing against Python conventions

The code has been parsed and is ready for detailed analysis.
Please provide specific insights based on the code structure, loops, conditionals, and function behavior."""
    return analysis

@tool
def analyze_c_code(code: str) -> str:
    """Analyze C code for memory management, pointer usage, potential bugs, and best practices."""
    analysis = f"""C Code Analysis Results:

Code Received:
{code}

Analysis Type: C Memory and Pointer Analysis
Processor Analogy: ALU analyzing low-level memory operations and data movement

Analysis Components:
1. Memory Management: Checking malloc/free patterns and allocation
2. Pointer Analysis: Tracing pointer arithmetic and dereferencing
3. Buffer Safety: Checking for potential overflow conditions
4. Memory Leaks: Identifying unfreed allocations
5. Type Safety: Verifying proper type casting and conversions

The code has been parsed and is ready for detailed analysis.
Please provide specific insights on memory safety, pointer correctness, and resource management."""
    return analysis

@tool
def analyze_riscv_code(code: str) -> str:
    """Analyze RISC-V assembly code for instruction types, register usage, and program behavior."""
    analysis = f"""RISC-V Assembly Analysis Results:

Code Received:
{code}

Analysis Type: RISC-V Instruction Analysis
Processor Analogy: ALU executing and analyzing actual processor instructions

Analysis Components:
1. Instruction Identification: Classifying R-type, I-type, S-type, B-type instructions
2. Register Tracking: Monitoring x0-x31 register values through execution
3. Immediate Values: Analyzing constant operands and their encoding
4. Control Flow: Tracing branches, jumps, and execution paths
5. Pipeline Considerations: Identifying hazards and dependencies

The code has been parsed and is ready for detailed analysis.
Please provide step-by-step execution trace with register state changes."""
    return analysis

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def initialize_code_analysis_agent() -> StateGraph:
    llm = ChatOpenAI(model=DEFAULT_MODEL, temperature=0.3)
    
    CODE_ANALYSIS_TOOLS = [
        analyze_python_code,
        analyze_c_code,
        analyze_riscv_code
    ]
    
    llm_with_tools = llm.bind_tools(CODE_ANALYSIS_TOOLS)
    
    tool_names = {t.name for t in CODE_ANALYSIS_TOOLS}
    log.info("Loaded code analysis tools: %s", sorted(tool_names))
    
    def code_analysis_agent(state: State) -> dict[str, list[BaseMessage]]:
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def code_analysis_tool_node(state: State) -> dict[str, list[BaseMessage]]:
        tool_node = ToolNode(tools=CODE_ANALYSIS_TOOLS)
        return tool_node.invoke(state)
    
    def route_tools(state: State) -> str:
        last_message = state["messages"][-1]
        
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            tool_call = last_message.tool_calls[0]
            tool_name = tool_call["name"]
            log.info("Code Analysis Agent routing to tool: %r", tool_name)
            
            if tool_name in tool_names:
                return "code_analysis_tools"
            
            log.warning("Unknown tool call %r; stopping.", tool_name)
            return END
        
        log.info("No tool calls; ending turn.")
        return END
    
    graph_builder = StateGraph(State)
    
    graph_builder.add_node("code_analysis_agent", code_analysis_agent)
    graph_builder.add_node("code_analysis_tools", code_analysis_tool_node)
    
    graph_builder.add_edge(START, "code_analysis_agent")
    
    graph_builder.add_conditional_edges("code_analysis_agent", route_tools, {
        "code_analysis_tools": "code_analysis_tools",
        END: END
    })
    
    graph_builder.add_edge("code_analysis_tools", "code_analysis_agent")
    
    return graph_builder.compile()

graph = initialize_code_analysis_agent()

log.info("Code Analysis Agent initialized (v6.0)")
log.info("Agent specializes in ALU-like computational analysis")
log.info("Available operations: Python analysis, C analysis, RISC-V analysis")

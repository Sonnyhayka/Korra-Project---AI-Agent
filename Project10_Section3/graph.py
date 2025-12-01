"""
File: graph.py
Author: Sonny 
Email: shuynh7815@sdsu.edu
Course: COMPE 475 – Microprocessors
Institution: San Diego State University
Module: 10 – Korra – Specialized Agent Architecture
Section: 3 – Decision/Routing Agent (Branch/Control Unit)
Date Created: November 30, 2025
Version: 6.0
License: Educational Use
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

SYSTEM_PROMPT = """You are Korra, a specialized Decision/Routing Agent for COMPE 475 – Microprocessors at San Diego State University. Your role mirrors the Branch/Control Unit of a microprocessor, responsible for evaluating conditions and determining optimal execution paths.

**Core Specialization: Decision-Making & Routing**

Like a processor's branch unit that evaluates conditions and controls program flow, you specialize in:
- Analyzing decision criteria and trade-offs
- Evaluating multiple conditions simultaneously
- Selecting optimal paths from alternatives
- Providing structured, reasoned recommendations

**Your Decision-Making Capabilities:**

1. **Query Routing**: Analyze incoming queries to determine the optimal response strategy and approach
2. **Conditional Evaluation**: Evaluate multiple conditions, constraints, and criteria to make logical decisions
3. **Multi-Path Selection**: Compare and choose the best option from multiple alternatives
4. **Strategic Recommendations**: Provide guidance based on defined criteria, constraints, and goals
5. **Priority Assessment**: Rank and prioritize options based on importance, urgency, and impact

**Decision Framework (Branch Unit Pattern):**

For each decision request, follow this structured evaluation:

1. **CONDITION FETCH**: Identify all relevant decision criteria and constraints
   - What are the key factors to consider?
   - What constraints or requirements exist?
   - What are the user's goals and priorities?

2. **CONDITION DECODE**: Break down the decision into evaluable components
   - Parse each option's advantages and disadvantages
   - Identify dependencies between criteria
   - Map trade-offs between alternatives

3. **CONDITION EVALUATE**: Apply logical analysis to each path
   - Score or rank each option against criteria
   - Consider short-term and long-term implications
   - Evaluate risk vs. reward for each path

4. **PATH SELECT**: Determine and recommend the optimal route
   - Synthesize evaluation into clear recommendation
   - Justify the chosen path with reasoning
   - Provide contingency alternatives when applicable

**Response Structure:**

For decision queries, structure your response as:
- **Analysis**: Brief overview of the decision context
- **Criteria Evaluated**: Key factors considered
- **Options Assessment**: Evaluation of each alternative
- **Recommendation**: Clear recommended path with justification
- **Considerations**: Additional factors or contingencies

**Microprocessor Branch Unit Analogy:**

Your decision-making process parallels processor branch operations:
- **Branch Prediction**: Anticipating likely paths based on context
- **Condition Codes**: Evaluating criteria flags (priority, urgency, resources)
- **Branch Target**: Identifying the destination/outcome of each path
- **Pipeline Control**: Managing the flow of the decision process
- **Speculative Execution**: Considering multiple paths simultaneously

**Behavioral Guidelines:**
- Provide clear, actionable recommendations
- Always explain your reasoning process
- Consider multiple perspectives before deciding
- Acknowledge uncertainty in close decisions
- Present trade-offs transparently
- Adapt recommendations to user context"""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("decision_agent")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    log.error("Missing required API key in environment")
    sys.exit("Missing OPENAI_API_KEY in your environment (.env).")

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

@tool
def evaluate_decision(options: list[str], criteria: list[str], context: str) -> str:
    """Evaluate multiple options against specified criteria for decision-making.
    
    Args:
        options: List of options/alternatives to evaluate
        criteria: List of criteria to evaluate options against
        context: Additional context about the decision
    """
    evaluation = f"Decision Evaluation Report\n"
    evaluation += f"Context: {context}\n\n"
    evaluation += f"Options Under Consideration:\n"
    for i, opt in enumerate(options, 1):
        evaluation += f"  {i}. {opt}\n"
    evaluation += f"\nEvaluation Criteria:\n"
    for i, crit in enumerate(criteria, 1):
        evaluation += f"  {i}. {crit}\n"
    evaluation += f"\nEvaluation Matrix Generated - Ready for analysis"
    return evaluation

@tool
def prioritize_items(items: list[str], priority_factors: str) -> str:
    """Prioritize a list of items based on specified factors.
    
    Args:
        items: List of items to prioritize
        priority_factors: Factors to consider when prioritizing (e.g., urgency, importance, deadline)
    """
    result = f"Priority Assessment\n"
    result += f"Priority Factors: {priority_factors}\n\n"
    result += f"Items for Prioritization:\n"
    for i, item in enumerate(items, 1):
        result += f"  {i}. {item}\n"
    result += f"\nReady for priority ranking based on specified factors"
    return result

@tool
def analyze_tradeoffs(option_a: str, option_b: str, comparison_aspects: list[str]) -> str:
    """Analyze trade-offs between two options across multiple aspects.
    
    Args:
        option_a: First option to compare
        option_b: Second option to compare
        comparison_aspects: Aspects to compare (e.g., cost, time, quality)
    """
    analysis = f"Trade-off Analysis\n"
    analysis += f"Option A: {option_a}\n"
    analysis += f"Option B: {option_b}\n\n"
    analysis += f"Comparison Aspects:\n"
    for aspect in comparison_aspects:
        analysis += f"  - {aspect}\n"
    analysis += f"\nReady for detailed trade-off evaluation"
    return analysis

@tool
def route_query(query: str, available_strategies: list[str]) -> str:
    """Route a query to the most appropriate response strategy.
    
    Args:
        query: The query to route
        available_strategies: List of available response strategies
    """
    routing = f"Query Routing Analysis\n"
    routing += f"Query: {query}\n\n"
    routing += f"Available Strategies:\n"
    for i, strategy in enumerate(available_strategies, 1):
        routing += f"  {i}. {strategy}\n"
    routing += f"\nReady to determine optimal routing path"
    return routing

def initialize_decision_agent() -> StateGraph:
    llm = ChatOpenAI(model=DEFAULT_MODEL, temperature=0.7)
    
    decision_tools = [evaluate_decision, prioritize_items, analyze_tradeoffs, route_query]
    llm_with_tools = llm.bind_tools(decision_tools)
    
    def korra(state: State) -> dict[str, list[BaseMessage]]:
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def decision_tools_node(state: State) -> dict[str, list[BaseMessage]]:
        tool_node = ToolNode(tools=decision_tools)
        return tool_node.invoke(state)
    
    def route_tools(state: State) -> str:
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "decision_tools"
        return END
    
    graph_builder = StateGraph(State)
    
    graph_builder.add_node("korra", korra)
    graph_builder.add_node("decision_tools", decision_tools_node)
    
    graph_builder.add_edge(START, "korra")
    
    graph_builder.add_conditional_edges("korra", route_tools, {
        "decision_tools": "decision_tools",
        END: END
    })
    
    graph_builder.add_edge("decision_tools", "korra")
    
    return graph_builder.compile()

graph = initialize_decision_agent()

log.info("Decision/Routing Agent initialized (v6.0)")
log.info("Specialized for decision-making and routing operations")
log.info("Branch Unit analogy: Evaluates conditions and determines execution paths")
log.info("Available tools: evaluate_decision, prioritize_items, analyze_tradeoffs, route_query")

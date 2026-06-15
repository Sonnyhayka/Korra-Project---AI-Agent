from langchain_core.tools import StructuredTool

def _evaluate_decision(options: list[str], criteria: list[str], context: str) -> str:
    out = "Decision evaluation\n"
    out += f"Context: {context}\n"
    out += "Options:\n"
    for i, opt in enumerate(options, 1):
        out += f"{i}. {opt}\n"
    out += "Criteria:\n"
    for i, crit in enumerate(criteria, 1):
        out += f"{i}. {crit}\n"
    out += "Evaluation matrix ready"
    return out

def _prioritize_items(items: list[str], priority_factors: str) -> str:
    out = "Priority assessment\n"
    out += f"Factors: {priority_factors}\n"
    out += "Items:\n"
    for i, item in enumerate(items, 1):
        out += f"{i}. {item}\n"
    out += "Ready for ranking"
    return out

def _analyze_tradeoffs(option_a: str, option_b: str, comparison_aspects: list[str]) -> str:
    out = "Trade-off analysis\n"
    out += f"Option A: {option_a}\n"
    out += f"Option B: {option_b}\n"
    out += "Aspects:\n"
    for aspect in comparison_aspects:
        out += f"{aspect}\n"
    out += "Ready for evaluation"
    return out

def _route_query(query: str, available_strategies: list[str]) -> str:
    out = "Query routing\n"
    out += f"Query: {query}\n"
    out += "Strategies:\n"
    for i, strategy in enumerate(available_strategies, 1):
        out += f"{i}. {strategy}\n"
    out += "Ready to select path"
    return out

evaluate_decision = StructuredTool.from_function(func=_evaluate_decision, name="evaluate_decision", description="Evaluate options against criteria for a decision")
prioritize_items = StructuredTool.from_function(func=_prioritize_items, name="prioritize_items", description="Prioritize items by given factors")
analyze_tradeoffs = StructuredTool.from_function(func=_analyze_tradeoffs, name="analyze_tradeoffs", description="Compare two options across aspects")
route_query = StructuredTool.from_function(func=_route_query, name="route_query", description="Route a query among available strategies")

DECISION_TOOLS = [evaluate_decision, prioritize_items, analyze_tradeoffs, route_query]

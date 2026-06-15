from tools import decision as d

def test_evaluate_decision():
    out = d.evaluate_decision.invoke({"options": ["A", "B"], "criteria": ["cost"], "context": "pick one"})
    assert "A" in out and "cost" in out

def test_prioritize_items():
    out = d.prioritize_items.invoke({"items": ["task1", "task2"], "priority_factors": "urgency"})
    assert "task1" in out and "urgency" in out

def test_analyze_tradeoffs():
    out = d.analyze_tradeoffs.invoke({"option_a": "X", "option_b": "Y", "comparison_aspects": ["speed"]})
    assert "X" in out and "Y" in out and "speed" in out

def test_route_query():
    out = d.route_query.invoke({"query": "where to go", "available_strategies": ["s1", "s2"]})
    assert "where to go" in out and "s1" in out

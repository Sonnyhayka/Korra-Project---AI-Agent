import pytest

def test_graph_builds():
    import graph
    assert graph.graph is not None

def test_missing_key_raises(monkeypatch):
    import graph
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        graph.build_graph()

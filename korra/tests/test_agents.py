from agents.memory_agent import build_memory_agent
from agents.code_agent import build_code_agent
from agents.decision_agent import build_decision_agent
from agents.io_agent import build_io_agent

def test_memory_agent_name():
    assert build_memory_agent().name == "memory_agent"

def test_code_agent_name():
    assert build_code_agent().name == "code_agent"

def test_decision_agent_name():
    assert build_decision_agent().name == "decision_agent"

def test_io_agent_name():
    assert build_io_agent().name == "io_agent"

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph_supervisor import create_supervisor
from agents.memory_agent import build_memory_agent
from agents.code_agent import build_code_agent
from agents.decision_agent import build_decision_agent
from agents.io_agent import build_io_agent
from prompts import SUPERVISOR_PROMPT

load_dotenv()

def build_graph():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required. Set it in your .env file.")
    specialists = [build_memory_agent(), build_code_agent(), build_decision_agent(), build_io_agent()]
    supervisor_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    workflow = create_supervisor(specialists, model=supervisor_model, prompt=SUPERVISOR_PROMPT)
    return workflow.compile()

graph = build_graph()

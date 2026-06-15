from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from tools.decision import DECISION_TOOLS
from prompts import DECISION_PROMPT

def build_decision_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    return create_agent(llm, DECISION_TOOLS, system_prompt=DECISION_PROMPT, name="decision_agent")

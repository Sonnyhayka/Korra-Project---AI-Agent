from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from tools.code_analysis import CODE_TOOLS
from prompts import CODE_PROMPT

def build_code_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    return create_agent(llm, CODE_TOOLS, system_prompt=CODE_PROMPT, name="code_agent")

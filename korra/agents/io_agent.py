from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from tools.io_tools import IO_TOOLS
from prompts import IO_PROMPT

def build_io_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    return create_agent(llm, IO_TOOLS, system_prompt=IO_PROMPT, name="io_agent")

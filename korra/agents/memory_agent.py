from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from tools.database import DATABASE_TOOLS, initialize_database, seed_sample_data
from prompts import MEMORY_PROMPT

def build_memory_agent():
    initialize_database()
    seed_sample_data()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    return create_agent(llm, DATABASE_TOOLS, system_prompt=MEMORY_PROMPT, name="memory_agent")

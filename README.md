# Korra Project - AI Agent

An AI-powered multi-agent system built with LangGraph, designed to demonstrate microprocessor architecture concepts through specialized AI agents.

## Overview

This project implements a modular AI agent architecture inspired by CPU design principles. Each agent module mirrors components found in modern microprocessors, providing both practical AI capabilities and educational value for understanding computer architecture.

## Project Structure

```
Korra-Project---AI-Agent/
├── Project10_Section1/     # Database Search Agent (Memory/Load-Store Unit)
│   ├── graph.py            # Main agent implementation
│   ├── tools/              # Database operation tools
│   │   └── database_tool.py
│   ├── langgraph.json      # LangGraph configuration
│   └── pyproject.toml      # Dependencies
├── .env.example            # Environment variables template
├── .gitignore              # Git ignore rules
├── SECURITY.md             # Security policy
└── README.md               # This file
```

## Modules

### Project10_Section1: Database Search Agent (v6.0)

**Microprocessor Analogy**: Memory/Load-Store Unit

This agent specializes in database and memory operations, mirroring how processors use dedicated load-store units for memory access.

**Capabilities**:
- Conversation history storage and retrieval
- Student record queries (name, ID, major, GPA)
- Course catalog searches
- Data persistence across sessions
- General database search operations

## Prerequisites

- Python 3.11 or higher
- LangGraph CLI
- OpenAI API key
- LangSmith API key (optional, for tracing)

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/Korra-Project---AI-Agent.git
   cd Korra-Project---AI-Agent
   ```

2. **Set up environment variables**:
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and add your API keys:
   ```
   LANGSMITH_PROJECT=korra
   LANGSMITH_API_KEY=your_langsmith_key
   OPENAI_API_KEY=your_openai_key
   GITHUB_TOKEN=your_github_token
   ```

3. **Install dependencies**:
   ```bash
   cd Project10_Section1
   pip install -e .
   ```

## Running the Agent

### Using LangGraph Studio

1. Navigate to the project directory:
   ```bash
   cd Project10_Section1
   ```

2. Start LangGraph development server:
   ```bash
   langgraph dev
   ```

3. Open LangGraph Studio in your browser:
   ```
   https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
   ```

## Test Scenarios

### Database Search Agent (Project10_Section1)

| Scenario | Example Prompt |
|----------|----------------|
| Store conversation | `Store this message with session ID "demo123": Hello, this is a test.` |
| Retrieve history | `Retrieve conversation history for session "demo123"` |
| Query student | `Find information about Alice Johnson` |
| Search courses | `What courses are available with code COMPE?` |
| Student enrollments | `What courses is student S001 enrolled in?` |
| List sessions | `Show me all conversation sessions` |

### Sample Data

The database comes pre-seeded with:

**Students**:
| ID | Name | Major | GPA |
|----|------|-------|-----|
| S001 | Alice Johnson | Computer Engineering | 3.8 |
| S002 | Bob Smith | Electrical Engineering | 3.5 |
| S003 | Carol Williams | Computer Science | 3.9 |
| S004 | David Brown | Computer Engineering | 3.2 |
| S005 | Eva Martinez | Computer Science | 3.7 |

**Courses**:
| Code | Name | Credits |
|------|------|---------|
| COMPE475 | Microprocessors | 3 |
| COMPE375 | Digital Logic Design | 3 |
| CS530 | AI and Machine Learning | 3 |
| EE440 | Signals and Systems | 3 |
| COMPE560 | Computer Architecture | 3 |

## Architecture

### Microprocessor Parallels

| Agent Component | CPU Equivalent | Function |
|-----------------|----------------|----------|
| Database Agent | Load-Store Unit | Memory access operations |
| Tool Functions | ALU Operations | Data processing |
| State Management | Registers | Temporary data storage |
| Message History | Cache | Recent data access |

### Technology Stack

- **LangGraph**: Agent orchestration framework
- **LangChain**: LLM integration
- **OpenAI GPT-4o-mini**: Language model
- **SQLite**: Local database storage
- **LangSmith**: Observability and tracing

## Configuration

### langgraph.json

```json
{
    "dependencies": ["."],
    "graphs": {
        "agent": "./graph.py:graph"
    }
}
```

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key | Yes |
| `LANGSMITH_API_KEY` | LangSmith API key | No |
| `LANGSMITH_PROJECT` | LangSmith project name | No |
| `GITHUB_TOKEN` | GitHub access token | No |

## Contributing

1. Fork the repository
2. Create a feature branch
3. Follow security guidelines in `SECURITY.md`
4. Never commit API keys or secrets
5. Submit a pull request

## Security

See [SECURITY.md](SECURITY.md) for security policies and best practices.

**Important**: Never commit `.env` files or API keys to the repository.

## License

This project is for educational purposes as part of FPGA/Microprocessor coursework.

## Acknowledgments

- LangChain and LangGraph teams for the agent framework
- OpenAI for GPT models
- Course instructors for the microprocessor architecture concepts
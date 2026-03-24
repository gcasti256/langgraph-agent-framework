# LangGraph Agent Framework

A production-grade multi-agent orchestration framework built on [LangGraph](https://langchain-ai.github.io/langgraph/) — the leading open-source agentic AI framework by LangChain.

Build, compose, and deploy multi-agent workflows with structured state management, human-in-the-loop approval gates, checkpointing, and streaming — all exposed through a FastAPI REST + WebSocket API.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                         │
│   REST /api/workflows/run    WS /ws/workflow (streaming)    │
└──────────────────────────┬──────────────────────────────────┘
                           │
                ┌──────────▼──────────┐
                │   MultiAgent        │
                │   Orchestrator      │
                │  (LangGraph         │
                │   StateGraph)       │
                └──────────┬──────────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
   ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
   │  Supervisor  │ │   Planner   │ │  Specialist  │
   │   Agent      │ │   Agent     │ │   Agents     │
   │ (Router)     │ │ (Decompose) │ │ (Execute)    │
   └──────┬───────┘ └─────────────┘ └──────┬───────┘
          │                                │
          │    ┌────────────────────┐       │
          └───►│  Human-in-the-Loop │◄──────┘
               │  Approval Gate     │
               └────────────────────┘
                         │
               ┌─────────▼─────────┐
               │   Checkpoint       │
               │   (SQLite/Memory)  │
               └───────────────────┘

Agent Workflow (LangGraph StateGraph):
┌───────────┐     ┌──────────┐     ┌────────────┐     ┌──────────┐
│ Supervisor ├────►│ Planner  ├────►│ Researcher ├────►│  Coder   │
│  (route)   │     │(decompose│     │  (search + │     │(generate │
│            │◄────┤  + plan) │     │ synthesize)│     │+ review) │
└───────────┘     └──────────┘     └────────────┘     └──────┬───┘
      ▲                                                       │
      └──────────────── synthesize final output ──────────────┘
```

## Features

- **Multi-Agent Orchestration** — Compose agent workflows as LangGraph StateGraphs with conditional routing, parallel execution, and agent handoffs
- **Built-in Agent Library** — Supervisor (routing), Planner (task decomposition), Researcher (web search + synthesis), Coder (generation + review)
- **Tool System** — Decorator-based tool creation with automatic Pydantic validation. Built-in: web search, file I/O, sandboxed code execution
- **Human-in-the-Loop** — Approval gates that pause workflows for human review before critical actions
- **State Persistence** — Checkpointing via LangGraph's built-in savers (memory, SQLite) for workflow resumption and replay
- **Streaming** — Real-time workflow output via WebSocket connections
- **REST API** — FastAPI server for running workflows, checking history, and health monitoring
- **Type-Safe** — Full type hints, Pydantic v2 models, mypy strict mode compatible

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Agent Runtime | LangGraph, LangChain Core |
| API Server | FastAPI, Uvicorn |
| Validation | Pydantic v2 |
| State Persistence | SQLite (aiosqlite), Memory |
| Testing | pytest, pytest-asyncio, pytest-cov |
| Linting | Ruff |
| Type Checking | mypy (strict) |
| CI/CD | GitHub Actions |
| Containerization | Docker |

## Quick Start

### Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/) 1.8+

### Installation

```bash
git clone https://github.com/gcasti256/langgraph-agent-framework.git
cd langgraph-agent-framework

# Install dependencies
poetry install

# Copy environment config
cp .env.example .env
# Edit .env with your API keys
```

### Run the API Server

```bash
poetry run lagf
# or
poetry run uvicorn src.api.server:app --reload --port 8000
```

### Run a Workflow via API

```bash
# Health check
curl http://localhost:8000/health

# Execute a research workflow
curl -X POST http://localhost:8000/api/workflows/run \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Research the latest advances in multi-agent AI systems",
    "workflow_type": "research"
  }'

# Execute a code review
curl -X POST http://localhost:8000/api/workflows/run \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Review the authentication module for security issues",
    "workflow_type": "code_review"
  }'
```

### Run Examples

```bash
poetry run python -m examples.research_assistant
poetry run python -m examples.code_reviewer
poetry run python -m examples.data_analyst
```

## Usage — Building Custom Agents

### Define an Agent

```python
from src.framework.base import BaseAgent
from src.framework.state import AgentState, TaskStatus


class MyAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "my_agent"

    @property
    def system_prompt(self) -> str:
        return "You are a specialized agent for..."

    async def process(self, state: AgentState) -> AgentState:
        task = state.get("task", "")
        # Your logic here
        return self.create_response(
            content=f"Processed: {task}",
            status=TaskStatus.COMPLETED,
        )
```

### Create Custom Tools

```python
from src.tools.base import tool


@tool(name="analyze_data", description="Analyze a dataset")
async def analyze_data(data: str, metric: str = "mean") -> str:
    # Your tool logic
    return f"Analysis of {data} using {metric}: ..."
```

### Compose a Workflow

```python
from src.framework.orchestrator import MultiAgentOrchestrator

orchestrator = MultiAgentOrchestrator()
orchestrator.add_agent(my_supervisor)
orchestrator.add_agent(my_researcher)
orchestrator.add_agent(my_coder)

result = await orchestrator.run(
    task="Build a data pipeline",
    entry_point="my_supervisor",
)
```

## Project Structure

```
langgraph-agent-framework/
├── src/
│   ├── framework/          # Core framework
│   │   ├── base.py         # BaseAgent abstract class
│   │   ├── orchestrator.py # MultiAgentOrchestrator (LangGraph StateGraph)
│   │   ├── state.py        # AgentState schema with reducers
│   │   ├── checkpoint.py   # State persistence (Memory/SQLite)
│   │   ├── config.py       # Framework settings (env-based)
│   │   └── exceptions.py   # Custom exception hierarchy
│   ├── agents/             # Built-in agents
│   │   ├── supervisor_agent.py  # Task routing
│   │   ├── planner_agent.py     # Task decomposition
│   │   ├── research_agent.py    # Web search + synthesis
│   │   └── code_agent.py        # Code generation + review
│   ├── tools/              # Tool system
│   │   ├── base.py         # @tool decorator
│   │   ├── builtin.py      # Built-in tools (search, file, code exec)
│   │   └── registry.py     # Tool discovery registry
│   └── api/                # API layer
│       ├── server.py       # FastAPI app + routes
│       └── models.py       # Request/response schemas
├── examples/               # Example workflows
│   ├── research_assistant.py
│   ├── code_reviewer.py
│   └── data_analyst.py
├── tests/                  # Test suite (30+ tests)
├── .github/workflows/      # CI/CD
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Testing

```bash
# Run all tests
poetry run pytest -v

# With coverage
poetry run pytest --cov=src --cov-report=term-missing

# Run specific test module
poetry run pytest tests/test_agents.py -v
```

## Docker

```bash
docker build -t langgraph-agent-framework .
docker run -p 8000:8000 --env-file .env langgraph-agent-framework
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Write tests for your changes
4. Ensure all tests pass (`poetry run pytest`)
5. Lint your code (`poetry run ruff check .`)
6. Commit with semantic messages (`git commit -m 'feat: add amazing feature'`)
7. Push and open a Pull Request

## License

MIT — see [LICENSE](LICENSE) for details.

# four-lanes

**Where retrieval ends, actions begin, tools connect, and agents coordinate.**

Self-contained Python implementations of the four core AI architecture patterns — RAG, AI Agents, MCP, and A2A — with a Streamlit dashboard for side-by-side comparison. No API keys required.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## The Four Lanes

| Lane | Pattern | What It Does | Key Insight |
|------|---------|-------------|-------------|
| 🔴 | **RAG** | Retrieves knowledge from documents to ground LLM responses | Runtime context injection reduces hallucinations |
| 🟠 | **AI Agents** | Plans and executes multi-step tasks autonomously | Closed-loop reasoning with tool access and memory |
| 🟢 | **MCP** | Standardizes how LLMs discover and use external tools | One protocol to connect any tool to any model |
| 🔵 | **A2A** | Coordinates multiple specialized agents on complex tasks | Agents discover each other and delegate work |

These aren't competing approaches — they're **complementary layers**:

```
RAG retrieves knowledge
  → Agents act on it
    → MCP standardizes tool access
      → A2A coordinates multiple agents
```

---

## Quick Start

### 1. Clone

```bash
git clone https://github.com/<your-username>/four-lanes.git
cd four-lanes
```

### 2. Install dependencies

```bash
pip install numpy streamlit
```

### 3. Run the Streamlit dashboard

```bash
streamlit run streamlit_app.py
```

### 4. Or explore the Jupyter notebook

```bash
jupyter notebook MCP_vs_RAG_vs_AIAgents_vs_A2A.ipynb
```

---

## Streamlit Dashboard

The dashboard has three modes:

### 🔬 Individual Lanes
Run one pattern at a time. Each lane has sample queries and shows detailed execution traces.

### ⚡ Compare All
Fire the same query through all four patterns simultaneously. Results appear in side-by-side tabs with a comparison summary showing latency, steps executed, chunks retrieved, and agents used.

### 🎯 Unified Orchestrator
The system auto-classifies your query and activates only the relevant pattern(s), demonstrating how the four lanes work together in a real system.

---

## What's Inside

### 🔴 Lane 1 — RAG (Retrieval-Augmented Generation)

**Pipeline:** User Question → Embed → Retrieve top-k → Rerank → Compose Prompt

- `SimpleVectorStore` — TF-IDF bag-of-words embeddings with cosine similarity search
- `SimpleReranker` — keyword overlap scoring with category-based metadata boosting
- `RAGPipeline` — end-to-end retrieve → rerank → prompt composition
- 8-document knowledge base (incident playbooks, API docs, post-mortems)

```python
rag = RAGPipeline(KNOWLEDGE_BASE)
result = rag.run("What should I do during a P1 incident?")
# → Retrieves incident response playbook, composes grounded prompt
```

### 🟠 Lane 2 — AI Agents

**Loop:** Plan → Act → Observe → Reflect → Repeat

- `ToolRegistry` — register and invoke tools (calculator, database, web search)
- `AgentMemory` — dual memory: short-term (recent steps) + long-term (persistent facts)
- `TaskPlanner` — pattern-matching planner that selects tools based on the task
- `AIAgent` — full agent loop with configurable autonomy and human-in-the-loop checkpoints

```python
agent = AIAgent(registry, autonomy=0.8)
result = agent.run("Query the database for all active users")
# → Plans: database_query → Executes → Observes 2 rows → Reflects: complete
```

### 🟢 Lane 3 — MCP (Model Context Protocol)

**Architecture:** MCP Host → MCP Client → MCP Server → Backend

- `MCPServer` — JSON-RPC 2.0 server exposing tools, resources, and prompts
- `MCPClient` — connects to a single server with initialize/list/call methods
- `MCPHost` — manages multiple clients, enables cross-server tool discovery
- Three backend servers: CRM System, SQL Warehouse, External APIs

```python
host = MCPHost()
host.connect(crm_server)
host.connect(sql_server)
result = host.use_tool("crm-server", "get_pipeline")
# → {"total_deals": 3, "total_value": 200000, "stages": {...}}
```

### 🔵 Lane 4 — A2A (Agent-to-Agent Protocol)

**Architecture:** Supervisor ↔ Worker Agents via Discovery + Task Delegation

- `AgentCard` — JSON descriptor advertising an agent's capabilities
- `AgentDiscovery` — registry where agents publish cards for discovery
- `A2ATask` — unit of work with messages, artifacts, and a state machine
- Three worker agents: Web Scraper, Translator, Data Analyst
- `SupervisorAgent` — decomposes objectives, discovers workers, delegates, aggregates

```python
supervisor = SupervisorAgent(discovery)
result = supervisor.run_workflow("Scrape AI news, analyze it, translate to Spanish")
# → Web Scraper ✅ → Data Analyst ✅ → Translator ✅ (3 artifacts)
```

### 🔗 Lane 5 — Unified Orchestrator

Combines all four patterns into a single system that classifies queries and activates the right lane(s):

```python
orchestrator = UnifiedAIOrchestrator(rag, mcp_host, supervisor)
result = orchestrator.process("Show me the CRM pipeline and email the team")
# → Activates: MCP (pipeline data + send email)
```

---

## Project Structure

```
four-lanes/
├── README.md
├── streamlit_app.py                        # Streamlit dashboard (all 4 patterns + comparison)
├── MCP_vs_RAG_vs_AIAgents_vs_A2A.ipynb     # Jupyter notebook (step-by-step walkthrough)
└── LICENSE
```

---

## How the Patterns Compare

| Dimension | RAG | AI Agents | MCP | A2A |
|-----------|-----|-----------|-----|-----|
| **Primary action** | Retrieve | Plan + execute | Connect | Coordinate |
| **Data flow** | Documents → LLM | LLM → Tools → LLM | Host → Server → Backend | Agent → Agent |
| **State** | Stateless | Memory (short + long term) | Stateless per call | Task state machine |
| **Human involvement** | Query only | Configurable autonomy | None (tool layer) | Human-in-the-loop |
| **Scales by** | Adding documents | Adding tools | Adding servers | Adding agents |
| **Best for** | Knowledge Q&A | Multi-step tasks | Tool standardization | Complex workflows |

---

## Extending This Project

**Add a new knowledge source to RAG:**
```python
KNOWLEDGE_BASE.append({
    "text": "Your new document content here...",
    "metadata": {"source": "docs/new.md", "category": "product-docs"}
})
```

**Register a new tool for the Agent:**
```python
registry.register("my_tool", "Description", lambda param: {"result": "value"})
```

**Add a new MCP server:**
```python
my_server = MCPServer("my-backend")
my_server.register_tool("my_action", "Does something", handler_fn)
host.connect(my_server)
```

**Create a new A2A worker agent:**
```python
class MyAgent(A2AAgentBase):
    def __init__(self):
        super().__init__(AgentCard("My Agent", "Does X", ["skill_x"]))
    def handle_task(self, task):
        # Your logic here
        task.state = TaskState.COMPLETED
        return task

discovery.register(MyAgent())
```

---

## Requirements

- Python 3.10+
- `numpy` — vector operations for RAG
- `streamlit` — dashboard UI

That's it. Everything else is built from scratch with zero external dependencies.

---

## Inspired By

This project was inspired by the "MCP vs RAG vs AI Agents vs A2A" architecture diagram that maps out where each pattern sits in the modern AI stack. The goal was to turn that diagram into runnable code.

---

## License

MIT — use it however you like.

---

## Contributing

PRs welcome. Some ideas:

- Add real embedding models (sentence-transformers) to the RAG pipeline
- Implement async MCP transport (SSE/WebSocket)
- Add more A2A worker agents (code executor, image generator)
- Build a proper evaluation framework for comparing pattern effectiveness
- Add LLM integration (OpenAI/Anthropic) for actual generation in the RAG pipeline

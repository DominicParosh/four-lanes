"""
🧠 MCP vs RAG vs AI Agents vs A2A — Streamlit Dashboard
Run: pip install streamlit && streamlit run app.py
"""

import streamlit as st
import json, re, time, uuid, math, random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from abc import ABC, abstractmethod
from enum import Enum
import numpy as np

random.seed(42)
np.random.seed(42)

# ============================================================
# LANE 1 — RAG
# ============================================================

class SimpleVectorStore:
    def __init__(self):
        self.documents, self.vocab, self.vectors = [], {}, []

    @staticmethod
    def _tokenize(text): return re.findall(r'\b\w+\b', text.lower())

    def _build_vocab(self):
        token_set = set()
        for doc in self.documents: token_set.update(self._tokenize(doc['text']))
        self.vocab = {t: i for i, t in enumerate(sorted(token_set))}

    def _vectorize(self, text):
        tokens = self._tokenize(text)
        vec = np.zeros(len(self.vocab))
        for t in tokens:
            if t in self.vocab: vec[self.vocab[t]] += 1
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def add_documents(self, docs):
        self.documents.extend(docs)
        self._build_vocab()
        self.vectors = [self._vectorize(d['text']) for d in self.documents]

    def search(self, query, top_k=3):
        q_vec = self._vectorize(query)
        scores = [float(np.dot(q_vec, v)) for v in self.vectors]
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        return [{'text': self.documents[idx]['text'], 'metadata': self.documents[idx].get('metadata', {}),
                 'score': round(score, 4)} for idx, score in ranked[:top_k]]


class SimpleReranker:
    CATEGORY_BOOST = {"playbook": 1.2, "policy": 1.1, "product-docs": 1.0, "postmortem": 0.9}
    def rerank(self, query, results, top_k=3):
        query_tokens = set(re.findall(r'\b\w+\b', query.lower()))
        scored = []
        for r in results:
            doc_tokens = set(re.findall(r'\b\w+\b', r['text'].lower()))
            overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)
            boost = self.CATEGORY_BOOST.get(r.get('metadata', {}).get('category', 'product-docs'), 1.0)
            final_score = (r['score'] * 0.6 + overlap * 0.4) * boost
            scored.append({**r, 'rerank_score': round(final_score, 4)})
        scored.sort(key=lambda x: -x['rerank_score'])
        return scored[:top_k]


KNOWLEDGE_BASE = [
    {"text": "Incident Response Playbook: When a P1 incident occurs, the on-call engineer must acknowledge within 5 minutes, open a war room, page the service owner, and begin root cause analysis. Escalate to VP-Eng if not mitigated within 30 minutes.",
     "metadata": {"source": "policies/incident-response.md", "category": "playbook"}},
    {"text": "Data Retention Policy: Customer PII must be encrypted at rest using AES-256. Retention period is 90 days for logs, 7 years for financial records. GDPR deletion requests must be fulfilled within 30 calendar days.",
     "metadata": {"source": "policies/data-retention.md", "category": "policy"}},
    {"text": "API Rate Limits: Free tier allows 100 requests/minute. Pro tier allows 1000 req/min. Enterprise tier has custom limits. Exceeding limits returns HTTP 429.",
     "metadata": {"source": "docs/api-rate-limits.md", "category": "product-docs"}},
    {"text": "Authentication: We support OAuth 2.0 with PKCE for SPAs, API keys for server-to-server, and JWT bearer tokens. Tokens expire after 1 hour. Refresh tokens are valid for 30 days.",
     "metadata": {"source": "docs/authentication.md", "category": "product-docs"}},
    {"text": "Post-mortem 2024-03-15: Database failover caused 23-minute outage. Root cause: connection pool exhaustion due to leaked connections in the payments microservice.",
     "metadata": {"source": "postmortems/2024-03-15.md", "category": "postmortem"}},
    {"text": "Post-mortem 2024-06-22: Search service returned stale results for 2 hours. Root cause: Elasticsearch index refresh interval was set to 60s but cache TTL was 2h.",
     "metadata": {"source": "postmortems/2024-06-22.md", "category": "postmortem"}},
    {"text": "Deployment Guide: All production deployments use blue-green strategy via Kubernetes. Canary rollouts expose 5% traffic first, then 25%, then 100%. Rollback is automatic if error rate exceeds 1%.",
     "metadata": {"source": "docs/deployment.md", "category": "product-docs"}},
    {"text": "Monitoring & Alerting: Use Prometheus for metrics, Grafana for dashboards, PagerDuty for alerting. SLO targets: 99.9% availability, p99 latency < 200ms.",
     "metadata": {"source": "docs/monitoring.md", "category": "product-docs"}},
]


class RAGPipeline:
    def __init__(self, kb):
        self.store = SimpleVectorStore()
        self.store.add_documents(kb)
        self.reranker = SimpleReranker()

    def retrieve(self, query, top_k=3):
        raw = self.store.search(query, top_k=top_k * 2)
        return self.reranker.rerank(query, raw, top_k=top_k)

    def compose_prompt(self, query, chunks):
        ctx = "\n\n".join(f"[{c['metadata'].get('source','?')}]\n{c['text']}" for c in chunks)
        return f"Answer using ONLY the context below.\n\n--- CONTEXT ---\n{ctx}\n\n--- QUESTION ---\n{query}\n\n--- ANSWER ---"

    def run(self, query, top_k=3):
        t0 = time.time()
        chunks = self.retrieve(query, top_k)
        prompt = self.compose_prompt(query, chunks)
        elapsed = round((time.time() - t0) * 1000, 1)
        return {"query": query, "chunks": chunks, "prompt": prompt, "latency_ms": elapsed}


# ============================================================
# LANE 2 — AI Agents
# ============================================================

MOCK_DB = {
    "users": [{"id": 1, "name": "Alice", "role": "admin", "active": True},
              {"id": 2, "name": "Bob", "role": "user", "active": True},
              {"id": 3, "name": "Charlie", "role": "user", "active": False}],
    "orders": [{"id": 101, "user_id": 1, "total": 250.00, "status": "shipped"},
               {"id": 102, "user_id": 2, "total": 89.99, "status": "pending"},
               {"id": 103, "user_id": 1, "total": 175.50, "status": "delivered"}],
}

@dataclass
class Tool:
    name: str; description: str; function: Callable

class ToolRegistry:
    def __init__(self): self.tools = {}
    def register(self, name, desc, fn): self.tools[name] = Tool(name, desc, fn)
    def execute(self, name, **kw):
        t = self.tools.get(name)
        if not t: return {"error": f"Tool '{name}' not found"}
        try: return t.function(**kw)
        except Exception as e: return {"error": str(e)}

def build_registry():
    reg = ToolRegistry()
    reg.register("calculator", "Evaluate math", lambda expression: {"result": eval(expression, {"__builtins__": {}}, {"math": math})})
    def qdb(table, filters=None):
        if table not in MOCK_DB: return {"error": f"Table '{table}' not found"}
        rows = MOCK_DB[table]
        if filters: rows = [r for r in rows if all(r.get(k)==v for k,v in filters.items())]
        return {"table": table, "rows": rows, "count": len(rows)}
    reg.register("database_query", "Query database", qdb)
    def wsearch(query):
        for kw, res in {"weather": "Sunny, 72°F", "python": "Python 3.12 released"}.items():
            if kw in query.lower(): return {"query": query, "results": [{"title": kw.title(), "snippet": res}]}
        return {"query": query, "results": [{"title": "Result", "snippet": f"Results for: {query}"}]}
    reg.register("web_search", "Search the web", wsearch)
    return reg


class AIAgent:
    PATTERNS = [(r'(?i)calculate|compute|math', 'calculator'),
                (r'(?i)database|query|users|orders', 'database_query'),
                (r'(?i)search|look up|weather|news', 'web_search')]

    def __init__(self, registry, autonomy=0.7):
        self.tools = registry
        self.autonomy = autonomy

    def run(self, task):
        t0 = time.time()
        plan = [{"tool": tn, "reason": f"Matched '{tn}'"} for p, tn in self.PATTERNS if re.search(p, task)]
        if not plan: plan = [{"tool": "web_search", "reason": "Default"}]

        steps = []
        for step in plan[:5]:
            kwargs = self._args(task, step["tool"])
            obs = self.tools.execute(step["tool"], **kwargs)
            human_check = random.random() > self.autonomy
            refl = self._reflect(obs)
            steps.append({"tool": step["tool"], "args": kwargs, "observation": obs,
                          "reflection": refl, "human_checkpoint": human_check})
        elapsed = round((time.time() - t0) * 1000, 1)
        return {"task": task, "plan": plan, "steps": steps, "latency_ms": elapsed}

    def _args(self, task, tool):
        if tool == "calculator":
            nums = re.findall(r'[\d.+\-*/()]+', task)
            return {"expression": nums[0] if nums else "1+1"}
        elif tool == "database_query":
            for t in MOCK_DB:
                if t in task.lower(): return {"table": t}
            return {"table": "users"}
        return {"query": task}

    def _reflect(self, obs):
        if "error" in obs: return {"status": "retry", "reason": obs["error"]}
        if isinstance(obs, dict) and obs.get("count", 1) == 0: return {"status": "adjust", "reason": "No results"}
        return {"status": "complete", "reason": "Looks good"}


# ============================================================
# LANE 3 — MCP
# ============================================================

@dataclass
class MCPRequest:
    id: str = ""; method: str = ""; params: dict = field(default_factory=dict)

@dataclass
class MCPResponse:
    id: str = ""; result: Any = None; error: Optional[dict] = None
    def to_dict(self):
        d = {"id": self.id}
        d["error" if self.error else "result"] = self.error or self.result
        return d

class MCPServer:
    def __init__(self, name):
        self.name = name
        self._tools, self._resources, self._handlers = {}, {}, {}
    def register_tool(self, name, desc, handler):
        self._tools[name] = {"name": name, "description": desc}
        self._handlers[f"tool:{name}"] = handler
    def register_resource(self, uri, name, fn):
        self._resources[uri] = {"uri": uri, "name": name}
        self._handlers[f"resource:{uri}"] = fn
    def handle_request(self, req):
        resp = MCPResponse(id=req.id)
        if req.method == "initialize":
            resp.result = {"server": self.name, "protocol": "2025-03-26"}
        elif req.method == "tools/list":
            resp.result = {"tools": list(self._tools.values())}
        elif req.method == "tools/call":
            h = self._handlers.get(f"tool:{req.params.get('name','')}")
            if h: resp.result = {"content": json.dumps(h(**req.params.get("arguments", {})), default=str)}
            else: resp.error = {"message": "Tool not found"}
        elif req.method == "resources/list":
            resp.result = {"resources": list(self._resources.values())}
        elif req.method == "resources/read":
            h = self._handlers.get(f"resource:{req.params.get('uri','')}")
            if h: resp.result = {"contents": json.dumps(h(), default=str)}
            else: resp.error = {"message": "Not found"}
        else: resp.error = {"message": f"Unknown: {req.method}"}
        return resp

class MCPClient:
    def __init__(self, server): self.server, self._rid = server, 0
    def _send(self, method, params=None):
        self._rid += 1
        return self.server.handle_request(MCPRequest(id=str(self._rid), method=method, params=params or {})).to_dict()
    def initialize(self): return self._send("initialize")
    def list_tools(self): return self._send("tools/list").get("result", {}).get("tools", [])
    def call_tool(self, name, args=None): return self._send("tools/call", {"name": name, "arguments": args or {}})
    def list_resources(self): return self._send("resources/list").get("result", {}).get("resources", [])

class MCPHost:
    def __init__(self): self.clients = {}
    def connect(self, server):
        c = MCPClient(server); c.initialize(); self.clients[server.name] = c
    def discover_all_tools(self): return {n: c.list_tools() for n, c in self.clients.items()}
    def use_tool(self, srv, tool, args=None):
        c = self.clients.get(srv)
        return c.call_tool(tool, args) if c else {"error": f"Not connected to '{srv}'"}

CRM_CONTACTS = [{"id": "c1", "name": "Acme Corp", "stage": "negotiation", "value": 50000},
                {"id": "c2", "name": "Globex Inc", "stage": "closed-won", "value": 120000},
                {"id": "c3", "name": "Initech", "stage": "prospecting", "value": 30000}]
SQL_TABLES = {"revenue": [{"month": "Jan", "amount": 85000}, {"month": "Feb", "amount": 92000}, {"month": "Mar", "amount": 107000}],
              "customers": [{"id": 1, "name": "Enterprise A", "mrr": 5000}, {"id": 2, "name": "Startup B", "mrr": 500}]}

def build_mcp_host():
    crm = MCPServer("crm-server")
    crm.register_tool("search_contacts", "Search CRM", lambda query="": [c for c in CRM_CONTACTS if query.lower() in json.dumps(c).lower()])
    crm.register_tool("get_pipeline", "Sales pipeline", lambda: {"total_deals": len(CRM_CONTACTS), "total_value": sum(c["value"] for c in CRM_CONTACTS),
        "stages": {c["stage"]: sum(1 for x in CRM_CONTACTS if x["stage"]==c["stage"]) for c in CRM_CONTACTS}})
    crm.register_resource("crm://contacts", "Contacts", lambda: CRM_CONTACTS)

    sql = MCPServer("sql-warehouse")
    sql.register_tool("run_query", "SQL query", lambda table="revenue", limit=10: {"data": SQL_TABLES.get(table,[])[:limit], "table": table})
    sql.register_resource("sql://tables", "Tables", lambda: list(SQL_TABLES.keys()))

    api = MCPServer("external-apis")
    api.register_tool("send_email", "Send email", lambda to="", subject="", body="": {"status": "sent", "to": to, "subject": subject, "id": str(uuid.uuid4())[:8]})
    api.register_tool("create_ticket", "Create ticket", lambda title="", priority="medium": {"ticket_id": f"TK-{random.randint(1000,9999)}", "title": title})

    host = MCPHost()
    for s in [crm, sql, api]: host.connect(s)
    return host


# ============================================================
# LANE 4 — A2A
# ============================================================

class TaskState(Enum):
    SUBMITTED="submitted"; WORKING="working"; COMPLETED="completed"; FAILED="failed"

@dataclass
class AgentCard:
    name: str; description: str; skills: list = field(default_factory=list)
    def to_dict(self): return {"name": self.name, "description": self.description, "skills": self.skills}

@dataclass
class A2ATask:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    state: TaskState = TaskState.SUBMITTED
    messages: list = field(default_factory=list)
    artifacts: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    def add_message(self, role, text): self.messages.append({"role": role, "text": text})
    def add_artifact(self, name, data): self.artifacts.append({"name": name, "data": data})
    def to_dict(self): return {"id": self.id, "state": self.state.value, "messages": self.messages, "artifacts": self.artifacts}

class A2AAgentBase(ABC):
    def __init__(self, card): self.card = card
    @abstractmethod
    def handle_task(self, task): pass

class WebScraperAgent(A2AAgentBase):
    def __init__(self): super().__init__(AgentCard("Web Scraper", "Extracts web content", ["scraping"]))
    def handle_task(self, task):
        task.state = TaskState.WORKING
        q = task.messages[-1]["text"] if task.messages else ""
        scraped = {"url": f"https://example.com/{q.replace(' ','-')}", "words": random.randint(500,2000)}
        task.add_artifact("scraped", scraped)
        task.add_message("agent", f"Scraped {scraped['words']} words")
        task.state = TaskState.COMPLETED; return task

class TranslatorAgent(A2AAgentBase):
    LANGS = {"es": "Traducción española", "fr": "Traduction française", "de": "Deutsche Übersetzung"}
    def __init__(self): super().__init__(AgentCard("Translator", "Translates text", ["translation"]))
    def handle_task(self, task):
        task.state = TaskState.WORKING
        text = task.messages[-1]["text"] if task.messages else ""
        lang = task.metadata.get("target_language", "es")
        task.add_artifact("translation", {"lang": lang, "preview": f"[{self.LANGS.get(lang,'?')}] {text[:60]}"})
        task.add_message("agent", f"Translated to {lang}")
        task.state = TaskState.COMPLETED; return task

class DataAnalystAgent(A2AAgentBase):
    def __init__(self): super().__init__(AgentCard("Data Analyst", "Analyzes datasets", ["analysis"]))
    def handle_task(self, task):
        task.state = TaskState.WORKING
        trend = random.choice(["increasing", "stable", "decreasing"])
        mean_val = round(random.uniform(50, 150), 2)
        task.add_artifact("analysis", {"trend": trend, "mean": mean_val, "recs": ["Focus high segments", "Investigate Q2"]})
        task.add_message("agent", f"Trend: {trend}, Mean: {mean_val}")
        task.state = TaskState.COMPLETED; return task

class AgentDiscovery:
    def __init__(self): self.agents = {}
    def register(self, agent): self.agents[agent.card.name] = agent
    def discover(self): return {n: a.card.to_dict() for n, a in self.agents.items()}
    def get(self, name): return self.agents.get(name)

class SupervisorAgent:
    KW_MAP = {"scrape": "Web Scraper", "extract": "Web Scraper", "web": "Web Scraper", "fetch": "Web Scraper",
              "translate": "Translator", "spanish": "Translator", "french": "Translator",
              "analyze": "Data Analyst", "analysis": "Data Analyst", "insight": "Data Analyst"}

    def __init__(self, disc): self.disc = disc

    def run_workflow(self, objective, target_lang="es"):
        t0 = time.time()
        subs = []
        for kw, name in self.KW_MAP.items():
            if kw in objective.lower() and not any(s["agent"]==name for s in subs):
                subs.append({"agent": name, "description": objective})
        if not subs: subs = [{"agent": "Data Analyst", "description": objective}]

        results = []
        for st in subs:
            agent = self.disc.get(st["agent"])
            if not agent: continue
            task = A2ATask(metadata={"target_language": target_lang})
            task.add_message("user", st["description"])
            completed = agent.handle_task(task)
            results.append({"agent": st["agent"], "task": completed.to_dict()})

        elapsed = round((time.time() - t0) * 1000, 1)
        return {"objective": objective, "subtasks": subs, "results": results,
                "agents": [r["agent"] for r in results],
                "artifacts": sum(len(r["task"]["artifacts"]) for r in results),
                "success": all(r["task"]["state"]=="completed" for r in results),
                "latency_ms": elapsed}

def build_a2a():
    disc = AgentDiscovery()
    for a in [WebScraperAgent(), TranslatorAgent(), DataAnalystAgent()]: disc.register(a)
    return SupervisorAgent(disc)


# ============================================================
# STREAMLIT APP
# ============================================================

st.set_page_config(page_title="MCP vs RAG vs Agents vs A2A", page_icon="🧠", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0f0c29 0%, #161338 50%, #1a1a2e 100%); }
    h1, h2, h3 { color: #e8e8ff !important; }
    .lane-header { padding: 12px 20px; border-radius: 12px; margin-bottom: 16px; font-size: 18px; font-weight: 700; color: white; }
    .rag-header { background: linear-gradient(90deg, #e74c3c, #c0392b); }
    .agent-header { background: linear-gradient(90deg, #f39c12, #e67e22); }
    .mcp-header { background: linear-gradient(90deg, #27ae60, #2ecc71); }
    .a2a-header { background: linear-gradient(90deg, #3498db, #2980b9); }
    .metric-card { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
                   border-radius: 12px; padding: 16px; margin: 8px 0; }
    .result-box { background: rgba(255,255,255,0.03); border-left: 4px solid;
                  border-radius: 0 8px 8px 0; padding: 12px 16px; margin: 8px 0; }
    .rag-border { border-color: #e74c3c; }
    .agent-border { border-color: #f39c12; }
    .mcp-border { border-color: #27ae60; }
    .a2a-border { border-color: #3498db; }
    .compare-badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 12px;
                     font-weight: 600; margin: 2px; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 MCP vs RAG vs AI Agents vs A2A")
st.caption("Where retrieval ends, actions begin, tools connect, and agents coordinate")

# Initialize systems
@st.cache_resource
def init_systems():
    return RAGPipeline(KNOWLEDGE_BASE), build_registry(), build_mcp_host(), build_a2a()

rag_pipeline, tool_registry, mcp_host, a2a_supervisor = init_systems()
agent_instance = AIAgent(tool_registry, autonomy=0.8)

# ── Sidebar ──
with st.sidebar:
    st.header("⚙️ Configuration")
    mode = st.radio("Mode", ["🔬 Individual Lanes", "⚡ Compare All", "🎯 Unified Orchestrator"], index=1)
    st.divider()

    if "Individual" in mode:
        lane = st.selectbox("Select Lane", ["🔴 RAG", "🟠 AI Agents", "🟢 MCP", "🔵 A2A"])
    else:
        lane = None

    st.divider()
    st.markdown("### 📊 Architecture Overview")
    st.markdown("""
    | Pattern | Role |
    |---------|------|
    | **RAG** | Knowledge retrieval |
    | **Agents** | Autonomous execution |
    | **MCP** | Tool standardization |
    | **A2A** | Agent coordination |
    """)

# ── Prebuilt queries ──
SAMPLE_QUERIES = {
    "🔴 RAG": ["What should I do during a P1 incident?", "What are the API rate limits?", "Tell me about the database outage"],
    "🟠 AI Agents": ["Look up the weather today", "Query the database for all users", "Calculate 42 * 17 + 99"],
    "🟢 MCP": ["Get sales pipeline", "Query revenue data", "Send email to team"],
    "🔵 A2A": ["Scrape AI research and translate to Spanish", "Analyze Q3 revenue data", "Fetch climate data and analyze trends"],
}

ALL_QUERIES = [
    "What is our incident response policy?",
    "Query the database for active users",
    "Get the CRM pipeline summary",
    "Scrape AI news, analyze it, translate to Spanish",
]


def render_rag(query):
    st.markdown('<div class="lane-header rag-header">🔴 RAG — Retrieval-Augmented Generation</div>', unsafe_allow_html=True)
    result = rag_pipeline.run(query)
    col1, col2, col3 = st.columns(3)
    col1.metric("Chunks Retrieved", len(result["chunks"]))
    col2.metric("Prompt Length", f"{len(result['prompt'])} chars")
    col3.metric("Latency", f"{result['latency_ms']} ms")

    st.subheader("📦 Retrieved Chunks")
    for i, c in enumerate(result["chunks"]):
        with st.expander(f"Chunk {i+1} — score: {c['rerank_score']} | {c['metadata'].get('source', '?')}"):
            st.write(c["text"])
            st.caption(f"Category: {c['metadata'].get('category', '?')} | Raw score: {c['score']} → Reranked: {c['rerank_score']}")

    with st.expander("📝 Composed Prompt"):
        st.code(result["prompt"], language="text")
    return result


def render_agent(query):
    st.markdown('<div class="lane-header agent-header">🟠 AI Agent — Plan → Act → Observe → Reflect</div>', unsafe_allow_html=True)
    result = agent_instance.run(query)
    col1, col2, col3 = st.columns(3)
    col1.metric("Steps Executed", len(result["steps"]))
    col2.metric("Tools Used", ", ".join(s["tool"] for s in result["steps"]))
    col3.metric("Latency", f"{result['latency_ms']} ms")

    st.subheader("📋 Plan")
    for i, s in enumerate(result["plan"]):
        st.write(f"**Step {i+1}:** `{s['tool']}` — {s['reason']}")

    st.subheader("⚡ Execution Trace")
    for i, s in enumerate(result["steps"]):
        with st.expander(f"Step {i+1}: {s['tool']}"):
            if s["human_checkpoint"]:
                st.warning("🙋 Human checkpoint triggered")
            st.json({"args": s["args"], "observation": s["observation"], "reflection": s["reflection"]})
    return result


def render_mcp(query):
    st.markdown('<div class="lane-header mcp-header">🟢 MCP — Model Context Protocol</div>', unsafe_allow_html=True)

    st.subheader("🔍 Discovered Tools")
    all_tools = mcp_host.discover_all_tools()
    for srv, tools in all_tools.items():
        with st.expander(f"📦 {srv} ({len(tools)} tools)"):
            for t in tools:
                st.write(f"• **{t['name']}**: {t['description']}")

    st.subheader("⚡ Tool Execution")
    t0 = time.time()
    if "pipeline" in query.lower() or "crm" in query.lower():
        result = mcp_host.use_tool("crm-server", "get_pipeline")
        srv_used = "crm-server → get_pipeline"
    elif "revenue" in query.lower() or "sql" in query.lower() or "query" in query.lower():
        result = mcp_host.use_tool("sql-warehouse", "run_query", {"table": "revenue"})
        srv_used = "sql-warehouse → run_query"
    elif "email" in query.lower() or "send" in query.lower():
        result = mcp_host.use_tool("external-apis", "send_email", {"to": "team@co.com", "subject": query[:40]})
        srv_used = "external-apis → send_email"
    else:
        result = mcp_host.use_tool("crm-server", "search_contacts", {"query": query})
        srv_used = "crm-server → search_contacts"
    elapsed = round((time.time() - t0) * 1000, 1)

    col1, col2 = st.columns(2)
    col1.metric("Server → Tool", srv_used)
    col2.metric("Latency", f"{elapsed} ms")
    st.json(result)
    return {"result": result, "server": srv_used, "latency_ms": elapsed}


def render_a2a(query):
    st.markdown('<div class="lane-header a2a-header">🔵 A2A — Agent-to-Agent Protocol</div>', unsafe_allow_html=True)
    result = a2a_supervisor.run_workflow(query)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Agents Used", len(result["agents"]))
    col2.metric("Artifacts", result["artifacts"])
    col3.metric("Success", "✅" if result["success"] else "❌")
    col4.metric("Latency", f"{result['latency_ms']} ms")

    st.subheader("📋 Task Decomposition")
    for i, st_ in enumerate(result["subtasks"]):
        st.write(f"**Sub-task {i+1}:** → `{st_['agent']}`")

    st.subheader("🤝 Agent Results")
    for r in result["results"]:
        with st.expander(f"✅ {r['agent']}"):
            st.json(r["task"])
    return result


# ── Main content ──
if mode == "🔬 Individual Lanes":
    samples = SAMPLE_QUERIES.get(lane, [])
    selected = st.selectbox("Sample queries", ["— Custom —"] + samples)
    query = st.text_input("Enter query", value="" if selected == "— Custom —" else selected)

    if query:
        if "RAG" in lane: render_rag(query)
        elif "Agent" in lane: render_agent(query)
        elif "MCP" in lane: render_mcp(query)
        elif "A2A" in lane: render_a2a(query)


elif mode == "⚡ Compare All":
    st.subheader("Run the same query through all 4 patterns")
    col_q, col_b = st.columns([4, 1])
    with col_q:
        query = st.text_input("Query", value="What should I do during a P1 incident?")
    with col_b:
        st.write("")
        st.write("")
        run = st.button("🚀 Run All", type="primary", use_container_width=True)

    if run and query:
        results = {}
        tab1, tab2, tab3, tab4 = st.tabs(["🔴 RAG", "🟠 AI Agent", "🟢 MCP", "🔵 A2A"])
        with tab1: results["rag"] = render_rag(query)
        with tab2: results["agent"] = render_agent(query)
        with tab3: results["mcp"] = render_mcp(query)
        with tab4: results["a2a"] = render_a2a(query)

        st.divider()
        st.subheader("📊 Comparison Summary")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**🔴 RAG**")
            st.write(f"Chunks: {len(results['rag']['chunks'])}")
            st.write(f"Latency: {results['rag']['latency_ms']}ms")
            st.write(f"Best for: *Knowledge Q&A*")
            st.markdown('</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**🟠 Agent**")
            st.write(f"Steps: {len(results['agent']['steps'])}")
            st.write(f"Latency: {results['agent']['latency_ms']}ms")
            st.write(f"Best for: *Multi-step tasks*")
            st.markdown('</div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**🟢 MCP**")
            st.write(f"Server: {results['mcp']['server']}")
            st.write(f"Latency: {results['mcp']['latency_ms']}ms")
            st.write(f"Best for: *Tool access*")
            st.markdown('</div>', unsafe_allow_html=True)
        with c4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**🔵 A2A**")
            st.write(f"Agents: {len(results['a2a']['agents'])}")
            st.write(f"Latency: {results['a2a']['latency_ms']}ms")
            st.write(f"Best for: *Agent coordination*")
            st.markdown('</div>', unsafe_allow_html=True)


elif mode == "🎯 Unified Orchestrator":
    st.subheader("Unified system — auto-selects the right pattern(s)")
    query = st.text_input("Query", value="Show me the CRM pipeline and email the team")

    if st.button("🚀 Process", type="primary"):
        # Classify
        patterns = []
        if any(k in query.lower() for k in ["what is","how to","policy","explain","incident"]): patterns.append("rag")
        if any(k in query.lower() for k in ["crm","sql","email","pipeline","revenue"]): patterns.append("mcp")
        if any(k in query.lower() for k in ["scrape","translate","analyze","workflow"]): patterns.append("a2a")
        if not patterns: patterns = ["rag"]

        st.info(f"🏷️ Activated patterns: **{', '.join(p.upper() for p in patterns)}**")

        results = {}
        cols = st.columns(len(patterns))
        for i, p in enumerate(patterns):
            with cols[i]:
                if p == "rag": results["rag"] = render_rag(query)
                elif p == "mcp": results["mcp"] = render_mcp(query)
                elif p == "a2a": results["a2a"] = render_a2a(query)

        st.success(f"✅ Completed using: {', '.join(p.upper() for p in results.keys())}")

<div align="center">

# ◈ citegraph copilot

### A GraphRAG research assistant that answers questions about the *structure* of a literature, not just its contents.

Ask how an idea descends from earlier work, which papers use one method but not another, or how two
lines of research connect. Built over a citation graph of **800 arXiv papers** and **2 456 citation
edges**, orchestrated by LangGraph, served by three agents that talk over A2A and share a set of MCP
tools.

[![CI](https://github.com/sergiyclas/citegraph-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/sergiyclas/citegraph-copilot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

<div align="center">

## 🛠 Tech Stack

**Orchestration**<br>
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1c3c3c?logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.3-1c3c3c?logo=langchain&logoColor=white)
![A2A](https://img.shields.io/badge/A2A_Protocol-1.0-4285f4)
![MCP](https://img.shields.io/badge/MCP-FastMCP_3.4-6c5ce7)

**Backend**<br>
![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-2.13-e92063?logo=pydantic&logoColor=white)

**Data**<br>
![Neo4j](https://img.shields.io/badge/Neo4j-2026.06-4581c3?logo=neo4j&logoColor=white)
![OpenAI](https://img.shields.io/badge/embeddings-text--embedding--3--small-412991?logo=openai&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)

**Infrastructure**<br>
![Docker](https://img.shields.io/badge/Docker_Compose-7_services-2496ed?logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/CI-GitHub_Actions-2088ff?logo=githubactions&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-162_tests-0a9edc?logo=pytest&logoColor=white)

</div>

---

## 🎬 Demo

<div align="center">

![Asking a question and reading the evidence graph](docs/demo.gif)

*A question, the papers that answer it, and the citations between them. Clicking `[2]` rings the
paper it refers to and dims everything unconnected.*

**[▶ Watch the full walkthrough](docs/demo.mp4)** – 73 s, including the approval gate

</div>

Nothing in the recording is staged. The answers, the graph and the coverage numbers are whatever the
system produced on that run. The GIF shortens the pauses where the model is working, since 28 of the
73 recorded seconds were a typing indicator; the MP4 keeps the run at its real pace.

<details>
<summary><b>Every screen, and what it shows</b></summary>

<br>

**Empty state** – the corpus, and the three classes of question a flat retriever cannot handle.

![Empty state](docs/01-empty-state.png)

**An answer** – inline citations resolving to real papers, the evidence subgraph beside it. Seeds are
ringed; node size is how often a paper is cited *within this corpus*, so it reflects the graph on
screen rather than a global number.

![Answer with graph](docs/02-answer-with-graph.png)

**A citation is a node** – clicking one rings the paper and highlights the citations touching it.

![Citation highlight](docs/03-citation-highlight.png)

**The trace** – which agent ran, what it decided, and why. Coverage is broken into its parts, so the
routing decision can be audited rather than taken on trust.

![Trace](docs/04-trace.png)

**The approval gate** – coverage came out at 0.31, so the scout proposed papers instead of letting the
assistant answer thinly. The card states why it is asking, what it will cost, and how each candidate
connects to papers already held.

![Human approval](docs/05-human-approval.png)

**Edited, not rubber-stamped** – unchecking a paper excludes it from the ingest.

![Approval edited](docs/06-approval-edited.png)

**Declining** – answering from the existing corpus and reporting the low coverage, rather than padding
the gap.

![Answer after reject](docs/07-answer-after-reject.png)

</details>

---

## 🚀 Quick Start

### Requirements

Docker with about **3 GB of free memory** and 2.5 GB of disk. Neo4j takes 60–90 seconds to become
healthy on a first run.

No API key is needed to start. The citation graph, its embeddings and the extracted methods are
committed to this repository, so the stack comes up populated.

### Run

```bash
git clone https://github.com/sergiyclas/citegraph-copilot.git
cd citegraph-copilot
cp .env.example .env
docker compose up
```

Then open <http://localhost:8070>.

| Service | URL |
|---|---|
| Research UI | <http://localhost:8070> |
| API docs | <http://localhost:8070/docs> |
| Neo4j Browser | <http://localhost:7474> |
| MCP endpoint | <http://localhost:8931/mcp> |

### Two modes, both usable

| | Needs | What works |
|---|---|---|
| **Graph-only** *(no key)* | nothing | Lineage, shortest citation path, neighbourhood, method comparison, the graph visualisation, and every MCP tool. All plain Cypher. |
| **Full** *(`OPENAI_API_KEY` set)* | one key | The above, plus written answers, semantic search, the approval gate and the critic. |

Graph-only is not a degraded fallback: the structural queries are the ones that make the graph worth
having, and none of them need embeddings.

---

## ✨ Features

### 🔗 Questions a flat retriever cannot answer

- **Lineage** – *"Where did rotary position embeddings come from?"* needs an ordered chain along
  `CITES`, not a set of textually similar papers.
- **Set difference** – *"Which papers use LoRA but not quantisation?"* is a JOIN and a negation.
  There is no negation in embedding space.
- **Points of disagreement** – finding papers with a common ancestor, grouping them by method, and
  reporting where they diverge.
- **Structural filters** – citation counts, node degree and author overlap are graph metadata that a
  vector simply does not carry.

### 👤 A human gate that guards something real

- One `interrupt()`, placed before the graph is mutated.
- It gates three things at once: what enters a corpus every later question will read, the tokens
  spent embedding it, and whether the papers are relevant at all.
- The card shows why it is asking, the estimated cost, and each candidate's link count. Unchecking a
  paper excludes it.
- With `CHECKPOINT_BACKEND=sqlite` the container can be restarted mid-approval and the thread
  resumes.

### 🔍 Retrieval that admits when it is lost

- Coverage is **arithmetic, not a model's opinion** – asking a model whether it has enough evidence
  invites it to say yes, and this decision gates real spending.
- Relevance gates the structural score. A vector search always returns *k* rows, so structure alone
  cannot tell "the corpus is about this" from "these are merely the nearest of whatever is in here".
- Off-topic questions score near zero and reach the approval gate instead of producing a confident
  answer from unrelated papers.

### 🧪 An independent critic

- Runs as a separate service, on a different model when `CRITIC_MODEL` is set.
- It never sees the reasoning that produced the draft. A verifier that can read the author's
  justification starts agreeing with it, so the boundary is a process, not a prompt instruction.
- Returns a verdict per sentence; unsupported claims are marked in the answer and can force exactly
  one rewrite.

### 🧰 Tools any client can use

- Six read-only graph tools over MCP, reachable by the agents, the API, and any external MCP client.
- `run_cypher` sits behind two layers: a Neo4j account with no write privileges, and a parser that
  strips comments, string literals and unicode blanks before matching keywords.

---

## 🏗 Architecture

> **A2A is agent-to-agent: task level.** Stateful, long-running, with a lifecycle and an
> `input-required` state.
> **MCP is agent-to-tool: call level.** Stateless, synchronous, described by a JSON schema.

That distinction decides what lives where. `ingest_papers` is an A2A skill rather than an MCP tool,
because mutating the shared graph is a task with a lifecycle and a human approval step – something
the tool protocol has no way to express.

```mermaid
flowchart LR
    B["Browser<br/>vanilla JS + canvas"] -->|HTTP| API

    subgraph orchestration["api :8070"]
        API["FastAPI<br/>+ LangGraph StateGraph"]
    end

    API -->|A2A| GA["graph-analyst :9101"]
    API -->|A2A| LS["literature-scout :9102"]
    API -->|A2A| CR["critic :9103"]

    GA -->|MCP| MCP["mcp-server :8931"]
    LS -->|HTTPS| EXT["arXiv · Semantic Scholar"]
    MCP -->|Bolt| NEO[("Neo4j<br/>citation graph")]

    CD["external MCP client"] -.->|MCP| MCP
```

### How a question flows

```
plan ──▶ retrieve_graph ──▶ assess_coverage
                                 │
      coverage sufficient ───────┼──────▶ synthesize ──▶ verify ──▶ done
                                 │                          │
      coverage thin ─────────────┘                          └─▶ one rewrite
                                 │
                    propose_expansion ──▶ human_review  ◀── interrupt()
                                              │
                              approve ────────┴──────── reject
                                 │                        │
                              ingest ──▶ retrieve_graph   └─▶ synthesize
```

### Why three agents, and not six

A component earns its own service only when at least two of these hold:

1. it owns credentials or a resource nobody else has;
2. it fails and scales differently from the rest;
3. it could plausibly be replaced by somebody else's agent;
4. its tools and prompt would otherwise pollute a single shared context.

| Agent | Why it qualifies |
|---|---|
| `graph-analyst` | Only holder of the Neo4j credentials and the only writer (1, 3, 4) |
| `literature-scout` | Owns arXiv and Semantic Scholar with their rate limits and timeouts, and degrades on its own (1, 2, 3) |
| `critic` | Must not see the author's reasoning; a process boundary makes that structural (3, 4) |

Deliberately **not** agents: `plan`, `assess_coverage`, `synthesize` and routing are ordinary graph
nodes. An `embedding-agent` or a `summarizer-agent` would be a single function call wrapped in a
container and an HTTP protocol.

### Knowledge graph

| Node | Key | Notable properties |
|---|---|---|
| `Paper` | `arxiv_id` | `title`, `abstract`, `published`, `citation_count`, `embedding` |
| `Author` | `author_key` | `name` |
| `Method` | `name` | `aliases`, `paper_count` |
| `Category` | `code` | arXiv category |

Edges: `CITES`, `AUTHORED`, `IN_CATEGORY`, `USES`, `INTRODUCES`, and `EXTENDS` derived from the
others.

Two decisions worth naming. The vector index carries **filterable properties**, so a year filter runs
inside the HNSW traversal rather than discarding rows after top-k – asking for five papers since 2025
cannot come back empty. And `citation_count` is recomputed as in-corpus in-degree, so node size on
the canvas reflects the graph on screen rather than a global number.

### Project layout

```
app/
  agents/     state, nodes, routing, graph wiring, A2A client
  graph/      driver, schema.cypher, Cypher primitives
  llm/        provider-agnostic chat and embedding factories
  mcp/        MCP server, repository seam, read-only guard
  routes/     research and graph endpoints
services/     three A2A agents: card, executor, server
scripts/      build_dump, extract_methods, embed_dump, load_dump
data/graph/   the committed corpus: papers, edges, methods, embeddings
static/       UI: vanilla JS, canvas renderer, vendored d3
```

---

## 📡 API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/research` | Ask a question. Returns an answer, or an approval request. |
| `POST` | `/research/{id}/resume` | Approve or reject a proposal and continue the run. |
| `GET` | `/research/{id}` | State of a thread, so a reloaded page finds its pending card. |
| `GET` | `/graph/stats` | Corpus counts. |
| `GET` | `/graph/neighborhood/{arxiv_id}` | Citation neighbourhood as nodes and edges. |
| `GET` | `/graph/path?from_id=&to_id=` | Shortest citation path between two papers. |
| `GET` | `/graph/compare?method_a=&method_b=` | Papers using both methods, and only one. |
| `GET` | `/health` | Aggregates the availability of all three agents. |

```bash
curl -s localhost:8070/research \
  -H 'Content-Type: application/json' \
  -d '{"question": "What are the main follow-ups to FlashAttention that target long-context inference?"}'
```

```json
{
  "status": "completed",
  "answer": "The main follow-ups … Big Bird proposes a sparse attention mechanism [2] …",
  "coverage": 1.0,
  "subgraph": { "nodes": [ … 30 … ], "edges": [ … 143 … ] },
  "critique": { "unsupported_count": 1 },
  "trace": [ … ]
}
```

### Using the graph from an MCP client

The tools are not private to this project. Point any MCP client at
`http://localhost:8931/mcp` and it can query the graph directly:

```json
{ "mcpServers": { "citegraph": { "url": "http://localhost:8931/mcp" } } }
```

Available: `search_papers`, `get_paper`, `citation_neighborhood`, `shortest_citation_path`,
`compare_methods`, `run_cypher`.

---

## ⚙️ Configuration

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | `openai`, `anthropic` or `google` | `openai` |
| `LLM_MODEL` | Blank uses the provider default | – |
| `EMBEDDING_MODEL` | Must match `data/graph/manifest.json` | – |
| `CRITIC_MODEL` | A different model keeps the critic independent | `LLM_MODEL` |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Graph connection | `bolt://localhost:7687` |
| `NEO4J_READONLY_USER` | Account used by the MCP server | reuses `NEO4J_USER` |
| `COVERAGE_THRESHOLD` | Below this the scout proposes more papers | `0.7` |
| `MAX_INGEST_ROUNDS` | Approval rounds before answering regardless | `2` |
| `CHECKPOINT_BACKEND` | `memory` or `sqlite` | `memory` |

> Comments in `.env.example` sit on their own line on purpose. `python-dotenv` does not strip an
> inline comment following an empty value, so `LLM_MODEL=  # blank means default` parses as the
> comment text and every request fails with `invalid model ID`.

### Rebuilding the corpus

Committed data means this is optional. Collection and embedding are separate stages so vectors can be
regenerated with another provider without crawling arXiv again.

```bash
python scripts/build_dump.py       # arXiv + Semantic Scholar, no LLM key
python scripts/extract_methods.py  # needs a key, cached on disk
python scripts/embed_dump.py       # needs a key, repeatable per provider
python scripts/load_dump.py        # into Neo4j, no key
```

`build_dump.py` aborts if the resulting graph has a mean degree below 4 or a largest component under
70%. A sparse citation graph makes every multi-hop question unanswerable, and finding that out later
is far more expensive.

---

## 🧪 Testing

```bash
pytest                    # 162 tests, no API key and no database required
pytest -m integration     # against a live Neo4j
ruff check .
```

The suite runs entirely offline. Agents are driven with a recording event queue, the A2A client with
a mock transport, and MCP tools against an in-memory fake graph.

Worth singling out: `test_cypher_guard.py` enumerates the bypasses a plain keyword scan misses –
comments swallowing a newline, forbidden words hidden in string literals, statement chaining, and
unicode blanks standing in for spaces. `test_dump_manifest.py` checks the committed corpus for
dangling edges, duplicate ids and vectors that no longer line up with their papers.

---

## Limitations

Stated plainly, because knowing what a system does not do is part of knowing what it does.

- **Abstracts only, no full text.** One vector per paper. Chunking PDFs would multiply cost and
  complexity for a marginal gain at this scale.
- **No claim extraction.** Pulling stance-bearing claims out of abstracts produces confident errors
  that cannot be checked across 800 papers. A convincingly wrong graph is worse than a smaller one.
- **No `SIMILAR_TO` edges.** Precomputed nearest-neighbour edges would blur the very distinction the
  project is about.
- **The corpus is deliberately narrow** – three dense clusters around efficient attention, retrieval
  augmentation and parameter-efficient tuning. Questions outside them reach the approval gate, which
  is the intended behaviour rather than a failure.
- **Method extraction is LLM-derived** and filtered to names mentioned by at least two papers. It is
  an annotation, not ground truth.

---

## 📬 Contact

<div align="center">

**Serhiy Dzen** – AI Software Engineer

[![Email](https://img.shields.io/badge/Email-sergiyclas@gmail.com-d14836?logo=gmail&logoColor=white)](mailto:sergiyclas@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-sergiyclas-0a66c2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sergiyclas/)
[![GitHub](https://img.shields.io/badge/GitHub-sergiyclas-181717?logo=github&logoColor=white)](https://github.com/sergiyclas)

</div>

---

<div align="center">

Built to explore A2A and MCP coordination patterns over a public citation graph.

Paper metadata from [arXiv](https://arxiv.org) (CC0) · citation edges from
[Semantic Scholar](https://www.semanticscholar.org) (ODC-BY) · see
[SOURCES.md](data/graph/SOURCES.md)

MIT licensed

</div>

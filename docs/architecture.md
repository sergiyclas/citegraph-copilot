# Architecture notes

Decisions that are not obvious from the code, and the reasoning behind them.

---

## ADR 1: A hand-written StateGraph, not `langgraph-supervisor`

**Decision.** Build the orchestration graph directly with `StateGraph`.

**Why.** The topology is not a supervisor loop. It has a sufficiency gate that can send the run back
for more evidence, an `interrupt()` that waits on a person, and a cycle from ingest back into
retrieval. Expressing that through a supervisor helper would mean fighting its assumptions.

`langgraph-supervisor` is also still on 0.0.x and has not moved since late 2025. Taking a
pre-release dependency for the centrepiece of the project is a poor trade when the alternative is
forty lines of explicit wiring that anyone can read.

`create_agent` from `langchain.agents` *is* used, but only inside the A2A services, where a tool loop
is genuinely what is wanted.

---

## ADR 2: The A2A / MCP boundary

**Decision.**

> **A2A is agent-to-agent: task level.** Stateful, long-running, with a lifecycle and an
> `input-required` state.
> **MCP is agent-to-tool: call level.** Stateless, synchronous, described by a JSON schema.

**What follows from it.** `ingest_papers` is an A2A skill and not an MCP tool. Mutating the shared
graph is a task with a lifecycle and a human approval step, and the tool protocol has no way to
represent one. Conversely `citation_neighborhood` is a tool: one call, one answer, no state.

**Why MCP at all**, rather than plain function calls: the tools have three independent consumers –
the graph analyst across the network, the API drawing the subgraph, and any external MCP client
attaching to the same endpoint with no extra code here. Building a bespoke HTTP tool API with
hand-rolled schemas and discovery would be reinventing the protocol, worse.

---

## ADR 3: Coverage is arithmetic, gated by relevance

**Decision.** Score retrieval sufficiency with a formula, never with a model. Multiply the structural
score by a relevance term derived from embedding similarity.

**Why not a model.** Asking a model whether it has enough evidence invites it to say yes. This
decision gates real spending and a mutation of shared state.

**Why relevance had to be added.** The first version scored structure only – volume, connectivity, and
how far the traversal reached past its seeds. A live run exposed the flaw: questions the corpus knows
nothing about scored a confident **1.00**, because a vector search always returns *k* rows and their
neighbourhood is just as dense as any other. Unrelated questions would never have reached the
approval gate, leaving half the design unreachable.

**The bounds are measured, not guessed.** Sampled against this corpus with `text-embedding-3-small`:

| Question | Best cosine | |
|---|---|---|
| retrieval augmented generation | 0.87 | on topic |
| LoRA parameter efficient fine-tuning | 0.83 | on topic |
| FlashAttention long-context inference | 0.76 | on topic |
| quantum error correction surface codes | 0.71 | off topic |
| protein folding cryo-EM diffusion | 0.65 | off topic |
| medieval french poetry manuscripts | 0.62 | off topic |
| how to bake sourdough bread | 0.58 | off topic |

The bands nearly touch, so the raw score is stretched across `[0.66, 0.80]` rather than used
directly. Re-measure after changing the embedding model.

---

## ADR 4: Embeddings as `LIST<FLOAT>`, not the native vector type

**Decision.** Store embeddings as a list of floats.

**Why.** Neo4j's native `VECTOR` type requires the block store format, which Community edition does
not ship:

```
No supported database format 'block'. Available formats are: 'standard', 'aligned'.
```

The vector index behaves identically either way, so this costs nothing but had to be discovered
against a real server.

Related findings from the same exercise: the `SEARCH` clause works and is preferred over the
deprecated `db.index.vector.queryNodes`, and filterable properties on a vector index deliver genuine
pre-filtering – a year filter runs inside the HNSW traversal rather than discarding rows after top-k.

---

## ADR 5: Collection and embedding are separate scripts

**Decision.** `build_dump.py` crawls; `embed_dump.py` vectorises.

**Why.** Crawling is slow, rate-limited and occasionally fails halfway. Embedding is fast, cheap and
repeatable. Splitting them means vectors can be regenerated with a different provider without
touching arXiv or Semantic Scholar again – which matters when the key that built the corpus is
temporary.

`load_dump.py` refuses to start when the configured embedding model differs from the one in the
manifest. Searching a vector space built by a different model returns plausible nonsense rather than
an error, so the mismatch is caught at startup with the exact command to fix it.

---

## ADR 6: One Dockerfile for every service

**Decision.** A single image; compose picks the entrypoint per container.

**Trade-off, accepted knowingly.** `literature-scout` carries a Neo4j driver it never uses. At this
scale, splitting requirements per service is premature: one image is built once and cached, against
four nearly identical files that drift apart.

---

## Sources of truth

| Data | Source | Licence | What is taken |
|---|---|---|---|
| Titles, abstracts, dates, authors | arXiv API | CC0 | Full metadata, safe to commit |
| Citation edges | Semantic Scholar | ODC-BY | Identifier pairs only, no text |
| Methods | Derived | – | LLM annotation of CC0 abstracts |

Seed papers are listed by **title** in `scripts/seeds.py` and resolved to identifiers at build time.
Hard-coded ids rot silently; a title that stops resolving fails loudly.

Resolution goes through arXiv rather than Semantic Scholar's search endpoint, which rate-limits far
more aggressively than its other endpoints and rejects even a slow unauthenticated crawl.

---

## Selector contract for demo capture

Recording scripts depend on these. Renaming one breaks the capture, so change them together.

| Selector | Purpose |
|---|---|
| `#prompt`, `#send` | Question input and submit |
| `.chip` | Preset example questions |
| `#graph-canvas` | The citation graph canvas |
| `#trace`, `.tab[data-tab=trace]` | Trace list and its tab |
| `#hitl-card` | The approval card |
| `#approve-ingest`, `#reject-ingest` | Approval decisions |
| `.proposal-item input[type=checkbox]` | Per-paper approval |
| `.citation-chip` | Inline citation, clickable |
| `.critic-flag` | A sentence the critic could not support |
| `.answer-meta` | Paper count, coverage, flagged claims |

Capture at a **1280×900 viewport**. Full-page screenshots are not used: long pages produce unreadable
strips rather than something a reader can take in.

---

## Operational notes

- **Neo4j takes 60–90 seconds** to become healthy on a first run. The compose healthcheck allows for
  it with `start_period: 60s`; shortening that makes the whole stack look broken at startup.
- **`graph-loader` is a one-shot service** and everything downstream waits on
  `service_completed_successfully`. Without it the first question after `docker compose up` hits an
  empty graph.
- **The async checkpointer is required.** The API drives the graph through `ainvoke`, so both the
  saver (`AsyncSqliteSaver`) and state reads (`aget_state`) must be the async variants; the
  synchronous ones raise from the event loop thread.
- **A2A requests need the `A2A-Version` header.** A request without it is interpreted as protocol 0.3
  and refused by a 1.0 handler.

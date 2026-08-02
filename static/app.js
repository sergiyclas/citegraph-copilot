/* UI for the research runs.
 *
 * Two things here are deliberate rather than decorative. Inline citations are
 * wired both ways to the canvas, so it is visible that the answer was assembled
 * by traversal rather than by top-k. And the approval card is a real pause in a
 * server-side thread: reloading the page finds it again, because the state lives
 * in the checkpointer rather than in this script.
 */

const conversation = document.getElementById("conversation");
const emptyState = document.getElementById("empty-state");
const form = document.getElementById("chat-form");
const promptInput = document.getElementById("prompt");
const sendButton = document.getElementById("send");
const clearButton = document.getElementById("clear");
const traceList = document.getElementById("trace");
const corpusSummary = document.getElementById("corpus-summary");
const graphPlaceholder = document.getElementById("graph-placeholder");

let currentThread = null;
let currentEvidence = [];

/* ---------- helpers ---------- */

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function scrollDown() {
  conversation.scrollTop = conversation.scrollHeight;
}

function hideEmptyState() {
  if (emptyState) emptyState.style.display = "none";
}

function showTyping() {
  const wrap = el("div", "msg bot");
  const typing = el("div", "typing");
  typing.append(el("span"), el("span"), el("span"));
  wrap.append(typing);
  conversation.append(wrap);
  scrollDown();
  return wrap;
}

function showError(message) {
  conversation.append(el("div", "error", message));
  scrollDown();
}

/* ---------- rendering ---------- */

function addUserMessage(text) {
  const wrap = el("div", "msg user");
  wrap.append(el("div", "bubble", text));
  conversation.append(wrap);
  scrollDown();
}

function renderTrace(trace) {
  traceList.innerHTML = "";
  (trace || []).forEach((event) => {
    const item = el("li");
    if (event.error) item.classList.add("is-error");
    item.append(el("div", "trace-step", event.step));
    item.append(el("div", "trace-detail", event.detail));

    const extra = Object.entries(event)
      .filter(([key]) => !["step", "detail", "error"].includes(key))
      .filter(([, value]) => value !== null && value !== undefined && value !== "");

    if (extra.length) {
      const row = el("div", "trace-extra");
      extra.forEach(([key, value]) => {
        row.append(el("em", null, `${key} ${Array.isArray(value) ? value.join(", ") : value}`));
      });
      item.append(row);
    }
    traceList.append(item);
  });
}

/* Turn [1] into a chip bound to the paper it refers to, and mark any sentence
 * the critic could not support. Built with text nodes rather than innerHTML so
 * a paper title can never inject markup. */
function renderAnswer(text, evidence, critique) {
  const bubble = el("div", "bubble");
  const unsupported = new Set((critique && critique.unsupported) || []);

  const sentences = text.split(/(?<=[.!?])\s+/);
  sentences.forEach((sentence, index) => {
    const holder = unsupported.has(sentence.trim())
      ? el("span", "critic-flag")
      : document.createDocumentFragment();

    if (holder.title !== undefined) {
      holder.title = "Not supported by the retrieved evidence";
    }

    sentence.split(/(\[\d+\])/).forEach((piece) => {
      const match = piece.match(/^\[(\d+)\]$/);
      if (!match) {
        holder.append(document.createTextNode(piece));
        return;
      }
      const paper = evidence[Number(match[1]) - 1];
      const chip = el("span", "citation-chip", piece);
      if (paper) {
        chip.title = paper.title || "";
        chip.dataset.arxivId = paper.arxiv_id;
        chip.addEventListener("click", () => {
          document
            .querySelectorAll(".citation-chip.is-active")
            .forEach((c) => c.classList.remove("is-active"));
          chip.classList.add("is-active");
          GraphView.highlight(paper.arxiv_id);
          switchTab("graph");
        });
      }
      holder.append(chip);
    });

    bubble.append(holder);
    if (index < sentences.length - 1) bubble.append(document.createTextNode(" "));
  });

  return bubble;
}

function renderAnswerBlock(payload) {
  const wrap = el("div", "msg bot");
  wrap.append(renderAnswer(payload.answer || "", payload.evidence || [], payload.critique));

  const meta = el("div", "answer-meta");
  meta.append(el("span", null, `${(payload.evidence || []).length} papers`));
  meta.append(el("span", null, `coverage ${Number(payload.coverage || 0).toFixed(2)}`));

  const unsupportedCount = (payload.critique && payload.critique.unsupported_count) || 0;
  if (unsupportedCount) {
    const flag = el("span", "is-warn", `${unsupportedCount} flagged by the critic`);
    flag.title = "Sentences the critic could not tie to the retrieved evidence";
    meta.append(flag);
  }
  wrap.append(meta);

  conversation.append(wrap);
  scrollDown();
}

/* The approval gate. Everything below sits in a suspended server-side thread
 * until one of these buttons is pressed. */
function renderApprovalCard(pending, threadId) {
  const card = el("div", "hitl-card");
  card.id = "hitl-card";

  const head = el("div", "hitl-head");
  head.append(el("span", "hitl-badge", "your call"));
  head.append(el("h3", null, `Ingest ${pending.papers.length} more papers?`));
  card.append(head);

  card.append(
    el(
      "p",
      "hitl-sub",
      `Coverage came out at ${Number(pending.coverage || 0).toFixed(2)}, so the answer would be thin. ` +
        `These papers cite, or are cited by, what the graph already holds. Approving adds them for ` +
        `every later question and costs roughly ${pending.estimated_tokens.toLocaleString()} tokens.`
    )
  );

  const list = el("ul", "proposal-list");
  pending.papers.forEach((paper) => {
    const item = el("li", "proposal-item");

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = true;
    checkbox.value = paper.arxiv_id;

    const body = el("div");
    body.append(el("div", "proposal-title", paper.title || paper.arxiv_id));

    const meta = el("div", "proposal-meta");
    meta.append(document.createTextNode(`${paper.arxiv_id} · ${paper.year || "?"} · `));
    meta.append(el("span", "proposal-rel", `relevance ${paper.relevance}`));
    meta.append(
      document.createTextNode(
        ` · linked to ${paper.cited_by_seed} paper${paper.cited_by_seed === 1 ? "" : "s"} already here`
      )
    );
    body.append(meta);

    item.append(checkbox, body);
    list.append(item);
  });
  card.append(list);

  const actions = el("div", "hitl-actions");
  const approve = el("button", "primary", "Approve and ingest");
  approve.id = "approve-ingest";
  const reject = el("button", "secondary", "Answer without them");
  reject.id = "reject-ingest";
  actions.append(approve, reject);
  card.append(actions);

  conversation.append(card);
  scrollDown();

  const finish = async (decision) => {
    approve.disabled = true;
    reject.disabled = true;
    const approvedIds = Array.from(
      card.querySelectorAll(".proposal-item input[type=checkbox]:checked")
    ).map((input) => input.value);

    const typing = showTyping();
    try {
      const response = await fetch(`/research/${threadId}/resume`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, approved_ids: approvedIds }),
      });
      const payload = await response.json();
      typing.remove();
      if (!response.ok) throw new Error(payload.detail || "Could not resume the run.");

      if (decision === "approve") GraphView.markIngested(approvedIds);
      handleResult(payload);
    } catch (error) {
      typing.remove();
      showError(error.message);
    }
  };

  approve.addEventListener("click", () => finish("approve"));
  reject.addEventListener("click", () => finish("reject"));
}

function handleResult(payload) {
  currentThread = payload.thread_id;
  renderTrace(payload.trace);

  const subgraph = payload.subgraph || { nodes: [], edges: [] };
  if (subgraph.nodes && subgraph.nodes.length) {
    graphPlaceholder.classList.add("is-hidden");
    GraphView.render(subgraph);
  }

  if (payload.status === "input_required") {
    renderApprovalCard(payload.pending, payload.thread_id);
    return;
  }

  currentEvidence = payload.evidence || [];
  renderAnswerBlock(payload);
}

/* ---------- interaction ---------- */

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.classList.toggle("is-active", tab.dataset.tab === name);
  });
  document.getElementById("graph-panel").classList.toggle("is-active", name === "graph");
  document.getElementById("trace-panel").classList.toggle("is-active", name === "trace");
  if (name === "graph") GraphView.resize();
}

async function ask(question) {
  if (!question.trim()) return;

  hideEmptyState();
  addUserMessage(question);
  promptInput.value = "";
  sendButton.disabled = true;

  const typing = showTyping();
  try {
    const response = await fetch("/research", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const payload = await response.json();
    typing.remove();
    if (!response.ok) throw new Error(payload.detail || "The research run failed.");
    handleResult(payload);
  } catch (error) {
    typing.remove();
    showError(error.message);
  } finally {
    sendButton.disabled = false;
    promptInput.focus();
  }
}

async function loadCorpusSummary() {
  try {
    const stats = await (await fetch("/graph/stats")).json();
    corpusSummary.textContent =
      `Ask about ${stats.papers.toLocaleString()} arXiv papers · ` +
      `${stats.citations.toLocaleString()} citations · ${stats.methods} methods`;
  } catch {
    corpusSummary.textContent = "Graph unavailable";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(promptInput.value);
});

document.addEventListener("click", (event) => {
  if (event.target.classList.contains("chip")) ask(event.target.textContent.trim());
  if (event.target.classList.contains("tab")) switchTab(event.target.dataset.tab);
});

clearButton.addEventListener("click", () => {
  conversation.innerHTML = "";
  if (emptyState) {
    conversation.append(emptyState);
    emptyState.style.display = "";
  }
  traceList.innerHTML = "";
  graphPlaceholder.classList.remove("is-hidden");
  GraphView.clear();
  currentThread = null;
  currentEvidence = [];
  promptInput.focus();
});

GraphView.init(document.getElementById("graph-canvas"), {
  onNodeClick: (node) => {
    const index = currentEvidence.findIndex((e) => e.arxiv_id === node.arxiv_id);
    if (index === -1) return;
    const chip = document.querySelector(`.citation-chip[data-arxiv-id="${node.arxiv_id}"]`);
    if (chip) {
      document
        .querySelectorAll(".citation-chip.is-active")
        .forEach((c) => c.classList.remove("is-active"));
      chip.classList.add("is-active");
      chip.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  },
});

loadCorpusSummary();
promptInput.focus();

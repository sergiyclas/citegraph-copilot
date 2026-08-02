/* Force-directed citation graph on a canvas.
 *
 * Canvas rather than SVG because the explore view holds hundreds of nodes and
 * SVG stops being interactive well before that.
 *
 * What makes this read as a citation graph rather than a generic network:
 * arrows on every edge, radius scaled by how often a paper is cited inside this
 * corpus, seeds ringed, and labels only where they will not collide. The
 * simulation cools within a few seconds so a recording does not show it
 * jittering forever.
 */

const GraphView = (() => {
  const COLOURS = {
    seed: "#7cb0f5",
    paper: "#4a627f",
    fresh: "#6ecf9a",
    edge: "rgba(126, 148, 180, 0.22)",
    edgeHot: "rgba(124, 176, 245, 0.9)",
    label: "#c3cad9",
    labelDim: "rgba(168, 176, 192, 0.42)",
    tooltipBg: "rgba(18, 21, 29, 0.97)",
    tooltipBorder: "rgba(35, 41, 54, 1)",
  };

  let canvas, ctx, simulation;
  let nodes = [];
  let links = [];
  let highlighted = null;
  let hovered = null;
  let onNodeClick = () => {};
  let dpr = window.devicePixelRatio || 1;

  function radius(node) {
    // log, not linear: one paper with 200 citations would otherwise flatten
    // everything else into identical dots.
    return 4 + Math.sqrt(Math.log1p(node.citation_count || 0)) * 3.4;
  }

  function colourOf(node) {
    if (node.ingested) return COLOURS.fresh;
    if (node.is_seed) return COLOURS.seed;
    return COLOURS.paper;
  }

  function resize() {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    dpr = window.devicePixelRatio || 1;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (simulation) {
      simulation.force("center", d3.forceCenter(rect.width / 2, rect.height / 2));
      simulation.alpha(0.3).restart();
    }
  }

  function init(canvasEl, handlers = {}) {
    canvas = canvasEl;
    ctx = canvas.getContext("2d");
    onNodeClick = handlers.onNodeClick || (() => {});

    window.addEventListener("resize", resize);
    canvas.addEventListener("mousemove", handleMove);
    canvas.addEventListener("click", handleClick);
    canvas.addEventListener("mouseleave", () => { hovered = null; draw(); });
    resize();
  }

  function nodeAt(x, y) {
    for (let i = nodes.length - 1; i >= 0; i--) {
      const node = nodes[i];
      const dx = x - node.x;
      const dy = y - node.y;
      if (dx * dx + dy * dy <= Math.pow(radius(node) + 4, 2)) return node;
    }
    return null;
  }

  function handleMove(event) {
    const rect = canvas.getBoundingClientRect();
    hovered = nodeAt(event.clientX - rect.left, event.clientY - rect.top);
    canvas.style.cursor = hovered ? "pointer" : "default";
    draw();
  }

  function handleClick(event) {
    const rect = canvas.getBoundingClientRect();
    const node = nodeAt(event.clientX - rect.left, event.clientY - rect.top);
    if (node) {
      highlighted = node.arxiv_id;
      onNodeClick(node);
      draw();
    }
  }

  /* Keeps nodes inside the visible panel. Without it a strong repulsion pushes
   * the outermost papers past the edge, where they are silently invisible. */
  function boundingForce(rect, spread) {
    return () => {
      const cx = rect.width / 2;
      const cy = rect.height / 2;
      nodes.forEach((node) => {
        const pad = radius(node) + 26;
        node.x = Math.max(pad, Math.min(rect.width - pad, node.x));
        node.y = Math.max(pad, Math.min(rect.height - pad, node.y));
        const dx = node.x - cx;
        const dy = node.y - cy;
        const distance = Math.hypot(dx, dy);
        if (distance > spread) {
          node.x = cx + (dx / distance) * spread;
          node.y = cy + (dy / distance) * spread;
        }
      });
    };
  }

  function render(subgraph) {
    const rect = canvas.getBoundingClientRect();
    const incoming = subgraph.nodes || [];
    const previous = new Map(nodes.map((n) => [n.arxiv_id, n]));

    nodes = incoming.map((node) => {
      const existing = previous.get(node.arxiv_id);
      // Reuse positions so an ingest round nudges the layout instead of
      // reshuffling it, which would make the graph look like it reset.
      return Object.assign({}, node, {
        x: existing ? existing.x : rect.width / 2 + (Math.random() - 0.5) * 120,
        y: existing ? existing.y : rect.height / 2 + (Math.random() - 0.5) * 120,
        vx: existing ? existing.vx : 0,
        vy: existing ? existing.vy : 0,
        ingested: existing ? node.ingested : Boolean(node.ingested),
      });
    });

    const byId = new Map(nodes.map((n) => [n.arxiv_id, n]));
    links = (subgraph.edges || [])
      .filter((e) => byId.has(e.source) && byId.has(e.target))
      .map((e) => ({ source: byId.get(e.source), target: byId.get(e.target) }));

    if (simulation) simulation.stop();

    // Spacing is tuned for legibility rather than compactness: a citation
    // neighbourhood is dense, and at default strengths thirty nodes collapse into
    // a ball with unreadable overlapping labels.
    const spread = Math.min(rect.width, rect.height) / 2 - 40;
    simulation = d3
      .forceSimulation(nodes)
      .force("link", d3.forceLink(links).distance(110).strength(0.25))
      .force("charge", d3.forceManyBody().strength(-620).distanceMax(420))
      .force("center", d3.forceCenter(rect.width / 2, rect.height / 2))
      .force("collide", d3.forceCollide().radius((d) => radius(d) + 26).strength(0.9))
      // Keep the layout inside the panel instead of drifting off-canvas.
      .force("x", d3.forceX(rect.width / 2).strength(0.05))
      .force("y", d3.forceY(rect.height / 2).strength(0.07))
      .force("bound", boundingForce(rect, spread))
      // Settles in roughly three seconds, then stops.
      .alphaDecay(0.03)
      .on("tick", draw);

    draw();
  }

  function markIngested(arxivIds) {
    const fresh = new Set(arxivIds || []);
    nodes.forEach((node) => {
      if (fresh.has(node.arxiv_id)) node.ingested = true;
    });
    draw();
  }

  function highlight(arxivId) {
    highlighted = arxivId;
    draw();
    const node = nodes.find((n) => n.arxiv_id === arxivId);
    if (node && simulation) simulation.alpha(0.12).restart();
  }

  function clear() {
    if (simulation) simulation.stop();
    nodes = [];
    links = [];
    highlighted = null;
    if (ctx && canvas) {
      const rect = canvas.getBoundingClientRect();
      ctx.clearRect(0, 0, rect.width, rect.height);
    }
  }

  function drawArrow(from, to, hot) {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const distance = Math.hypot(dx, dy) || 1;
    const ux = dx / distance;
    const uy = dy / distance;

    const startX = from.x + ux * radius(from);
    const startY = from.y + uy * radius(from);
    const endX = to.x - ux * (radius(to) + 5);
    const endY = to.y - uy * (radius(to) + 5);

    ctx.strokeStyle = hot ? COLOURS.edgeHot : COLOURS.edge;
    ctx.lineWidth = hot ? 1.7 : 1;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(endX, endY);
    ctx.stroke();

    // Direction is the whole point: without arrowheads this is a network
    // diagram, not a record of who cited whom.
    const head = hot ? 7 : 5.5;
    const angle = Math.atan2(dy, dx);
    ctx.fillStyle = hot ? COLOURS.edgeHot : COLOURS.edge;
    ctx.beginPath();
    ctx.moveTo(endX, endY);
    ctx.lineTo(endX - head * Math.cos(angle - 0.4), endY - head * Math.sin(angle - 0.4));
    ctx.lineTo(endX - head * Math.cos(angle + 0.4), endY - head * Math.sin(angle + 0.4));
    ctx.closePath();
    ctx.fill();
  }

  function shortTitle(title) {
    if (!title) return "";
    const head = title.split(":")[0];
    return head.length > 26 ? `${head.slice(0, 25)}…` : head;
  }

  function degreeOf(node) {
    return links.reduce(
      (count, link) => count + (link.source === node || link.target === node ? 1 : 0),
      0
    );
  }

  function draw() {
    if (!ctx || !canvas) return;
    const rect = canvas.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);

    const active = hovered || nodes.find((n) => n.arxiv_id === highlighted) || null;
    const connected = new Set();
    if (active) {
      links.forEach((link) => {
        if (link.source === active) connected.add(link.target.arxiv_id);
        if (link.target === active) connected.add(link.source.arxiv_id);
      });
    }

    links.forEach((link) => {
      const hot = active && (link.source === active || link.target === active);
      drawArrow(link.source, link.target, hot);
    });

    nodes.forEach((node) => {
      const r = radius(node);
      const dim = active && node !== active && !connected.has(node.arxiv_id);

      ctx.globalAlpha = dim ? 0.32 : 1;
      ctx.fillStyle = colourOf(node);
      ctx.beginPath();
      ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
      ctx.fill();

      if (node.is_seed) {
        ctx.strokeStyle = COLOURS.seed;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(node.x, node.y, r + 3.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (node.arxiv_id === highlighted) {
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(node.x, node.y, r + 6, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.globalAlpha = 1;
    });

    // Labels last so they sit above the edges, and only where they will not
    // collide: an unreadable pile of overlapping titles is worse than none.
    ctx.font = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";
    ctx.textAlign = "center";

    const placed = [];
    const candidates = nodes
      .filter((node) => node === active || node.is_seed || degreeOf(node) >= 4)
      .sort((a, b) => (b === active) - (a === active) || (b.is_seed - a.is_seed));

    candidates.forEach((node) => {
      const text = shortTitle(node.title);
      const width = ctx.measureText(text).width;
      const x = node.x;
      const y = node.y + radius(node) + 13;
      const box = { x1: x - width / 2, x2: x + width / 2, y1: y - 9, y2: y + 4 };

      const overlaps = placed.some(
        (other) => box.x1 < other.x2 && box.x2 > other.x1 && box.y1 < other.y2 && box.y2 > other.y1
      );
      if (overlaps && node !== active) return;

      placed.push(box);
      ctx.fillStyle = node === active || node.is_seed ? COLOURS.label : COLOURS.labelDim;
      ctx.fillText(text, x, y);
    });

    if (active) {
      drawTooltip(active, rect);
    }
  }

  function drawTooltip(node, rect) {
    const lines = [
      node.title || node.arxiv_id,
      `${node.arxiv_id} · ${node.year || "?"} · cited ${node.citation_count || 0}× here`,
    ];
    if (node.methods && node.methods.length) {
      lines.push(node.methods.slice(0, 3).join(", "));
    }

    ctx.font = "11.5px system-ui, -apple-system, 'Segoe UI', sans-serif";
    const width = Math.min(320, Math.max(...lines.map((l) => ctx.measureText(l).width)) + 20);
    const height = lines.length * 16 + 12;

    let x = node.x + 14;
    let y = node.y - height - 10;
    if (x + width > rect.width) x = rect.width - width - 8;
    if (y < 4) y = node.y + 18;

    ctx.fillStyle = COLOURS.tooltipBg;
    ctx.strokeStyle = COLOURS.tooltipBorder;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, width, height, 8);
    ctx.fill();
    ctx.stroke();

    ctx.textAlign = "left";
    lines.forEach((line, index) => {
      ctx.fillStyle = index === 0 ? "#e8eaf0" : "#8b93a5";
      const text = line.length > 46 ? `${line.slice(0, 45)}…` : line;
      ctx.fillText(text, x + 10, y + 20 + index * 16);
    });
    ctx.textAlign = "center";
  }

  return { init, render, highlight, markIngested, clear, resize };
})();

const sources = ["tourist", "history", "news"];

document.querySelectorAll(".acorn-graph, .acorn-filter-plot").forEach((plot) => {
  let seed = 73;
  const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0);
  const { points, project } = plot.vectorSpace;
  const sourceByIndex = points.map(() => sources[random() % sources.length]);
  // Use the graph builder's seeded insertion order. Most of its final top-five
  // candidates are not news, leaving just one match for the ACORN filter demo.
  const graphOrder = points.map((_, index) => index);
  let graphSeed = 42;
  const graphRandom = () => (graphSeed = (Math.imul(1664525, graphSeed) + 1013904223) >>> 0) / 2 ** 32;
  for (let i = graphOrder.length - 1; i > 0; i--) {
    const j = Math.floor(graphRandom() * (i + 1));
    [graphOrder[i], graphOrder[j]] = [graphOrder[j], graphOrder[i]];
  }
  for (const [graphIndex, source] of [
    [0, "history"], [5, "tourist"], [8, "history"], [10, "history"],
    [49, "history"], [85, "news"], [86, "history"], [98, "news"],
    [120, "tourist"], [136, "history"],
  ]) {
    sourceByIndex[graphOrder[graphIndex]] = source;
  }
  plot.acornSources = sourceByIndex;
  const sourceByPosition = new Map(points.map((point, index) => {
    const [x, y] = project(point);
    return [`${x},${y}`, sourceByIndex[index]];
  }));
  plot.querySelectorAll(".pca-cloud circle").forEach((node) => {
    node.dataset.source = sourceByPosition.get(`${node.getAttribute("cx")},${node.getAttribute("cy")}`);
  });
});

// A round-based sketch of filtered expansion on the same graph as slide 2.
// Unlike the Python demo's heap seed, the entry is only a routing node here.
function renderAcornReplay({
  start, maxSize, neighbors, scores, sourceFor, filterSource, passage,
  choices, scoreboard, add, edge, mark, html, stepAttrs, format,
}) {
  const seen = new Set([start]);
  const expanded = new Set();
  let beam = sourceFor(start) === filterSource ? [start] : [];
  const rank = (a, b) => scores[b] - scores[a] || a - b;

  function show(step, heading, paths, fresh, detail) {
    const attrs = stepAttrs(step, true);
    const layer = add(choices, "g", { class: "frontier-layer acorn-replay-layer", ...attrs });
    const bridges = new Set();
    for (const path of paths) {
      const [from, via, to] = path;
      edge(layer, from, via, { class: to === undefined ? "frontier-new-link" : "acorn-bridge-link" });
      if (to !== undefined) {
        edge(layer, via, to, { class: "frontier-new-link" });
        if (sourceFor(via) !== filterSource) bridges.add(via);
      }
    }
    for (const node of bridges) mark(layer, node, `frontier-waiting-node acorn-bridge acorn-source-${sourceFor(node)}`);
    if (step <= 1) mark(layer, start, "graph-current", passage(start), -9);
    for (const node of beam) {
      mark(layer, node, fresh.includes(node) ? "frontier-new-node acorn-news-node" : "frontier-waiting-node acorn-news-node");
    }

    const panel = html(scoreboard, "div", "graph-stage frontier-stage acorn-replay-stage");
    for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
    html(panel, "p", "graph-stage-heading", heading);
    html(panel, "p", "graph-score-label", `source:${filterSource} · ${beam.length} / ${maxSize} slots`);
    const queue = html(panel, "ol", "frontier-queue");
    for (const node of beam) {
      const row = html(queue, "li", fresh.includes(node) ? "frontier-added" : "");
      const label = html(row, "span", "acorn-beam-document");
      html(label, "b", "", passage(node));
      html(label, "span", "acorn-source-label acorn-source-news", "News article");
      html(row, "span", "frontier-position", fresh.includes(node) ? "New" : expanded.has(node) ? "Done" : "");
      html(row, "strong", "", format(node));
    }
    if (!beam.length) html(panel, "p", "graph-score-label", "No eligible candidates yet.");
    html(panel, "p", "graph-decision", detail);
    panel.dataset.event = `${heading}. ${detail} ${beam.length} of ${maxSize} beam slots filled.`;
  }

  show(0, "Start at Medulla", [], [], "The entry lets us navigate, but it is not a news result.");
  let heads = [start];
  for (let step = 1; heads.length; step++) {
    const found = new Map();
    function inspect(node, path) {
      if (seen.has(node)) return;
      seen.add(node);
      if (sourceFor(node) === filterSource) found.set(node, path);
    }
    for (const head of heads) {
      expanded.add(head);
      for (const via of neighbors[head]) {
        if (seen.has(via)) continue;
        inspect(via, [head, via]);
        for (const node of neighbors[via]) inspect(node, [head, via, node]);
      }
    }
    beam = [...beam, ...found.keys()].sort(rank).slice(0, maxSize);
    const fresh = beam.filter((node) => found.has(node));
    heads = beam.filter((node) => !expanded.has(node));
    const paths = fresh.map((node) => found.get(node));
    show(step, heads.length ? `Expand · round ${step}` : "Compare the same five slots", paths, fresh,
      heads.length ? "Keep matching neighbors; dashed links show the first leg of a two-hop route."
        : `Post-filtering found 1 match. This walk found ${beam.length} with the same beam limit.`);
  }
}

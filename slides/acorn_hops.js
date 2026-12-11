function renderAcornHops(plot, neighbors, position, edge, add) {
  const sources = plot.acornGraphSources;
  const positions = neighbors.map((_, node) => position(node));
  // Choose a legible example using only existing edges. The start has no
  // eligible direct neighbors, but one historical neighbor reaches two.
  let example;
  for (const [start, links] of neighbors.entries()) {
    if (sources[start] !== "news" || links.some((node) => sources[node] === "news")) continue;
    for (const bridge of links.filter((node) => sources[node] === "history")) {
      const matches = neighbors[bridge].filter((node) => node !== start && sources[node] === "news");
      for (const [i, first] of matches.entries()) {
        for (const second of matches.slice(i + 1)) {
          const nodes = [start, bridge, first, second];
          const distances = nodes.flatMap((node, j) => nodes.slice(j + 1).map((other) =>
            Math.hypot(...positions[node].map((value, axis) => value - positions[other][axis]))));
          const spacing = Math.min(...distances);
          if (!example || spacing > example.spacing) example = { nodes, spacing };
        }
      }
    }
  }
  if (!example) return;

  const [start, bridge, ...matches] = example.nodes;
  const paths = plot.querySelector(".acorn-hop-paths");
  const markers = plot.querySelector(".acorn-hop-markers");
  const reveal = (step) => ({ "data-step": step, "data-reveal": step, "data-unrevealed": "" });
  edge(paths, start, bridge, { class: "acorn-hop-link acorn-hop-first", ...reveal(1) });
  for (const node of matches) edge(paths, bridge, node, { class: "acorn-hop-link", ...reveal(2) });

  function circle(node, radius, className, attrs = {}) {
    const [cx, cy] = positions[node];
    add(markers, "circle", { cx, cy, r: radius, class: className, ...attrs });
  }
  circle(start, 7, "acorn-hop-news");
  circle(start, 11, "acorn-hop-ring");
  circle(bridge, 8, "acorn-hop-history", reveal(1));
  const [x, y] = positions[bridge];
  add(markers, "path", {
    class: "acorn-hop-cross", ...reveal(1),
    d: `M${x - 6} ${y - 6} l12 12 M${x + 6} ${y - 6} l-12 12`,
  });
  for (const node of matches) {
    circle(node, 7, "acorn-hop-news", reveal(2));
    circle(node, 11, "acorn-hop-ring", reveal(2));
  }
}

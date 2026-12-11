const sources = ["tourist", "history", "news"];

document.querySelectorAll(".acorn-graph, .acorn-filter-plot").forEach((plot) => {
  let seed = 73;
  const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0);
  const { points, project } = plot.vectorSpace;
  const sourceByIndex = points.map(() => sources[random() % sources.length]);
  // The first two nodes found from Thames are Seine and France. Keep them
  // outside the news filter so this example demonstrates an empty frontier.
  sourceByIndex[8] = "history";
  sourceByIndex[34] = "tourist";
  plot.acornSources = sourceByIndex;
  const sourceByPosition = new Map(points.map((point, index) => {
    const [x, y] = project(point);
    return [`${x},${y}`, sourceByIndex[index]];
  }));
  plot.querySelectorAll(".pca-cloud circle").forEach((node) => {
    node.dataset.source = sourceByPosition.get(`${node.getAttribute("cx")},${node.getAttribute("cy")}`);
  });
});

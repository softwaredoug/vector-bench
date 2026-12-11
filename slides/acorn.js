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

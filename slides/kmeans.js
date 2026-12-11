(() => {
  const plotFor = (slide) => document.querySelector(`#${slide} .kmeans-plot`);
  const { points, toWorld } = plotFor("vector-cloud").vectorSpace;
  const clusters = ["A", "B", "C"];
  const squaredDistance = (a, b) => a.reduce((sum, value, axis) => sum + (value - b[axis]) ** 2, 0);
  const nearest = (point, centers) => centers
    .map((center, cluster) => ({ cluster, distance: squaredDistance(point, center) }))
    .sort((a, b) => a.distance - b.distance);
  const assign = (centers) => points.map((point) => nearest(point, centers)[0].cluster);
  const meanByCluster = (centers, labels) => centers.map((center, cluster) => {
    const members = points.filter((_, row) => labels[row] === cluster);
    return members.length ? center.map((_, axis) =>
      members.reduce((sum, point) => sum + point[axis], 0) / members.length) : center;
  });

  // Fixed seeds make every replay show the same Lloyd iterations on the shared cloud.
  const seeds = [[-1.5, .55, .15], [-.35, -.4, -.35], [.95, .45, -.2]].map(toWorld);
  const firstLabels = assign(seeds);
  const firstMeans = meanByCluster(seeds, firstLabels);
  let centers = firstMeans;
  for (let i = 0; i < 100; i++) {
    const updated = meanByCluster(centers, assign(centers));
    if (centers.every((center, cluster) => squaredDistance(center, updated[cluster]) < 1e-12)) break;
    centers = updated;
  }
  const labels = assign(centers);
  const tone = (cluster) => `ivf-c${cluster}`;

  function frame(slide, step, until, draw) {
    const plot = plotFor(slide);
    const space = plot.vectorSpace;
    const layer = space.add(plot.querySelector(".kmeans-frames"), "g", {
      "data-reveal": step,
      "data-step": step,
      ...(until !== undefined ? { "data-until": until } : {}),
      ...(step ? { "data-unrevealed": "" } : {}),
    });
    draw(space, layer);
  }

  function drawCloud(space, layer, membership) {
    // Reuse the shared ellipsoid's projected points and back-to-front order.
    const cloud = [...layer.closest("svg").querySelector(".pca-cloud").children];
    const rowAt = new Map(points.map((point, row) => [space.project(point).join(","), row]));
    for (const original of cloud) {
      const row = rowAt.get(`${original.getAttribute("cx")},${original.getAttribute("cy")}`);
      const cluster = membership[row];
      space.add(layer, "circle", {
        class: `ivf-dot ${tone(cluster)}`,
        cx: original.getAttribute("cx"),
        cy: original.getAttribute("cy"),
        r: original.getAttribute("r"),
        opacity: original.getAttribute("opacity"),
      });
    }
  }

  function drawCenters(space, layer, positions, from) {
    positions.forEach((center, cluster) => {
      const [x, y] = space.project(center);
      if (from) {
        space.add(layer, "path", {
          class: `ivf-trail ${tone(cluster)}`,
          d: space.pathThrough([from[cluster], center]),
        });
      }
      const marker = space.add(layer, "g", {
        class: `ivf-centroid ${tone(cluster)}`,
        transform: `translate(${x} ${y})`,
      });
      space.add(marker, "rect", { x: -9, y: -9, width: 18, height: 18, rx: 3 });
      space.add(marker, "text", { y: 4, "text-anchor": "middle" }).textContent = clusters[cluster];
    });
  }

  frame("choose-centroids", 1, undefined, (space, layer) => drawCenters(space, layer, seeds));
  frame("assign-and-update", 0, undefined, (space, layer) => {
    drawCloud(space, layer, firstLabels);
  });
  frame("assign-and-update", 0, 1, (space, layer) => drawCenters(space, layer, seeds));
  frame("assign-and-update", 1, undefined, (space, layer) => drawCenters(space, layer, firstMeans, seeds));
  frame("repeat-until-stable", 0, undefined, (space, layer) => {
    drawCloud(space, layer, labels);
    drawCenters(space, layer, centers);
  });
})();

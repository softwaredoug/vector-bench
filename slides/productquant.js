const colors = ["#b65b40", "#34775d", "#92702f"];
const plots = [...document.querySelectorAll(".pq-plot")];
const points = plots[0].vectorSpace.points;
const byFirstCoordinate = points.map((point) => point[0]).sort((a, b) => a - b);
let centroids = [0.18, 0.5, 0.82].map((fraction) =>
  points.reduce((closest, point) =>
    Math.abs(point[0] - byFirstCoordinate[Math.round(fraction * (points.length - 1))]) <
      Math.abs(closest[0] - byFirstCoordinate[Math.round(fraction * (points.length - 1))])
      ? point : closest, points[0]).slice());
let assignments = [];

function distanceSquared(a, b) {
  return a.reduce((sum, value, index) => sum + (value - b[index]) ** 2, 0);
}

for (let iteration = 0; iteration < 12; iteration++) {
  assignments = points.map((point) => {
    let nearest = 0;
    for (let index = 1; index < centroids.length; index++) {
      if (distanceSquared(point, centroids[index]) < distanceSquared(point, centroids[nearest])) {
        nearest = index;
      }
    }
    return nearest;
  });
  const sums = centroids.map(() => [0, 0, 0]);
  const counts = centroids.map(() => 0);
  points.forEach((point, pointIndex) => {
    const cluster = assignments[pointIndex];
    point.forEach((value, dimension) => { sums[cluster][dimension] += value; });
    counts[cluster]++;
  });
  centroids = sums.map((sum, index) =>
    counts[index] ? sum.map((value) => value / counts[index]) : centroids[index]);
}

assignments = points.map((point) => {
  let nearest = 0;
  for (let index = 1; index < centroids.length; index++) {
    if (distanceSquared(point, centroids[index]) < distanceSquared(point, centroids[nearest])) {
      nearest = index;
    }
  }
  return nearest;
});

function addCentroids(plot) {
  const space = plot.vectorSpace;
  const group = plot.querySelector(".pq-centroids");
  const list = plot.closest(".slide")?.querySelector(".pq-centroid-list");
  centroids.forEach((centroid, index) => {
    const [cx, cy] = space.project(centroid);
    const marker = space.add(group, "g", { class: `pq-centroid pq-centroid-${index}` });
    space.add(marker, "circle", { cx, cy, r: 7.2 });
    const label = space.add(marker, "text", { x: cx + 9, y: cy - 8 });
    label.textContent = `C${index}`;
    if (list) {
      const row = document.createElement("p");
      row.className = `pq-codebook-entry pq-centroid-${index}`;
      row.innerHTML = `<b>C${index}</b><code>[${centroid.map((v) => v.toFixed(2)).join(", ")}]</code>`;
      list.append(row);
    }
  });
}

function addClusters(plot) {
  const space = plot.vectorSpace;
  const group = plot.querySelector(".pq-cluster-overlay");
  points.forEach((point, index) => {
    const [cx, cy] = space.project(point);
    const dot = space.add(group, "circle", {
      class: `pq-cluster-dot pq-centroid-${assignments[index]}`,
      cx,
      cy,
      r: 3.5,
    });
    dot.setAttribute("data-vector-index", index);
  });
}

for (const plot of plots) {
  addClusters(plot);
  addCentroids(plot);
}

const representatives = centroids.map((centroid, cluster) => {
  let closest = -1;
  let bestDistance = Infinity;
  points.forEach((point, index) => {
    if (assignments[index] !== cluster) return;
    const distance = distanceSquared(point, centroid);
    if (distance < bestDistance) {
      closest = index;
      bestDistance = distance;
    }
  });
  return closest;
});

const assignmentPlot = plots[1];
representatives.forEach((pointIndex, cluster) => {
  const plot = assignmentPlot;
  const space = plot.vectorSpace;
  const from = points[pointIndex];
  const to = centroids[cluster];
  const [x, y] = space.project(from);
  const [cx, cy] = space.project(to);
  const group = plot.querySelector(`.pq-assignment.pq-c${cluster}`);
  space.add(group, "path", { class: "pq-assignment-line", d: space.pathThrough([from, to]) });
  space.add(group, "circle", { class: "pq-assigned-vector", cx: x, cy: y, r: 6 });
  const tag = space.add(group, "text", { x: x + 8, y: y - 9 });
  tag.textContent = `v${cluster + 1}`;
  document.querySelector(`[data-assignment="${cluster}"]`).textContent =
    `v${cluster + 1} → C${cluster}`;
});

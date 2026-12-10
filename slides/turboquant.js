const alignedPlot = document.querySelector('.turbo-plot[data-coordinate-space="aligned"]');
const space = alignedPlot.vectorSpace;
const vectors = space.points;
const rotatedVectors = vectors.map(space.toRotated);

document.querySelectorAll(".turbo-long-axis").forEach((group) => {
  const { add, pathThrough, radii, project, toWorld } = group.closest(".turbo-plot").vectorSpace;
  const tips = [-radii[0], radii[0]].map((x) => toWorld([x, 0, 0]));
  add(group, "path", { d: pathThrough(tips) });
  for (const tip of tips) {
    const [cx, cy] = project(tip);
    add(group, "circle", { cx, cy, r: 3 });
  }
});

function variance(values) {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  return values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
}

function coordinateVariances(rows) {
  return [0, 1, 2].map((dimension) =>
    variance(rows.map((vector) => vector[dimension])));
}

function coordinateText(value) {
  return value.toFixed(2).replace("-", "−");
}

const beforeVariances = coordinateVariances(vectors);
const afterVariances = coordinateVariances(rotatedVectors);
const widestVariance = Math.max(...beforeVariances);
const sortedIds = vectors
  .map((vector, index) => ({ vector, index }))
  .sort((a, b) => a.vector[0] - b.vector[0]);
const sampleIds = Array.from({ length: 6 }, (_, i) =>
  sortedIds[Math.round(i * (sortedIds.length - 1) / 5)].index);

for (const kind of ["before", "after"]) {
  const rows = kind === "before" ? vectors : rotatedVectors;
  const body = document.querySelector(`[data-vector-rows="${kind}"]`);
  for (const [sampleIndex, vectorId] of sampleIds.entries()) {
    const row = document.createElement("tr");
    const id = document.createElement("th");
    id.scope = "row";
    id.textContent = `v${String(sampleIndex + 1).padStart(2, "0")}`;
    row.append(id);
    for (let dimension = 0; dimension < 3; dimension++) {
      const cell = document.createElement("td");
      cell.textContent = coordinateText(rows[vectorId][dimension]);
      if (kind === "before" && dimension === 0) cell.className = "turbo-x-column";
      if (dimension === 0) {
        cell.dataset.step = "1";
        cell.dataset.reveal = "0";
      }
      if (kind === "after") {
        cell.dataset.step = "1";
        cell.dataset.reveal = "0";
      }
      row.append(cell);
    }
    body.append(row);
  }
  const values = kind === "before" ? beforeVariances : afterVariances;
  values.forEach((value, dimension) => {
    const cell = document.querySelector(`[data-variance="${kind}-${dimension}"]`);
    cell.textContent = coordinateText(value);
    cell.dataset.step = "1";
    cell.dataset.reveal = "0";
    if (kind === "before" && dimension === 0) cell.classList.add("turbo-x-column");
  });
}

for (const kind of ["before", "after"]) {
  const values = kind === "before" ? beforeVariances : afterVariances;
  const chart = document.querySelector(`[data-variance-bars="${kind}"]`);
  for (let dimension = 0; dimension < 3; dimension++) {
    const row = document.createElement("div");
    row.className = `turbo-variance-row turbo-dim-${dimension}`;
    const label = document.createElement("span");
    label.textContent = `x${["₀", "₁", "₂"][dimension]}`;
    const track = document.createElement("i");
    const bar = document.createElement("b");
    bar.style.width = `${Math.max(4, 100 * values[dimension] / widestVariance)}%`;
    track.append(bar);
    const value = document.createElement("strong");
    value.textContent = coordinateText(values[dimension]);
    row.append(label, track, value);
    if (kind === "after") {
      row.dataset.reveal = "1";
      row.dataset.unrevealed = "";
    }
    chart.append(row);
  }
}

document.querySelectorAll(".turbo-x-projections").forEach((group) => {
  const plot = group.closest(".turbo-plot");
  const plotSpace = plot.vectorSpace;
  const points = plotSpace.points
    .map((point, index) => ({ point, index }))
    .sort((a, b) => a.point[0] - b.point[0])
    .filter((_, index) => index % 6 === 0);
  for (const { point } of points) {
    const projection = [point[0], 0, 0];
    plotSpace.add(group, "path", {
      class: "turbo-projection-ray",
      d: plotSpace.pathThrough([point, projection]),
    });
    const [cx, cy] = plotSpace.project(projection);
    plotSpace.add(group, "circle", { class: "turbo-projection-dot", cx, cy, r: 2.2 });
  }
});

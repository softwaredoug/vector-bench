document.querySelectorAll(".pca-plot").forEach((plot) => {
  const mean = plot.querySelector(".pca-mean");
  const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  // Look mostly across the cloud's thickness so near and far points
  // overlap throughout the ellipse, not just at opposite ends.
  const azimuth = 80 * Math.PI / 180;
  const elevation = 32 * Math.PI / 180;
  const [sinA, cosA] = [Math.sin(azimuth), Math.cos(azimuth)];
  const [sinE, cosE] = [Math.sin(elevation), Math.cos(elevation)];
  const right = [sinA, -cosA, 0];
  const up = [-cosA * sinE, -sinA * sinE, cosE];
  const towardCamera = [cosA * cosE, sinA * cosE, sinE];
  const cameraDistance = 8;
  const perspective = (depth) => cameraDistance / (cameraDistance - depth);
  const project = (point) => {
    const scale = 64 * perspective(dot(towardCamera, point));
    return [
      mean.cx.baseVal.value + scale * dot(right, point),
      mean.cy.baseVal.value - scale * dot(up, point),
    ];
  };
  const pathThrough = (points) => "M" + points.map((point) =>
    project(point).map((value) => value.toFixed(2)).join(",")).join(" L");

  function add(parent, name, attributes) {
    const element = document.createElementNS(plot.namespaceURI, name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    parent.append(element);
    return element;
  }

  const grid = plot.querySelector(".pca-grid");
  const floor = -2.15;
  const farEdge = -2.4;
  const nearEdge = 1.6;
  for (let i = -3; i <= 2; i++) {
    const tick = i * 0.8;
    add(grid, "path", {
      d: pathThrough([[farEdge, tick, floor], [nearEdge, tick, floor]]) + " " +
        pathThrough([[tick, farEdge, floor], [tick, nearEdge, floor]]),
    });
  }
  const axes = plot.querySelector(".pca-axes");
  for (const [name, start, end] of [
    ["x", [farEdge, 0, floor], [2, 0, floor]],
    ["y", [0, farEdge, floor], [0, 2, floor]],
    ["z", [0, 0, floor], [0, 0, 2.25]],
  ]) {
    const [x, y] = project(end);
    add(axes, "path", { d: pathThrough([start, end]) });
    add(axes, "text", { x: x + (name === "y" ? -15 : 7), y }).textContent = name;
  }

  // Build the example in a rotated orthonormal basis. Reflecting each sample
  // across all three planes gives zero mean and zero cross-covariance in this basis.
  const basis = [[2, -1, 2], [-2, -2, 1], [1, -2, -2]].map((axis) =>
    axis.map((value) => value / 3));
  const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  // Send the long axis across all three coordinates, mostly across the
  // camera's view rather than into it, so the cloud stays visibly elongated.
  const rotation = [
    [1 / Math.sqrt(3), -1 / Math.sqrt(3), 1 / Math.sqrt(3)],
    [Math.sqrt(2 / 3), 1 / Math.sqrt(6), -1 / Math.sqrt(6)],
    [0, 1 / Math.sqrt(2), 1 / Math.sqrt(2)],
  ];
  const coordinateBasis = {
    aligned: identity,
    "random-rotated": rotation,
  }[plot.dataset.coordinateSpace] ?? basis;
  const transform = (vector, matrix) =>
    [0, 1, 2].map((i) => dot(vector, matrix.map((axis) => axis[i])));
  const toWorld = (local) => transform(local, coordinateBasis);
  const toRotated = (vector) => transform(vector, rotation);
  const radii = [2.82, 1.48, 1.12];
  const eye = coordinateBasis.map((axis) => cameraDistance * dot(towardCamera, axis));
  const wire = { front: [], back: [] };
  // Draw three elliptical cross-sections. The ellipsoid normal tells us
  // whether each arc faces the camera and should be drawn in front of the cloud.
  for (const [a, b] of [[0, 1], [0, 2], [1, 2]]) {
    const ringPoint = (angle) => radii.map((r, axis) =>
      axis === a ? r * Math.cos(angle) : axis === b ? r * Math.sin(angle) : 0);
    let activeSide, arc;
    for (let i = 0; i < 72; i++) {
      const angle = i * Math.PI / 36;
      const mid = ringPoint(angle + Math.PI / 72);
      const normal = mid.map((value, axis) => value / radii[axis] ** 2);
      const facesCamera = dot(normal, eye.map((value, axis) => value - mid[axis])) > 0;
      const side = facesCamera ? "front" : "back";
      if (side !== activeSide) {
        arc = [toWorld(ringPoint(angle))];
        wire[side].push(arc);
        activeSide = side;
      }
      arc.push(toWorld(ringPoint(angle + Math.PI / 36)));
    }
  }
  for (const [side, arcs] of Object.entries(wire)) {
    add(plot.querySelector(`.pca-wire-${side}`), "path", { d: arcs.map(pathThrough).join(" ") });
  }

  let seed = 264;
  const random = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  const points = [];
  for (let i = 0; i < 18; i++) {
    const angle = random() * Math.PI / 2;
    const z = random();
    const radius = Math.cbrt(random());
    const horizontal = Math.sqrt(1 - z * z);
    const sample = [horizontal * Math.cos(angle), horizontal * Math.sin(angle), z]
      .map((value, axis) => value * radius * radii[axis]);
    for (let signs = 0; signs < 8; signs++) {
      const point = toWorld(sample.map((value, axis) => signs & (1 << axis) ? -value : value));
      points.push({ point, depth: dot(towardCamera, point) });
    }
  }
  // Use a fixed draw from the seeded cloud so every replay shows the same vector.
  const selected = points[24].point;
  const pointVectors = points.map(({ point }) => point);
  const cloud = plot.querySelector(".pca-cloud");
  for (const { point, depth } of points.sort((a, b) => a.depth - b.depth)) {
    const [cx, cy] = project(point);
    const nearness = Math.max(0, Math.min(1, 0.5 + depth / 3.2));
    add(cloud, "circle", {
      cx,
      cy,
      r: (2.5 + 2 * nearness) * perspective(depth),
      opacity: 0.38 + 0.62 * nearness,
    });
  }

  for (const [i, length] of [3.02, 1.91].entries()) {
    const component = plot.querySelector(`.pca-component.pca-pc${i + 1}`);
    if (!component) continue;
    const tip = basis[i].map((value) => value * length);
    component.querySelector("path").setAttribute("d", pathThrough([tip.map((value) => -value), tip]));
    const [x, y] = project(tip);
    const text = component.querySelector("text");
    text.setAttribute("x", x + (i === 0 ? 8 : -8));
    text.setAttribute("y", y + (i === 0 ? 10 : 5));
    text.setAttribute("text-anchor", i === 0 ? "start" : "end");
  }

  plot.vectorSpace = {
    add, basis, dot, pathThrough, points: pointVectors, project, radii,
    rotation, selected, toRotated, toWorld,
  };
  if (!plot.classList.contains("pca-projection")) return;

  const origin = [0, 0, 0];
  const [n, m] = basis.map((axis) => dot(selected, axis));
  const first = toWorld([n, 0, 0]);
  const projected = toWorld([n, m, 0]);
  const format = (values) => `[${values.map((value) => value.toFixed(2).replace("-", "−")).join(", ")}]`;
  const slide = plot.closest(".slide");
  slide.querySelector("[data-original-coordinates]").textContent = format(selected);
  slide.querySelector("[data-pca-coordinates]").textContent = format([n, m]);

  function drawPoint(parent, point, label, dx, dy) {
    const [cx, cy] = project(point);
    add(parent, "circle", { cx, cy, r: 5 });
    add(parent, "text", { x: cx + dx, y: cy + dy }).textContent = label;
  }

  add(plot.querySelector(".pca-original-ray"), "path", { d: pathThrough([origin, selected]) });
  drawPoint(plot.querySelector(".pca-original-vector"), selected, "v", 10, 10);

  const approximation = plot.querySelector(".pca-projected-vector");
  add(approximation, "path", { class: "pca-discarded", d: pathThrough([selected, projected]) });
  for (const [i, start, end, label, dx, dy] of [
    [1, origin, first, "n", 7, 12],
    [2, first, projected, "m", -18, 2],
  ]) {
    const part = add(approximation, "g", { class: `pca-pc${i}` });
    add(part, "path", { d: pathThrough([start, end]), pathLength: 1 });
    const [x, y] = project(start.map((value, axis) => (value + end[axis]) / 2));
    add(part, "text", { x: x + dx, y: y + dy }).textContent = label;
  }
  drawPoint(approximation, projected, "v̂", -19, -6);
});

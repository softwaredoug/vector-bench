const hyperplanes = [
  { localNormal: [1, 0.2, 0.15], labelPosition: [0.8, -0.3], name: "H1" },
  { localNormal: [1, -1, 0], labelPosition: [-0.55, 0.7], name: "H2" },
  { localNormal: [0, 1, -1], labelPosition: [0.65, -0.7], name: "H3" },
];

function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function normalize(vector) {
  const length = Math.hypot(...vector);
  return vector.map((value) => value / length);
}

function drawPlanes(plot, space, { showNormals }) {
  const origin = [0, 0, 0];
  const halfSize = 3;
  for (const [index, plane] of hyperplanes.entries()) {
    const name = `binary-h${index + 1}`;
    const group = plot.querySelector(`.binary-planes .${name}`);
    const labels = plot.querySelector(`.binary-plane-labels .${name}`);
    const normal = normalize(space.toWorld(plane.localNormal));
    const helper = Math.abs(normal[2]) < 0.85 ? [0, 0, 1] : [0, 1, 0];
    const u = normalize(cross(normal, helper));
    const v = cross(normal, u);
    const corners = [
      u.map((value, axis) => -halfSize * value - halfSize * v[axis]),
      u.map((value, axis) => halfSize * value - halfSize * v[axis]),
      u.map((value, axis) => halfSize * value + halfSize * v[axis]),
      u.map((value, axis) => -halfSize * value + halfSize * v[axis]),
    ];
    const polygon = space.add(group, "polygon", {
      points: corners.map((point) => space.project(point).join(",")).join(" "),
    });
    if (showNormals) {
      const normalEnd = normal.map((value) => value * 1.2);
      const start = space.project(origin);
      const end = space.project(normalEnd);
      space.add(labels, "line", {
        x1: start[0], y1: start[1], x2: end[0], y2: end[1],
      });
      const direction = normalize([end[0] - start[0], end[1] - start[1], 0]);
      const perpendicular = [-direction[1], direction[0]];
      const arrowBase = [end[0] - direction[0] * 5, end[1] - direction[1] * 5];
      space.add(labels, "polygon", {
        class: "binary-normal-arrow",
        points: [
          end,
          [arrowBase[0] + perpendicular[0] * 2.3, arrowBase[1] + perpendicular[1] * 2.3],
          [arrowBase[0] - perpendicular[0] * 2.3, arrowBase[1] - perpendicular[1] * 2.3],
        ].map((point) => point.join(",")).join(" "),
      });
      const plus = space.add(labels, "text", { x: end[0] + 4, y: end[1] - 3 });
      plus.textContent = "+";
    }
    const [alongU, alongV] = plane.labelPosition;
    const labelPoint = space.project(
      u.map((value, axis) => halfSize * alongU * value + halfSize * alongV * v[axis]),
    );
    const label = space.add(labels, "text", { x: labelPoint[0], y: labelPoint[1] - 2 });
    label.textContent = plane.name;
    plane.normal = normal;
  }
}

document.querySelectorAll(".pca-plot").forEach((plot) => {
  const space = plot.vectorSpace;
  const isHash = Boolean(plot.closest("#binary-hash"));
  drawPlanes(plot, space, { showNormals: !isHash });

  if (!isHash) return;

  // Pick a direction with a visible gap to all three planes, even at unit length.
  const selected = normalize(space.points[53]);
  const origin = [0, 0, 0];
  const ray = plot.querySelector(".binary-vector-ray");
  ray.setAttribute("d", space.pathThrough([origin, selected]));
  const point = space.project(selected);
  const marker = plot.querySelector(".binary-selected-vector");
  space.add(marker, "circle", { cx: point[0], cy: point[1], r: 5.3 });
  const text = space.add(marker, "text", { x: point[0] + 8, y: point[1] - 8 });
  text.textContent = "v₁";

  const formatNumber = (value) => value.toFixed(2).replace("-", "−");
  const formatVector = (vector) => `[${vector.map(formatNumber).join(", ")}]`;
  document.querySelectorAll("[data-vector-coordinates]").forEach((element) => {
    element.textContent = formatVector(selected);
  });
  const tableRows = document.querySelectorAll(".binary-projection-table tbody tr");

  hyperplanes.forEach((plane, index) => {
    const signedDistance = space.dot(plane.normal, selected);
    const projected = selected.map((value, axis) => value - signedDistance * plane.normal[axis]);
    const labels = plot.querySelector(`.binary-plane-labels .binary-h${index + 1}`);
    space.add(labels, "path", {
      class: "binary-plane-drop",
      d: space.pathThrough([selected, projected]),
    });
    const isPositive = signedDistance >= 0;
    const [footX, footY] = space.project(projected);
    space.add(labels, "text", {
      class: "binary-plane-sign",
      x: (point[0] + footX) / 2,
      y: (point[1] + footY) / 2,
      "text-anchor": "middle",
      "dominant-baseline": "central",
    }).textContent = isPositive ? "+" : "−";
    const bit = isPositive ? "1" : "0";
    document.querySelector(`[data-plane-side="${index}"]`).textContent =
      `${isPositive ? "positive" : "negative"} side`;
    document.querySelector(`[data-bit-result="${index}"]`).textContent = `bit ${bit}`;
    document.querySelectorAll(".binary-bit-slot")[index].querySelector("b").textContent = bit;
    const row = tableRows[index];
    row.querySelector("[data-plane-normal]").textContent = formatVector(plane.normal);
    row.querySelector("[data-plane-dot]").textContent = formatNumber(signedDistance);
    row.querySelector("[data-plane-bit]").textContent = bit;
  });
});

const comparison = document.querySelector("#binary-compare-index");
if (comparison) {
  const space = document.querySelector("#binary-hash .pca-plot").vectorSpace;
  const normals = hyperplanes.map((plane) => normalize(space.toWorld(plane.localNormal)));
  const hash = (vector) => normals.map((normal) => (space.dot(normal, vector) >= 0 ? "1" : "0")).join("");
  const query = [.7333, -.1935, .6518];
  const passages = [
    { name: "Paris", vector: [.7284, -.2054, .6537] },
    { name: "London", vector: [.1678, .9017, .3984] },
    { name: "Stockholm", vector: [-.1748, .944, .2797] },
  ];
  const queryHash = hash(query);
  comparison.querySelector("[data-binary-query-hash]").textContent = queryHash.split("").join(" ");

  const ranked = passages.map((passage, order) => {
    const signature = hash(passage.vector);
    const sharedBits = [...signature].filter((bit, index) => bit === queryHash[index]).length;
    return { ...passage, order, signature, sharedBits };
  }).sort((a, b) => b.sharedBits - a.sharedBits || a.order - b.order);

  const rows = comparison.querySelector(".binary-hash-table tbody");
  for (const passage of ranked) {
    const row = rows.querySelector(`[data-passage="${passage.name}"]`);
    row.querySelector("[data-binary-hash]").textContent = passage.signature.split("").join(" ");
    row.querySelector("[data-shared-bits]").textContent = `${passage.sharedBits}/${queryHash.length}`;
    rows.append(row);
  }
}

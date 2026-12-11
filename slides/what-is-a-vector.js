(() => {
  // One hand-picked set of coordinates drives both views. These are not model outputs.
  const texts = [
    { id: "query", group: "paris", label: "What is Paris?", text: "What is Paris?", xyz: [.64, -.20, .55], offset: [14, 33] },
    { id: "capital", group: "paris", label: "Capital of France", text: "Paris is the capital of France.", xyz: [.78, -.22, .70], offset: [15, -8] },
    { id: "museums", group: "paris", label: "Paris museums", text: "Paris is home to the Louvre.", xyz: [.47, -.37, .47], offset: [-18, -29] },
    { id: "london", group: "cities", label: "London", text: "London sits on the Thames.", xyz: [.08, .43, .19], offset: [12, 5] },
    { id: "stockholm", group: "cities", label: "Stockholm", text: "Stockholm is known for its archipelago.", xyz: [-.10, .54, .16], offset: [-10, -14] },
    { id: "medulla", group: "anatomy", label: "Medulla", text: "The medulla helps control breathing.", xyz: [-.72, .36, -.46], offset: [-10, -16] },
    { id: "cerebellum", group: "anatomy", label: "Cerebellum", text: "The cerebellum helps coordinate movement.", xyz: [-.79, .56, -.54], offset: [10, 17] },
  ];
  const plot = document.querySelector(".vector-plot");
  const project = ([x, y, z]) => [310 + 146 * x - 75 * y, 197 + 34 * x + 64 * y - 100 * z];
  function add(parent, tag, attributes, text) {
    const element = document.createElementNS(plot.namespaceURI, tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text !== undefined) element.textContent = text;
    parent.append(element);
    return element;
  }
  const draw = (parent, a, b, attributes = {}) => {
    const [x1, y1] = project(a);
    const [x2, y2] = project(b);
    add(parent, "path", { d: `M${x1},${y1} L${x2},${y2}`, pathLength: 1, ...attributes });
  };
  const floor = -.72;
  const grid = plot.querySelector(".pca-grid");
  for (const i of [-1, -.5, 0, .5, 1]) {
    draw(grid, [i, -1, floor], [i, 1, floor]);
    draw(grid, [-1, i, floor], [1, i, floor]);
  }
  const axes = plot.querySelector(".pca-axes");
  for (const [name, end, dx, dy] of [
    ["x", [1.1, 0, floor], 8, 5], ["y", [0, 1.12, floor], -14, 4], ["z", [0, 0, 1.1], 7, -5],
  ]) {
    draw(axes, [0, 0, floor], end);
    const [x, y] = project(end);
    add(axes, "text", { x: x + dx, y: y + dy }, name);
  }

  const clusters = plot.querySelector(".vector-clusters");
  for (const group of new Set(texts.map((entry) => entry.group))) {
    const coords = texts.filter((entry) => entry.group === group).map(({ xyz }) => project(xyz));
    const [xs, ys] = [0, 1].map((axis) => coords.map((coord) => coord[axis]));
    const [left, right] = [Math.min(...xs), Math.max(...xs)];
    const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
    add(clusters, "ellipse", {
      class: `vector-${group}`, cx: (left + right) / 2, cy: (top + bottom) / 2,
      rx: (right - left) / 2 + 15, ry: (bottom - top) / 2 + 12,
    });
  }
  const [query, capital] = texts;
  const unrelated = texts.at(-1);
  const distances = plot.querySelector(".vector-distances");
  draw(distances, query.xyz, capital.xyz, { class: "vector-near" });
  draw(distances, query.xyz, unrelated.xyz, { class: "vector-far" });

  const points = plot.querySelector(".vector-points");
  const rows = document.querySelector(".embedding-table tbody");
  for (const { id, group, label, text, xyz, offset: [dx, dy] } of texts) {
    const [x, y] = project(xyz);
    const point = add(points, "g", {
      class: `vector-${group}${id === "query" ? " vector-query" : ""}`,
      "data-vector-id": id, "data-coordinates": xyz.join(","),
    });
    add(point, "title", {}, text);
    if (id === "query") {
      add(point, "path", { class: "vector-dot", d: `M${x},${y - 7} l7,7 -7,7 -7,-7 Z` });
    } else {
      add(point, "circle", { class: "vector-dot", cx: x, cy: y, r: 5 });
    }
    const [labelX, labelY] = [x + dx, y + dy];
    add(point, "line", { x1: x, y1: y, x2: labelX - Math.sign(dx) * 3, y2: labelY - 4 });
    add(point, "text", { x: labelX, y: labelY, "text-anchor": dx < 0 ? "end" : "start" }, label);

    const row = rows.insertRow();
    row.dataset.vectorId = id;
    row.className = `vector-${group}${id === "query" ? " vector-query" : ""}`;
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = text;
    row.append(heading);
    for (const value of xyz) {
      const cell = row.insertCell();
      cell.className = "embedding-coordinate";
      cell.textContent = value.toFixed(2).replace("-", "−");
    }
    const more = row.insertCell();
    more.className = "embedding-more";
    more.dataset.reveal = more.dataset.step = "1";
    more.dataset.unrevealed = "";
    more.textContent = "…";
  }

  const scan = document.querySelector("#scan-the-database");
  if (scan) {
    const toVector = (values) => values.split(",").map(Number);
    const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
    const query = toVector(scan.querySelector("[data-cosine-query]").dataset.cosineQuery);
    const magnitude = (vector) => Math.hypot(...vector);
    const ranked = [...scan.querySelectorAll("tr[data-cosine-vector]")].map((row) => {
      const vector = toVector(row.dataset.cosineVector);
      const similarity = dot(query, vector) / (magnitude(query) * magnitude(vector));
      row.querySelector("[data-cosine-score]").textContent = similarity.toFixed(3);
      return { row, similarity };
    }).sort((a, b) => b.similarity - a.similarity);

    const top = scan.querySelector("[data-true-top-k]");
    for (const { row, similarity } of ranked.slice(0, 3)) {
      const item = document.createElement("li");
      const title = document.createElement("span");
      title.textContent = row.dataset.cosineTitle;
      const separator = document.createElement("span");
      separator.className = "database-true-top-separator";
      separator.textContent = " · ";
      const score = document.createElement("code");
      score.textContent = similarity.toFixed(3);
      item.append(title, separator, score);
      top.append(item);
    }
  }
})();

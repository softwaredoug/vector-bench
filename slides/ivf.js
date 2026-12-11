(() => {
  const plotFor = (slide) => document.querySelector(`#ivf-${slide} .ivf-plot`);
  const { points, toWorld, dot } = plotFor("train").vectorSpace;
  const clusters = ["A", "B", "C"];
  const topK = 3;
  const squaredDistance = (a, b) => a.reduce((sum, value, i) => sum + (value - b[i]) ** 2, 0);
  const nearest = (point, centers) => centers
    .map((center, cluster) => ({ cluster, distance: squaredDistance(point, center) }))
    .sort((a, b) => a.distance - b.distance);
  const assign = (centers) => points.map((point) => nearest(point, centers)[0].cluster);
  const meanByCluster = (centers, labels) => centers.map((center, cluster) => {
    const members = points.filter((_, row) => labels[row] === cluster);
    return members.length ? center.map((_, i) =>
      members.reduce((sum, point) => sum + point[i], 0) / members.length) : center;
  });

  // Run Lloyd iterations on the shared cloud, with fixed seeds for replay.
  const seeds = [[-1.5, .55, .15], [-.35, -.4, -.35], [.95, .45, -.2]].map(toWorld);
  const firstLabels = assign(seeds);
  const firstMeans = meanByCluster(seeds, firstLabels);
  let centers = firstMeans;
  for (let i = 0; i < 100; i++) {
    const updated = meanByCluster(centers, assign(centers));
    if (centers.every((center, j) => squaredDistance(center, updated[j]) < 1e-12)) break;
    centers = updated;
  }
  const labels = assign(centers);
  const query = toWorld([.6, 1.5, .7]);
  const probes = nearest(query, centers);
  const id = (row) => `D${row}`;
  const docs = points.map((point, row) => ({ point, row, cluster: labels[row], score: dot(point, query) }));
  const lists = clusters.map((_, cluster) => docs.filter((doc) => doc.cluster === cluster));
  const scan = (nprobe) => {
    const opened = probes.slice(0, nprobe).map(({ cluster }) => cluster);
    const candidates = opened.flatMap((cluster) => lists[cluster]);
    const top = candidates.sort((a, b) => b.score - a.score || a.row - b.row).slice(0, topK);
    return { opened, count: candidates.length, top };
  };
  const exact = scan(clusters.length).top;
  const one = scan(1);
  const tone = (cluster) => `ivf-c${cluster}`;

  function frame(slide, step, until, draw) {
    const plot = plotFor(slide);
    const space = plot.vectorSpace;
    const layer = space.add(plot.querySelector(".ivf-frames"), "g", {
      "data-reveal": step, "data-step": step,
      ...(until !== undefined ? { "data-until": until } : {}),
      ...(step ? { "data-unrevealed": "" } : {}),
    });
    draw(space, layer);
  }

  function drawCloud(space, layer, membership, opened) {
    // Match the shared plot's perspective and back-to-front draw order.
    const cloud = [...layer.closest("svg").querySelector(".pca-cloud").children];
    const rowAt = new Map(points.map((point, row) => [space.project(point).join(","), row]));
    for (const original of cloud) {
      const row = rowAt.get(`${original.getAttribute("cx")},${original.getAttribute("cy")}`);
      const cluster = membership[row];
      const active = opened?.includes(cluster);
      space.add(layer, "circle", {
        class: `ivf-dot ${tone(cluster)}${active ? " ivf-candidate" : ""}`,
        cx: original.getAttribute("cx"),
        cy: original.getAttribute("cy"),
        r: original.getAttribute("r"),
        opacity: opened && !active ? .16 : original.getAttribute("opacity"),
      });
    }
  }

  function drawCenters(space, layer, positions, opened, from) {
    positions.forEach((center, cluster) => {
      const [x, y] = space.project(center);
      if (from) {
        space.add(layer, "path", {
          class: `ivf-trail ${tone(cluster)}`, d: space.pathThrough([from[cluster], center]),
        });
      }
      const marker = space.add(layer, "g", {
        class: `ivf-centroid ${tone(cluster)}${opened?.includes(cluster) ? " ivf-open" : ""}`,
        transform: `translate(${x} ${y})`,
      });
      const motion = space.add(marker, "g", {});
      if (from) {
        const [startX, startY] = space.project(from[cluster]);
        motion.setAttribute("class", "ivf-moving");
        motion.setAttribute("style", `--dx:${startX - x}px;--dy:${startY - y}px`);
      }
      space.add(motion, "rect", { x: -9, y: -9, width: 18, height: 18, rx: 3 });
      space.add(motion, "text", { y: 4, "text-anchor": "middle" }).textContent = clusters[cluster];
    });
  }

  function drawQuery(space, layer) {
    const [x, y] = space.project(query);
    const marker = space.add(layer, "g", { class: "ivf-query", transform: `translate(${x} ${y})` });
    space.add(marker, "path", { d: "M0 -7 L7 0 L0 7 L-7 0 Z" });
    space.add(marker, "text", { x: 11, y: 4 }).textContent = "q";
  }

  function drawResult(space, layer, doc, missed) {
    const [x, y] = space.project(doc.point);
    space.add(layer, "circle", { class: `ivf-ring${missed ? " ivf-miss" : ""}`, cx: x, cy: y, r: 7.5 });
  }

  frame("train", 1, 2, (space, layer) => drawCenters(space, layer, seeds));
  frame("train", 2, 3, (space, layer) => {
    drawCloud(space, layer, firstLabels);
    drawCenters(space, layer, seeds);
  });
  frame("train", 3, 4, (space, layer) => {
    drawCloud(space, layer, firstLabels);
    drawCenters(space, layer, firstMeans, null, seeds);
  });
  frame("train", 4, undefined, (space, layer) => {
    drawCloud(space, layer, labels);
    drawCenters(space, layer, centers);
  });

  frame("partition", 0, undefined, (space, layer) => {
    drawCloud(space, layer, labels);
    drawCenters(space, layer, centers);
  });

  for (const step of [0, 1, 2, 3]) {
    frame("route", step, step + 1, (space, layer) => {
      drawCloud(space, layer, labels, step >= 2 ? one.opened : null);
      if (step === 1 || step === 2) {
        for (const { cluster } of step === 1 ? probes : probes.slice(0, 1)) {
          const path = space.add(layer, "path", {
            class: `ivf-probe-line ${tone(cluster)}`, pathLength: 1,
            d: space.pathThrough([query, centers[cluster]]),
          });
          path.style.setProperty("--delay", `${cluster * 90}ms`);
        }
      }
      drawCenters(space, layer, centers, step >= 2 ? one.opened : null);
      if (step === 3) one.top.forEach((doc) => drawResult(space, layer, doc));
      drawQuery(space, layer);
    });
  }

  const assignments = document.querySelector("[data-ivf-assignments]");
  const postingLists = document.querySelector("[data-ivf-lists]");
  const distances = document.querySelector("[data-ivf-distances]");
  const results = document.querySelector("[data-ivf-results]");
  const outcomes = document.querySelector("[data-ivf-outcomes]");

  function add(parent, tag, text, className) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    parent.append(element);
    return element;
  }

  lists.forEach((docs, cluster) => {
    add(assignments, "div", `${docs.slice(0, 2).map(({ row }) => id(row)).join(", ")} → ${clusters[cluster]}`, tone(cluster));
    const card = add(postingLists, "div", "", `ivf-list ${tone(cluster)}`);
    add(card, "b", clusters[cluster], "ivf-chip");
    add(card, "code", `${docs.slice(0, 2).map(({ row }) => id(row)).join(", ")}, …`);
    add(card, "span", `${docs.length} rows`);
  });

  for (const { cluster, distance } of probes) {
    const row = add(distances, "div", "", `ivf-distance ${tone(cluster)}`);
    add(row, "b", clusters[cluster], "ivf-chip");
    add(row, "span", Math.sqrt(distance).toFixed(2));
    if (cluster === one.opened[0]) add(row, "strong", "nearest");
  }
  document.querySelector("[data-ivf-scan]").textContent =
    `Open ${clusters[one.opened[0]]}: score ${one.count} of ${points.length} rows.`;
  for (const doc of one.top) {
    const result = add(results, "li", "", "ivf-result");
    add(result, "b", id(doc.row));
    add(result, "span", doc.score.toFixed(2));
  }

  for (let nprobe = 1; nprobe <= clusters.length; nprobe++) {
    const step = nprobe - 1;
    const { opened, count, top } = scan(nprobe);
    const hits = top.filter((doc) => exact.includes(doc)).length;
    const missedBest = top[0] !== exact[0];
    const outcome = add(outcomes, "div", "", "ivf-outcome");
    Object.assign(outcome.dataset, {
      step, reveal: step, until: nprobe, scored: count, hits, best: id(top[0].row),
      event: `Probe ${nprobe} ${nprobe === 1 ? "list" : "lists"}: score ${count} vectors and recover ${hits} of the exact top ${topK}`,
    });
    if (step) outcome.setAttribute("data-unrevealed", "");
    add(outcome, "p", `nprobe = ${nprobe}  ·  ${opened.map((cluster) => clusters[cluster]).join(" + ")}`, "ivf-probe-count");
    const metrics = add(outcome, "div", "", "ivf-metrics");
    for (const [value, caption] of [[`${count}/${points.length}`, "vectors scored"], [`${hits}/${topK}`, "recall@3"]]) {
      const metric = add(metrics, "div");
      add(metric, "strong", value);
      add(metric, "span", caption);
    }
    add(outcome, "p", missedBest
      ? `Missed ${id(exact[0].row)}, the best match.`
      : nprobe < clusters.length
        ? `Recovered ${id(exact[0].row)} without scanning every list.`
        : "All lists open: same results as brute force.",
    missedBest ? "ivf-warning" : "");

    frame("probes", step, nprobe, (space, layer) => {
      drawCloud(space, layer, labels, opened);
      drawCenters(space, layer, centers, opened);
      top.forEach((doc) => drawResult(space, layer, doc));
      if (missedBest) drawResult(space, layer, exact[0], true);
      drawQuery(space, layer);
    });
  }
})();

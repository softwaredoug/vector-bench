document.querySelectorAll(".insert-plot").forEach((plot) => {
  const slide = plot.closest(".slide");
  const layer = plot.dataset.insertLayer;
  const completedBase = layer === "promote" || layer === "search";
  const { add, pathThrough, project, toWorld } = plot.vectorSpace;
  const beamWidth = 4;
  const maxLinks = 3;
  const positions = {
    London: [-1.7, .72, -.28],
    Thames: [-1.5, -.1, .1],
    Seine: [.75, .2, .45],
    Rouen: [.2, .75, .4],
    Lyon: [1.05, -.45, -.87],
    Louvre: [2.02, .34, -.28],
    Montmartre: [2.1, -.54, .08],
  };
  const newVector = toWorld([2.55, -.12, .05]);
  const similarity = (a, b) => 1 / (1 + Math.hypot(...a.map((value, i) => value - b[i])));
  const nodes = Object.fromEntries(Object.entries(positions).map(([name, point]) => [
    name, { point: toWorld(point), neighbors: [] },
  ]));
  const existing = [
    ["London", "Thames"], ["Thames", "Seine"], ["Seine", "Rouen"], ["Seine", "Louvre"],
    ["Rouen", "Lyon"], ["Louvre", "Montmartre"], ["Lyon", "Montmartre"],
  ];
  const baseEdges = plot.querySelector(".graph-edges");
  const baseNodes = plot.querySelector(".insert-nodes");
  const steps = plot.querySelector(".insert-steps");
  const scoreboard = slide.querySelector(".graph-scoreboard");

  function edge(parent, a, b, attrs = {}) {
    add(parent, "path", { d: pathThrough([a, b]), pathLength: 1, ...attrs });
  }
  for (const [a, b] of existing) {
    nodes[a].neighbors.push(b);
    nodes[b].neighbors.push(a);
    edge(baseEdges, nodes[a].point, nodes[b].point);
  }
  const labelPositions = {
    London: [-10, -4], Thames: [-11, 16], Rouen: [-10, 0], Louvre: [-10, -4],
  };
  for (const [name, node] of Object.entries(nodes)) {
    const [x, y] = project(node.point);
    const [dx, dy] = labelPositions[name] ?? [10, 4];
    add(baseNodes, "circle", { cx: x, cy: y, r: 4.5 });
    add(baseNodes, "text", { x: x + dx, y: y + dy, "text-anchor": dx < 0 ? "end" : "start" }).textContent = name;
    node.score = similarity(node.point, newVector);
  }
  const scoresDescending = (a, b) => nodes[b].score - nodes[a].score;
  const upper = layer ? renderUpperGraph() : null;
  if (layer === "upper") {
    renderUpperWalk(upper);
    return;
  }
  const seed = upper?.route.at(-1) ?? "Thames";
  const searchPosition = (name) => {
    const [x, y] = project(nodes[name].point);
    return [x + 10, y - 18];
  };
  const seen = new Set([seed]);
  let frontier = [seed];
  let cursorPosition = searchPosition(seed);

  function text(parent, tag, className, content) {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = content;
    parent.append(element);
    return element;
  }

  function stage(step, discovered = [], insert = false) {
    const attrs = completedBase ? {} : {
      "data-step": step,
      "data-reveal": step,
      ...(step > 0 ? { "data-unrevealed": "" } : {}),
      ...(insert ? {} : { "data-until": step + 1 }),
    };
    const layer = add(steps, "g", attrs);
    const fresh = new Set(discovered.map(([, to]) => to));
    const links = insert ? frontier.slice(0, maxLinks) : [];
    for (const [from, to] of discovered) {
      edge(layer, nodes[from].point, nodes[to].point, { class: "insert-search-edge" });
    }
    for (const name of links) {
      edge(layer, newVector, nodes[name].point, { class: "insert-link", "data-neighbor": name });
    }
    for (const name of insert ? links : frontier) {
      const [cx, cy] = project(nodes[name].point);
      add(layer, "circle", {
        cx, cy, r: 7,
        class: insert || fresh.has(name) ? "insert-highlight insert-highlight-new" : "insert-highlight",
      });
    }
    const host = [...fresh].sort(scoresDescending)[0] ?? seed;
    const [x, y] = insert ? project(newVector) : searchPosition(host);
    const [fromX, fromY] = cursorPosition;
    const incoming = add(layer, "g", {
      class: insert ? "insert-vector inserted" : "insert-vector",
      "data-cursor-host": insert ? "inserted" : host,
      style: `--x: ${x}px; --y: ${y}px; --from-x: ${fromX}px; --from-y: ${fromY}px`,
    });
    add(incoming, "path", { d: "M0,-8 l8,8 -8,8 -8,-8 Z" });
    add(incoming, "text", { x: 12, y: 4 }).textContent = "Paris museums";
    cursorPosition = [x, y];
    if (completedBase) return;

    const panel = text(scoreboard, "div", "graph-stage insert-stage", "");
    for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
    const heading = insert ? `Connect the top ${maxLinks}` : step ? `Search round ${step}` : `Start at ${seed}`;
    panel.dataset.event = insert ? `Insert Paris museums with links to ${links.join(", ")}.`
      : `${heading}. Frontier: ${frontier.join(", ")}.`;
    text(panel, "p", "graph-stage-heading", heading);
    text(panel, "p", "graph-score-label", `Ranked frontier · ef = ${beamWidth}`);
    const list = text(panel, "ol", "frontier-queue", "");
    for (const name of frontier) {
      const selected = links.includes(name);
      const row = text(list, "li", selected ? "insert-selected" : fresh.has(name) ? "frontier-added" : "", "");
      text(row, "b", "", name);
      text(row, "span", "frontier-position", selected ? "Link" : fresh.has(name) ? "New" : "");
      text(row, "strong", "", nodes[name].score.toFixed(3));
    }
    const decision = insert ? `New node · M = ${maxLinks}`
      : step ? "No links to the new node yet" : upper ? "Seed from the upper graph" : "New vector = query";
    text(panel, "p", "graph-decision", decision);
  }

  let step = 0;
  if (!completedBase) stage(step);
  while (true) {
    const discovered = collectNeighbors(frontier, seen, (name) => nodes[name].neighbors);
    if (!discovered.length) break;
    frontier = [...frontier, ...discovered.map(([, to]) => to)].sort(scoresDescending).slice(0, beamWidth);
    if (!completedBase) stage(++step, discovered);
  }
  stage(step + 1, [], true);
  if (completedBase) renderPromotion(upper);
  if (layer === "search") renderQuery(upper, frontier.slice(0, maxLinks));

  function collectNeighbors(frontier, seen, neighbors) {
    const discovered = [];
    for (const from of frontier) {
      for (const to of neighbors(from)) {
        if (seen.has(to)) continue;
        seen.add(to);
        discovered.push([from, to]);
      }
    }
    return discovered;
  }

  function greedyRoute(start, neighbors, score) {
    const route = [start];
    while (true) {
      const current = route.at(-1);
      const next = [...neighbors(current)].sort((a, b) => score(b) - score(a))[0];
      if (!next || score(next) <= score(current)) return route;
      route.push(next);
    }
  }

  function upperLink(parent, [x1, y1], [x2, y2], attrs = {}) {
    add(parent, "path", { d: `M${x1},${y1} L${x2},${y2}`, pathLength: 1, ...attrs });
  }

  function renderUpperGraph() {
    const guides = plot.querySelector(".hnsw-guides");
    const probes = plot.querySelector(".hnsw-probes");
    const shortcuts = plot.querySelector(".hnsw-shortcuts");
    const base = plot.querySelector(".hnsw-insert-base").transform.baseVal.consolidate().matrix;
    const gap = base.f - 12;
    const upper = (point) => {
      const [x, y] = project(point);
      return [x, y * base.d + 12];
    };
    const probeNames = ["Thames", "Seine", "Louvre"];
    const probePositions = Object.fromEntries(probeNames.map((name) => [name, upper(nodes[name].point)]));
    for (const [i, name] of probeNames.entries()) {
      const [x, y] = probePositions[name];
      add(guides, "line", { x1: x, y1: y, x2: x, y2: y + gap });
      add(probes, "circle", { cx: x, cy: y, r: 5 });
      add(probes, "text", { x: x + 10, y: y + 13 }).textContent = name;
      if (i) upperLink(shortcuts, probePositions[probeNames[i - 1]], [x, y]);
    }
    const neighbors = Object.fromEntries(probeNames.map((name, i) => [
      name, [probeNames[i - 1], probeNames[i + 1]].filter(Boolean),
    ]));
    const route = greedyRoute(probeNames[0], (name) => neighbors[name], (name) => nodes[name].score);
    return { route, probePositions, neighbors, gap, upper };
  }

  function renderUpperWalk({ route, probePositions, gap }) {
    const group = plot.querySelector(".hnsw-upper-steps");
    // Include a final frame confirming the best probe and handing off to its base copy.
    const winner = route.at(-1);
    for (let step = 0; step <= route.length; step++) {
      const complete = step === route.length;
      const host = complete ? winner : route[step];
      const prior = step ? route[step - 1] : host;
      const [x, y] = probePositions[host];
      const [fromX, fromY] = probePositions[prior];
      const attrs = {
        "data-step": step, "data-reveal": step, ...(step ? { "data-unrevealed": "" } : {}),
        ...(complete ? {} : { "data-until": step + 1 }),
      };
      const frame = add(group, "g", attrs);
      for (let hop = 1; hop <= Math.min(step, route.length - 1); hop++) {
        upperLink(frame, probePositions[route[hop - 1]], probePositions[route[hop]], {
          class: hop === step ? "hnsw-upper-hop hnsw-upper-hop-new" : "hnsw-upper-hop",
        });
      }
      if (complete) {
        upperLink(frame, [x, y], [x, y + gap], { class: "hnsw-handoff-line" });
        add(frame, "circle", { cx: x, cy: y + gap, r: 7, class: "insert-highlight insert-highlight-new" });
      }
      const marker = add(frame, "g", {
        class: "insert-vector hnsw-upper-marker",
        "data-upper-host": host,
        style: `--x: ${x + 10}px; --y: ${y - 16}px; --from-x: ${fromX + 10}px; --from-y: ${fromY - 16}px`,
      });
      add(marker, "path", { d: "M0,-7 l7,7 -7,7 -7,-7 Z" });
      add(marker, "text", { x: 11, y: 4 }).textContent = "Paris museums";
      const panel = text(scoreboard, "div", "graph-stage", "");
      for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
      const heading = complete ? "Best probe found" : step ? `Hop to ${host}` : `Start at ${host}`;
      panel.dataset.event = complete ? `Use ${winner} as the entry point into the lower graph.` : heading;
      text(panel, "p", "graph-stage-heading", heading);
      text(panel, "p", "graph-score-label", "Upper frontier · one candidate");
      const list = text(panel, "ol", "frontier-queue", "");
      const row = text(list, "li", "", "");
      text(row, "b", "", host);
      text(row, "span", "", "");
      text(row, "strong", "", nodes[host].score.toFixed(3));
      const decision = text(panel, "p", "graph-decision", complete ? `Start below at ${winner}` : "Follow the best probe");
      if (complete) decision.dataset.handoff = winner;
    }
  }

  function renderPromotion({ route, probePositions, gap, upper }) {
    const layer = plot.querySelector(".hnsw-elevated");
    const winner = route.at(-1);
    const [x, y] = upper(newVector);
    add(layer, "line", { class: "hnsw-promotion-guide", x1: x, y1: y, x2: x, y2: y + gap });
    upperLink(layer, [x, y], probePositions[winner], { class: "hnsw-promoted-link", "data-neighbor": winner });
    const marker = add(layer, "g", { class: "hnsw-lift", style: `--lift: ${gap}px` });
    add(marker, "path", { d: `M${x},${y - 7} l7,7 -7,7 -7,-7 Z` });
    add(marker, "text", { x: x + 12, y: y + 4 }).textContent = "Paris museums";
  }

  function renderQuery({ route, probePositions, neighbors, gap, upper }, insertedLinks) {
    const inserted = "Paris museums";
    const queryVector = toWorld([2.18, -.58, .14]);
    const point = (name) => name === inserted ? newVector : nodes[name].point;
    const score = (name) => similarity(point(name), queryVector);
    const upperNeighbor = route.at(-1);
    neighbors[upperNeighbor].push(inserted);
    neighbors[inserted] = [upperNeighbor];
    probePositions[inserted] = upper(newVector);
    const upperRoute = greedyRoute(route[0], (name) => neighbors[name], score);
    const seed = upperRoute.at(-1);
    const basePosition = (name) => {
      const [x, y] = upper(point(name));
      return [x, y + gap];
    };
    const baseNeighbors = (name) => name === inserted ? insertedLinks
      : insertedLinks.includes(name) ? [...nodes[name].neighbors, inserted] : nodes[name].neighbors;

    const frames = upperRoute.map((host, i) => ({
      host, level: "upper", frontier: [host], hops: upperRoute.slice(0, i + 1),
      title: i ? `Hop to ${host}` : `Start at ${host}`,
    }));
    let frontier = [seed];
    const seen = new Set(frontier);
    frames.push({ host: seed, level: "base", frontier, title: "Drop to the base graph" });
    while (true) {
      const edges = collectNeighbors(frontier, seen, baseNeighbors);
      if (!edges.length) break;
      const next = [...frontier, ...edges.map(([, to]) => to)]
        .sort((a, b) => score(b) - score(a)).slice(0, beamWidth);
      if (next.some((name, i) => name !== frontier[i])) {
        frames.push({ host: next[0], level: "base", frontier: next, edges, title: "Explore nearby nodes" });
      }
      frontier = next;
    }
    frames.push({ host: frontier[0], level: "base", frontier, title: "Return the best match", done: true });

    const group = plot.querySelector(".hnsw-query-steps");
    const explored = [];
    let previous;
    for (const [step, state] of frames.entries()) {
      const { host, level, title, done } = state;
      const attrs = {
        "data-step": step, "data-reveal": step, ...(step ? { "data-unrevealed": "" } : {}),
        ...(done ? {} : { "data-until": step + 1 }),
      };
      const frame = add(group, "g", attrs);
      const hops = state.hops ?? upperRoute;
      for (let i = 1; i < hops.length; i++) {
        upperLink(frame, probePositions[hops[i - 1]], probePositions[hops[i]], {
          class: !state.hops || i < hops.length - 1 ? "hnsw-upper-hop" : "hnsw-upper-hop hnsw-upper-hop-new",
        });
      }
      if (level === "base") {
        const drop = frames[step - 1].level === "upper";
        upperLink(frame, probePositions[seed], basePosition(seed), {
          class: drop ? "hnsw-handoff-line hnsw-query-new-link" : "hnsw-handoff-line",
        });
        explored.push(...(state.edges ?? []).map(([from, to]) => ({ from, to, step })));
        for (const edge of explored) {
          upperLink(frame, basePosition(edge.from), basePosition(edge.to), {
            class: edge.step === step ? "hnsw-query-local hnsw-query-new-link" : "hnsw-query-local",
          });
        }
      }
      const [x, y] = level === "upper" ? probePositions[host] : basePosition(host);
      add(frame, "circle", { cx: x, cy: y, r: done ? 9 : 6.5, class: "hnsw-query-ring" });
      const [fromX, fromY] = previous ?? [x, y];
      const marker = add(frame, "g", {
        class: "hnsw-query-marker", "data-host": host, "data-layer": level,
        style: `--x: ${x + 10}px; --y: ${y - 17}px; --from-x: ${fromX + 10}px; --from-y: ${fromY - 17}px`,
      });
      add(marker, "path", { d: "M0,-6 l6,6 -6,6 -6,-6 Z" });
      add(marker, "text", { x: 10, y: 4 }).textContent = "Query";
      previous = [x, y];

      const panel = text(scoreboard, "div", "graph-stage", "");
      for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
      panel.dataset.event = done ? `Top hit: ${host}.` : `${title}. Frontier: ${state.frontier.join(", ")}.`;
      text(panel, "p", "graph-stage-heading", title);
      text(panel, "p", "graph-score-label", level === "upper" ? "Upper frontier · 1 candidate" : "Base frontier · up to 4 candidates");
      const list = text(panel, "ol", "frontier-queue", "");
      for (const [i, name] of state.frontier.entries()) {
        const row = text(list, "li", done && i === 0 ? "hnsw-query-hit" : "", "");
        text(row, "b", "", name);
        text(row, "span", "", "");
        text(row, "strong", "", score(name).toFixed(3));
      }
      if (done) text(panel, "p", "graph-decision", `Top hit: ${host}`);
    }
  }
});

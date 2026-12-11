document.querySelectorAll(".graph-walk, [data-build-graph]").forEach((walk) => {
  const buildMode = walk.dataset.buildGraph;
  const buildOnly = buildMode !== undefined;
  const showFrontier = walk.hasAttribute("data-frontier");
  const wrongTurn = walk.hasAttribute("data-wrong-turn");
  const counterexample = wrongTurn || (showFrontier && walk.dataset.frontierStart !== "medulla");
  const build = buildOnly ? walk : counterexample ? null : document.querySelector("#build-the-graph .graph-plot");
  const { add, pathThrough, project, toWorld } = walk.vectorSpace;
  const points = [...walk.vectorSpace.points];
  // Replay one seeded insertion order and entry point that illustrate the happy path.
  let seed = 42;
  const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32;
  for (let i = points.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [points[i], points[j]] = [points[j], points[i]];
  }
  if (walk.acornSources) {
    const sourceIndex = new Map(walk.vectorSpace.points.map((point, index) => [point, index]));
    walk.acornGraphSources = points.map((point) => walk.acornSources[sourceIndex.get(point)]);
  }
  const entry = Math.floor(random() * points.length);
  const distance = (a, b) => Math.hypot(...a.map((x, i) => x - b[i]));
  const neighbors = points.map(() => []);
  const buildEdges = build?.querySelector(".graph-edges");
  const walkEdges = buildOnly ? null : walk.querySelector(".graph-edges");
  const batches = buildEdges && buildMode !== "static" && [1, 2, 3].map((step) => add(buildEdges, "g", {
    "data-step": step, "data-reveal": step, "data-unrevealed": "",
  }));
  const id = (i) => i + 1;
  const thames = 0, seine = 34, rouen = 120, france = 8, paris = 49;
  const aliases = {
    [thames]: "Thames", [seine]: "Seine", [rouen]: "Rouen", [france]: "France",
    [paris]: "Paris", 5: "Medulla oblongata",
  };
  // Illustrative passages for the four nodes visited by this seeded walk.
  const passages = {
    6: "The medulla oblongata…",
    1: "The river Thames…",
    9: "A city in France…",
    50: "Paris is the capital…",
    35: "The river Seine…",
    121: "Rouen, on the Seine…",
  };
  function edge(parent, from, to, attrs = {}) {
    return add(parent, "path", {
      d: pathThrough([points[from], points[to]]), pathLength: 1, ...attrs,
    });
  }
  function link(i, j) {
    neighbors[i].push(j);
    neighbors[j].push(i);
    if (batches) {
      edge(batches[Math.floor(3 * i / points.length)], i, j, {
        "data-from": id(i), "data-to": id(j), style: `--edge-delay: ${i % 12 * 30}ms`,
      });
    } else if (buildEdges) {
      edge(buildEdges, i, j);
    }
    if (walkEdges) edge(walkEdges, i, j);
  }
  // In the counterexample, these nodes form a pocket with only one way in or out.
  const pocket = new Set(counterexample ? [seine, rouen] : []);
  for (const [i, point] of points.entries()) {
    if (pocket.has(i)) continue;
    const earlier = points.slice(0, i).map((p, j) => ({ j, distance: distance(p, point) }));
    const closest = earlier.filter(({ j }) => !pocket.has(j)).sort((a, b) => a.distance - b.distance);
    for (const { j } of closest.slice(0, 2)) link(i, j);
  }
  if (counterexample) {
    link(seine, thames);
    link(rouen, seine);
  }
  if (buildMode === "ram") {
    let entries = 0;
    walk.closest(".slide").querySelectorAll("[data-ram-entries]").forEach((label, step) => {
      if (step > 0) entries += 2 * batches[step - 1].childElementCount;
      label.textContent = entries;
    });
  }
  if (buildOnly) {
    if (walk.hasAttribute("data-acorn-hops")) {
      renderAcornHops(walk, neighbors, (node) => project(points[node]), edge, add);
    }
    return;
  }

  const query = toWorld([2.95, -.18, .1]);
  const scores = points.map((point) => 1 / (1 + distance(point, query)));
  const [qx, qy] = project(query);
  const queryGroup = walk.querySelector(".graph-query");
  add(queryGroup, "path", { d: `M${qx},${qy - 7} l7,7 -7,7 -7,-7 Z` });
  add(queryGroup, "text", { x: qx + 13, y: qy + 4 }).textContent = "Query";

  const trail = walk.querySelector(".graph-trail");
  const choices = walk.querySelector(".graph-choices");
  const scoreboard = walk.closest(".slide").querySelector(".graph-scoreboard");
  function html(parent, tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }
  function stepAttrs(step, expire = false) {
    return {
      "data-step": step, "data-reveal": step, ...(step ? { "data-unrevealed": "" } : {}),
      ...(expire ? { "data-until": step + 1 } : {}),
    };
  }
  function mark(parent, i, type, label, offset, anchor = "start") {
    const [x, y] = project(points[i]);
    add(parent, "circle", { class: type, cx: x, cy: y, r: label ? 6 : 3 });
    if (label) add(parent, "text", {
      class: type, x: x + (anchor === "end" ? -9 : 9), y: y + offset,
      "text-anchor": anchor,
    }).textContent = label;
  }
  const format = (i) => scores[i].toFixed(3);
  if (showFrontier) {
    if (walk.dataset.filterSource && !Number(walk.dataset.frontierSize)) renderFilteredFrontier();
    else renderFrontier();
    return;
  }
  let current = entry;
  for (let step = 0; ; step++) {
    const name = (i) => (wrongTurn && step > 0 ? aliases[i] : undefined) ?? `V${id(i)}`;
    const ranked = [...neighbors[current]].sort((a, b) => scores[b] - scores[a]);
    const best = ranked[0];
    const improves = scores[best] > scores[current];
    const layer = add(choices, "g", stepAttrs(step, improves || !wrongTurn));
    for (const candidate of ranked) {
      if (candidate === best && improves) continue;
      edge(layer, current, candidate, { class: "graph-candidate" });
      mark(layer, candidate, "graph-candidate");
    }
    if (improves) {
      edge(layer, current, best, { class: "graph-next" });
      mark(layer, best, "graph-next", name(best), 15);
      edge(trail, current, best, { class: "graph-hop", ...stepAttrs(step + 1) });
    }
    const passage = passages[id(current)] ?? name(current);
    const highInPlot = wrongTurn && pocket.has(current);
    mark(layer, current, "graph-current", passage,
      highInPlot ? 16 : -9, highInPlot || !improves ? "end" : "start");

    const panel = html(scoreboard, "div", "graph-stage");
    for (const [key, value] of Object.entries(stepAttrs(step, true))) panel.setAttribute(key, value);
    const heading = step === 0 ? "Random entry" : improves ? `Hop ${step}` : "No better neighbor";
    const outcome = wrongTurn ? "Wrong result: Rouen" : "Best match in this example";
    panel.dataset.event = `${heading}: ${passage} scores ${format(current)}. ` +
      (improves ? `Best neighbor: ${name(best)}, ${format(best)}.` : outcome);
    html(panel, "p", "graph-stage-heading", heading);
    const currentRow = html(panel, "p", "graph-score-current");
    currentRow.dataset.currentScore = scores[current];
    html(currentRow, "span", "", passage);
    html(currentRow, "strong", "", format(current));
    html(panel, "p", "graph-score-label", "Linked neighbors · query score");
    const list = html(panel, "ol", "graph-score-list");
    for (const candidate of ranked) {
      const row = html(list, "li", candidate === best && improves ? "graph-winner" : "");
      row.dataset.neighborScore = scores[candidate];
      html(row, "span", "", name(candidate));
      html(row, "span", "graph-score-bar").style.setProperty("--score", `${scores[candidate] * 100}%`);
      html(row, "strong", "", format(candidate));
    }
    html(panel, "p", "graph-decision", improves ? `Next → ${name(best)}` : outcome);
    if (!improves) {
      if (wrongTurn) {
        const attrs = stepAttrs(step + 1);
        const missed = add(choices, "g", { class: "graph-missed", ...attrs });
        edge(missed, thames, france);
        edge(missed, france, paris);
        mark(missed, thames, "graph-alternate", "Thames", 16, "end");
        mark(missed, france, "graph-alternate", "A city in France…", 16);
        mark(missed, paris, "graph-alternate", "Paris", 9);

        const recap = html(scoreboard, "div", "graph-stage");
        for (const [key, value] of Object.entries(attrs)) recap.setAttribute(key, value);
        recap.dataset.event = "The lower-scoring branch from the Thames led to Paris, a better match than Rouen.";
        html(recap, "p", "graph-stage-heading", "The branch greedy skipped");
        const comparison = html(recap, "div", "graph-comparison");
        for (const [node, text] of [[rouen, "Returned · Rouen"], [paris, "Better match · Paris"]]) {
          const result = html(comparison, "p", "graph-score-current");
          if (node === paris) result.dataset.missedScore = scores[paris];
          html(result, "span", "", text);
          html(result, "strong", "", format(node));
        }
      }
      break;
    }
    current = best;
  }

  function renderFilteredFrontier() {
    const filterSource = walk.dataset.filterSource;
    const name = (node) => aliases[node] ?? `V${id(node)}`;
    const sourceLabels = {
      tourist: "Tourist info",
      history: "Historical article",
      news: "News article",
    };
    const limit = 2;
    const collected = neighbors[thames].filter((node) => node !== thames)
      .sort((a, b) => scores[b] - scores[a]).slice(0, limit);
    const rejected = collected.filter((node) => walk.acornSources[node] !== filterSource);
    const retained = collected.filter((node) => walk.acornSources[node] === filterSource);

    function markSource(layer, node, type, withCross = false) {
      const source = walk.acornSources[node];
      mark(layer, node, `${type} acorn-source-${source}`, name(node), 15);
      if (!withCross) return;
      const [x, y] = project(points[node]);
      add(layer, "path", {
        class: "acorn-reject-x",
        d: `M${x - 5},${y - 5} L${x + 5},${y + 5} M${x + 5},${y - 5} L${x - 5},${y + 5}`,
      });
    }

    function sourceRow(parent, node, status) {
      const source = walk.acornSources[node];
      const row = html(parent, "li", status === "Discarded" ? "acorn-rejected-row" : "");
      html(row, "b", "", name(node));
      html(row, "span", `acorn-source-label acorn-source-${source}`, sourceLabels[source]);
      html(row, "strong", "", status);
    }

    function showGraph(step, phase) {
      const attrs = stepAttrs(step, true);
      const layer = add(choices, "g", { class: "frontier-layer acorn-filter-layer", ...attrs });
      if (phase !== "seed") {
        for (const node of collected) {
          edge(layer, thames, node, {
            class: phase === "discard" ? "acorn-filter-rejected-link" : "frontier-new-link",
          });
        }
      }
      const entryName = name(thames);
      mark(layer, thames, phase === "seed" ? "frontier-waiting-node" : "graph-current", entryName, -9);
      if (phase !== "seed") {
        for (const node of collected) {
          markSource(layer, node, phase === "discard"
            ? "frontier-new-node acorn-rejected-node"
            : "frontier-new-node", phase === "discard");
        }
      }
    }

    function showPanel(step, phase) {
      const attrs = stepAttrs(step, true);
      const panel = html(scoreboard, "div", "graph-stage frontier-stage acorn-filter-stage");
      for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
      const heading = phase === "seed" ? "Seed with Thames"
        : phase === "collect" ? "Explore Thames" : `Apply source:${filterSource}`;
      html(panel, "p", "graph-stage-heading", heading);
      html(panel, "p", "graph-score-label", phase === "seed" ? "Frontier · front to back"
        : phase === "collect" ? "Collected · before filter" : "Frontier · after filter");
      const queue = html(panel, "ol", "frontier-queue acorn-filter-queue");
      if (phase === "seed") {
        sourceRow(queue, thames, "Next");
      } else if (phase === "collect") {
        collected.forEach((node) => sourceRow(queue, node, "Collected"));
      } else {
        if (retained.length) retained.forEach((node) => sourceRow(queue, node, "Kept"));
        else html(queue, "li", "acorn-empty", "Empty · 0 eligible candidates");
        html(panel, "p", "acorn-discard-label", "Discarded by filter");
        const discarded = html(panel, "ul", "frontier-queue acorn-discard-list");
        rejected.forEach((node) => sourceRow(discarded, node, "Discarded"));
      }
      const outcome = phase === "seed" ? "Start with one candidate."
        : phase === "collect" ? `Collect ${collected.length} neighbors before filtering.`
          : `Discard ${rejected.length} of ${collected.length} · no candidates left to expand.`;
      html(panel, "p", "graph-decision", outcome);
      panel.dataset.event = `${heading}. ${outcome}`;
    }

    showGraph(0, "seed");
    showPanel(0, "seed");
    showGraph(1, "collect");
    showPanel(1, "collect");
    showGraph(2, "discard");
    showPanel(2, "discard");
  }

  function renderFrontier() {
    const landmarks = {
      86: { label: "Lyon" },
      99: { label: "Montmartre", offset: 12, anchor: "end" },
      87: { label: "Louvre", offset: -9, anchor: "end" },
    };
    const label = (i) => landmarks[id(i)]?.label ?? aliases[i];
    const name = (i) => label(i) ?? `V${id(i)}`;
    const beamLimit = Number(walk.dataset.frontierSize);
    if (beamLimit > 0) {
      renderBoundedFrontier(beamLimit);
      return;
    }
    const limit = 2;
    const start = walk.dataset.frontierStart === "medulla" ? 5 : thames;
    const queue = [start];
    const seen = new Set(queue);
    const discovered = [];

    function showStep(step, expanded, added) {
      const attrs = stepAttrs(step, true);
      const layer = add(choices, "g", { class: "frontier-layer", ...attrs });
      for (const [from, to] of discovered) {
        const status = added.includes(to) ? "frontier-new-link" : "frontier-known-link";
        edge(layer, from, to, { class: status });
      }
      for (const candidate of queue) {
        const status = added.includes(candidate) ? "frontier-new-node" : "frontier-waiting-node";
        const high = pocket.has(candidate);
        const { offset = high ? 16 : 15, anchor = high ? "end" : "start" } = landmarks[id(candidate)] ?? {};
        mark(layer, candidate, status, label(candidate), offset, anchor);
      }
      if (expanded !== undefined) {
        const high = pocket.has(expanded);
        mark(layer, expanded, "graph-current", name(expanded), high ? 16 : -9, high ? "end" : "start");
      }

      const panel = html(scoreboard, "div", "graph-stage frontier-stage");
      for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
      const heading = expanded === undefined ? `Seed with ${name(start)}` : `Explore ${name(expanded)}`;
      const next = html(panel, "p", "graph-stage-heading", heading);
      if (expanded !== undefined) next.dataset.expanded = name(expanded);
      html(panel, "p", "graph-score-label", "Frontier · front to back");
      const list = html(panel, "ol", "frontier-queue");
      for (const [position, node] of queue.entries()) {
        const isNew = added.includes(node);
        const row = html(list, "li", isNew ? "frontier-added" : "");
        html(row, "b", "", name(node));
        html(row, "span", "frontier-position", isNew ? "New" : position === 0 ? "Next" : "");
        html(row, "strong", "", format(node));
      }
      const outcome = expanded === undefined ? "Start with one candidate"
        : expanded === paris && start === thames ? "Best match: Paris"
          : expanded === paris ? `Best match: Paris · append ${added.length} to the back`
            : added.length ? `Append ${added.length} to the back` : "No new neighbors";
      html(panel, "p", "graph-decision", outcome);
      panel.dataset.event = `${heading}. ${outcome}. Frontier: ${queue.map(name).join(", ")}.`;
    }

    showStep(0, undefined, []);
    for (let step = 1; queue.length; step++) {
      const expanded = queue.shift();
      const added = neighbors[expanded].filter((node) => !seen.has(node))
        .sort((a, b) => scores[b] - scores[a]).slice(0, limit);
      for (const node of added) {
        seen.add(node);
        queue.push(node);
        discovered.push([expanded, node]);
      }
      showStep(step, expanded, added);
      // This storyboard stops when it reaches the intended match.
      if (expanded === paris) break;
    }

    function renderBoundedFrontier(maxSize) {
      const start = walk.dataset.frontierStart === "medulla" ? 5 : thames;
      const filterSource = walk.dataset.filterSource;
      const animateQueue = walk.hasAttribute("data-frontier-animate");
      const sourceLabels = {
        tourist: "Tourist info",
        history: "Historical article",
        news: "News article",
      };
      const sourceFor = (node) => walk.acornGraphSources?.[node];
      const passages = [
        "Old streets meet river", "Visitors cross stone bridges", "Quiet gardens bloom nearby",
        "Artists gather beside river", "Market stalls open daily", "Ancient walls shelter cafés",
        "Museum rooms hold paintings", "Tourists follow narrow lanes", "Boats pass under bridges",
        "Local guides share stories", "Historic towers frame skylines", "Bookshops line the river",
        "Squares fill at noon", "Stone steps climb uphill", "Old maps reveal routes",
        "Sculptures decorate public gardens", "Bakers open before dawn", "Riverside paths welcome cyclists",
        "Bridge arches reflect sunlight", "Travelers pause for photos", "Cathedral bells mark noon",
        "Gallery walls display portraits", "Ferries cross the river", "Historic homes face courtyards",
        "Cafés spill onto sidewalks", "Avenue trees shade benches", "Local archives preserve letters",
        "Evening lights outline bridges", "Public markets sell flowers", "Narrow alleys hide courtyards",
        "Museum gardens open daily",
      ];
      const passageOverrides = {
        [thames]: "Thames runs through London",
        [france]: "Capital city in France",
        [paris]: "Paris is the capital",
        [seine]: "Seine flows beneath bridges",
        [rouen]: "Rouen rests beside river",
        3: "Narrow lanes reach river",
        5: "Medulla controls breathing",
        10: "Visitors browse museum rooms",
        37: "Quiet gardens bloom nearby",
        85: "Lyon welcomes Rhône-side visitors",
        86: "Louvre displays famous art",
        93: "Artists paint riverside scenes",
        97: "Stone bridges frame skyline",
        98: "Montmartre artists fill streets",
        122: "Curators preserve ancient maps",
        136: "Market stalls open daily",
      };
      const passage = (node) => passageOverrides[node] ?? passages[(node * 7) % passages.length];
      if (walk.hasAttribute("data-acorn-demo")) {
        renderAcornReplay({
          start, maxSize, neighbors, scores, sourceFor, filterSource, passage,
          choices, scoreboard, add, edge, mark, html, stepAttrs, format,
        });
        return;
      }
      const expansionLimit = 2;
      const frontier = [{ node: start, score: scores[start], expanded: false }];
      const seen = new Set([start]);
      const discovered = [];

      function showBeamStep(step, expanded, incoming, dropped, evicted = []) {
        const attrs = stepAttrs(step, true);
        const next = frontier.find((candidate) => !candidate.expanded)?.node;
        const done = next === undefined;
        const layer = add(choices, "g", {
          class: `frontier-layer beam5-layer${filterSource ? " acorn-filter-layer" : ""}`, ...attrs,
        });
        for (const [from, to] of discovered) {
          edge(layer, from, to, {
            class: incoming.includes(to) ? "frontier-new-link" : "frontier-known-link",
          });
        }
        for (const candidate of frontier) {
          const type = candidate.expanded ? "graph-candidate"
            : incoming.includes(candidate.node) ? "frontier-new-node" : "frontier-waiting-node";
          const sourceClass = filterSource ? ` acorn-source-${sourceFor(candidate.node)}` : "";
          mark(layer, candidate.node, `${type}${sourceClass}`);
        }
        if (filterSource) {
          for (const node of dropped) mark(layer, node, `graph-candidate acorn-source-${sourceFor(node)}`);
        }
        if (expanded !== undefined) {
          mark(layer, expanded, "graph-current", passage(expanded), -9);
        }

        const panel = html(scoreboard, "div",
          `graph-stage frontier-stage beam5-stage${filterSource ? " acorn-beam-stage" : ""}`);
        for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
        const heading = expanded === undefined ? `Seed · ${passage(start)}` : `Expand · ${passage(expanded)}`;
        const title = html(panel, "p", "graph-stage-heading", heading);
        if (expanded !== undefined) title.dataset.expanded = passage(expanded);
        html(panel, "p", "graph-score-label", filterSource
          ? `Top ${maxSize} · score order · filter source:${filterSource}`
          : `Top ${maxSize} · highest score first`);
        const list = html(panel, "ol", `frontier-queue beam5-queue${filterSource ? " acorn-beam-queue" : ""}`);
        for (const candidate of frontier) {
          const isNext = candidate.node === next;
          const isNew = incoming.includes(candidate.node);
          const rowClass = [
            isNext ? "beam5-next" : candidate.expanded ? "beam5-expanded" : isNew && !animateQueue ? "frontier-added" : "",
            animateQueue && isNew ? "beam5-arrival" : "",
            filterSource && sourceFor(candidate.node) === filterSource ? "acorn-beam-match" : "",
          ].filter(Boolean).join(" ");
          const row = html(list, "li", rowClass);
          if (filterSource) {
            const document = html(row, "span", "acorn-beam-document");
            html(document, "b", "", passage(candidate.node));
            const source = sourceFor(candidate.node);
            const matchLabel = source === filterSource ? " · matches" : "";
            html(document, "span", `acorn-source-label acorn-source-${source}`,
              `${sourceLabels[source]}${matchLabel}`);
          } else {
            html(row, "b", "", passage(candidate.node));
          }
          html(row, "span", "frontier-position", isNext ? "Next"
            : candidate.expanded ? "Done" : isNew ? "New" : "");
          html(row, "strong", "", format(candidate.node));
        }
        if (animateQueue && evicted.length) {
          html(panel, "p", "beam5-drop-label", "Dropped · lowest scores");
          const departures = html(panel, "ul", "beam5-departures");
          for (const { node } of evicted) {
            const row = html(departures, "li", "beam5-departure");
            html(row, "b", "", passage(node));
            html(row, "strong", "", format(node));
          }
        }
        if (filterSource && dropped.length) {
          const eviction = html(panel, "p", "beam5-drop");
          eviction.dataset.step = step;
          eviction.dataset.reveal = step;
          if (step) eviction.setAttribute("data-unrevealed", "");
          const leastSimilar = dropped.reduce((lowest, node) =>
            scores[node] < scores[lowest] ? node : lowest, dropped[0]);
          html(eviction, "span", "beam5-drop-mark", "↘");
          html(eviction, "span", "", "Least similar fell out:");
          html(eviction, "strong", "", passage(leastSimilar));
        }
        const matches = filterSource && done
          ? frontier.filter((candidate) => sourceFor(candidate.node) === filterSource) : [];
        if (filterSource && done) {
          const results = html(panel, "div", "acorn-beam-result");
          html(results, "p", "acorn-beam-result-count",
            `Filter source:${filterSource} · ${matches.length} of ${frontier.length} eligible`);
          matches.forEach((candidate) => {
            html(results, "p", "acorn-beam-result-item", passage(candidate.node));
          });
        }
        let outcome;
        if (expanded === undefined) outcome = `Start with one candidate · ef_search = ${maxSize}`;
        else if (done && filterSource) outcome = `Done · ${matches.length} of ${frontier.length} match source:${filterSource}`;
        else if (done) outcome = `Done · all candidates in the top ${maxSize} are expanded`;
        else {
          outcome = `${animateQueue ? "Consider" : "Append"} up to ${expansionLimit} · keep the top ${maxSize}`;
          if (dropped.length && !animateQueue) outcome += ` · drop ${dropped.length} below rank ${maxSize}`;
        }
        html(panel, "p", "graph-decision", outcome);
        const discarded = dropped.length ? ` Dropped: ${dropped.map(passage).join("; ")}.` : "";
        panel.dataset.event = `${heading}. ${outcome}.${discarded}`;
      }

      showBeamStep(0, undefined, [], []);
      for (let step = 1; ; step++) {
        frontier.sort((a, b) => b.score - a.score || a.node - b.node);
        const winner = frontier.find((candidate) => !candidate.expanded);
        if (!winner) break;
        winner.expanded = true;
        const added = neighbors[winner.node].filter((node) => !seen.has(node))
          .sort((a, b) => scores[b] - scores[a]).slice(0, expansionLimit);
        for (const node of added) {
          seen.add(node);
          discovered.push([winner.node, node]);
        }
        const ranked = [...frontier, ...added.map((node) => ({
          node, score: scores[node], expanded: false,
        }))].sort((a, b) => b.score - a.score || a.node - b.node);
        const dropped = ranked.slice(maxSize).map((candidate) => candidate.node);
        const evicted = animateQueue ? frontier.filter(({ node }) => dropped.includes(node)) : [];
        frontier.splice(0, frontier.length, ...ranked.slice(0, maxSize));
        showBeamStep(step, winner.node, added, dropped, evicted);
      }
    }
  }
});

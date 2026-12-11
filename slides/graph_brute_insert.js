(() => {
  const slide = document.querySelector("#brute-force-insertion");
  const plot = slide.querySelector(".brute-insert-plot");
  const { points, add, project, toWorld } = plot.vectorSpace;
  const scans = plot.querySelector(".brute-comparisons");
  const seed = plot.querySelector(".brute-cursor");
  const origin = seed.transform.baseVal.getItem(0).matrix;
  const scoreboard = slide.querySelector(".brute-scoreboard");
  const burstCount = 3;
  const interval = 32;
  const query = toWorld([2.55, -.12, .05]);
  const distance = (point) => Math.hypot(...point.map((value, i) => value - query[i]));
  const nearest = points.reduce((best, point) => distance(point) < distance(best) ? point : best);
  const hover = ([x, y]) => [x, y - 11];
  const keyframes = [];
  let cursor = [origin.e, origin.f];

  function text(parent, tag, className, content) {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = content;
    parent.append(element);
    return element;
  }

  for (let step = 0; step <= burstCount; step++) {
    const start = Math.floor((step - 1) * points.length / burstCount);
    const end = Math.floor(step * points.length / burstCount);
    const attrs = {
      "data-step": step, "data-reveal": step, ...(step ? { "data-unrevealed": "" } : {}),
    };
    if (step > 0) {
      const burst = add(scans, "g", { class: "brute-burst", ...attrs });
      const stops = [cursor];
      for (let i = start; i < end; i++) {
        const point = project(points[i]);
        const [cx, cy] = point;
        const style = `--flash-delay: ${stops.length * interval}ms`;
        add(burst, "circle", { cx, cy, r: 6, class: "brute-pulse", style });
        add(burst, "circle", { cx, cy, r: 2.3, class: "brute-checked", "data-compared-node": i, style });
        stops.push(hover(point));
      }
      if (step === burstCount) {
        const [cx, cy] = project(nearest);
        stops.push(hover([cx, cy]));
        const winner = add(burst, "g", { class: "brute-best" });
        add(winner, "circle", { cx, cy, r: 7 });
        add(winner, "text", { x: cx + 10, y: cy + 15 }).textContent = "Nearest found";
      }
      cursor = stops.at(-1);
      const duration = (stops.length - 1) * interval;
      burst.style.setProperty("--scan-duration", `${duration}ms`);
      const motion = `brute-hop-${step}`;
      const frames = stops.map(([x, y], i) =>
        `${100 * i / (stops.length - 1)}% { transform: translate(${x}px, ${y}px); }`);
      keyframes.push(`@keyframes ${motion} { ${frames.join(" ")} }`);
      const marker = seed.cloneNode(true);
      for (const [key, value] of Object.entries(attrs)) marker.setAttribute(key, value);
      if (step < burstCount) marker.dataset.until = step + 1;
      else delete marker.dataset.until;
      marker.setAttribute("transform", `translate(${cursor.join(" ")})`);
      marker.style.setProperty("--scan-duration", `${duration}ms`);
      marker.style.setProperty("--scan-motion", motion);
      plot.append(marker);
    }

    const panel = text(scoreboard, "div", "graph-stage", "");
    for (const [key, value] of Object.entries(attrs)) panel.setAttribute(key, value);
    if (step < burstCount) panel.dataset.until = step + 1;
    panel.dataset.event = `${end} of ${points.length} comparisons. ` +
      (step === burstCount ? "Brute force scores every existing vector for each insert." : "No graph links are used.");
    text(panel, "p", "graph-stage-heading", "Vectors compared");
    const count = text(panel, "p", "brute-counter", "");
    text(count, "strong", "", end).dataset.comparisonCount = "";
    text(count, "span", "", ` / ${points.length}`);
    const meter = text(panel, "div", "brute-meter", "");
    meter.setAttribute("aria-hidden", "true");
    meter.style.setProperty("--scanned", `${100 * end / points.length}%`);
    text(panel, "p", "graph-decision", step === burstCount ? "N comparisons per insert" : "Compare with every existing node");
  }
  // Keep the hops in CSS so the deck's pause and reduced-motion behavior still applies.
  text(document.head, "style", "", keyframes.join("\n"));
})();

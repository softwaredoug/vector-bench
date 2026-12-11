(() => {
  const plot = document.querySelector(".hnsw-plot");
  const { points, project, pathThrough, add } = plot.vectorSpace;
  const guides = plot.querySelector(".hnsw-guides");
  const probes = plot.querySelector(".hnsw-probes");
  const shortcuts = plot.querySelector(".hnsw-shortcuts");
  const base = plot.querySelector(".hnsw-base").transform.baseVal.consolidate().matrix;
  // Choose a small, spread-out subset of the very same document vectors.
  const selected = [109, 117, 75, 126, 76, 38, 138].map((i) => points[i]);
  const upper = (point) => {
    const [x, y] = project(point);
    return [x, y * base.d + 10];
  };
  for (const [i, point] of selected.entries()) {
    const [x, top] = upper(point);
    const bottom = top - 10 + base.f;
    add(guides, "line", { x1: x, y1: top, x2: x, y2: bottom });
    add(guides, "circle", { cx: x, cy: bottom, r: 4.5 });
    add(probes, "circle", { cx: x, cy: top, r: 5.5 });
    // This illustrative route spans the cloud without using the existing links.
    if (i > 0) {
      const prev = selected[i - 1];
      const [px, py] = upper(prev);
      add(shortcuts, "path", {
        d: `M${px},${py} L${x},${top}`,
        pathLength: 1,
        style: `--shortcut-delay: ${(i - 1) * 105}ms`,
        "data-base-pair": pathThrough([prev, point]).slice(1).split(" L").sort().join("|"),
      });
    }
  }
})();

(() => {
  const cars = document.querySelectorAll(".roadmap-car[data-drive]");
  const animations = [];
  for (const car of cars) {
    const route = document.getElementById(car.dataset.drive);
    const length = route.getTotalLength();
    const name = `drive-${route.id}`;
    const frames = Array.from({ length: 21 }, (_, i) => {
      const { x, y } = route.getPointAtLength(length * i / 20);
      return `${i * 5}% { transform: translate(${x}px, ${y}px); }`;
    });
    animations.push(`@keyframes ${name} { ${frames.join(" ")} }`);
    car.style.setProperty("--roadmap-drive", name);
  }
  const style = document.createElement("style");
  style.textContent = animations.join("\n");
  document.head.append(style);
})();

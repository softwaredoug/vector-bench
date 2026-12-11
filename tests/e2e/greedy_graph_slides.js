// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  const response = await page.goto("http://localhost:8000/slides/greedy_graph.html");
  check(response.ok(), "The greedy graph deck should load");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const back = page.getByRole("button", { name: "Previous animation step" });
  const build = page.locator("#build-the-graph");
  const visibleEdges = () => build.locator(".graph-edges path:visible").count();
  check(await page.getByRole("button", { name: "Play animation" }).isVisible(), "Start paused");
  check(await visibleEdges() === 0, "Start with an unconnected cloud");
  let edges = 0;
  while (await forward.isEnabled()) {
    await forward.click();
    const next = await visibleEdges();
    check(next > edges, "Each build step should add links");
    edges = next;
  }
  const connected = await build.locator(".graph-edges path").evaluateAll((links) => {
    const reached = new Set(["1"]);
    // Each new vector links to at least one earlier vector.
    for (const { dataset: { from, to } } of links) if (reached.has(to)) reached.add(from);
    return reached.size;
  });
  check(connected === await build.locator(".pca-cloud circle").count(), "Every vector joins the graph");
  await back.click();
  check(await visibleEdges() < edges, "Rewind removes the last batch of links");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#walk-the-graph", "Navigation updates the slide anchor");
  const walk = page.locator("#walk-the-graph");
  const current = walk.locator("[data-current-score]:visible");
  const passages = ["The medulla oblongata…", "The river Thames…", "A city in France…", "Paris is the capital…"];
  const checkPassage = async (hop) => {
    const label = walk.locator("text.graph-current:visible");
    check(await label.textContent() === passages[hop], "Label the current vector with its passage");
    check((await current.textContent()).includes(passages[hop]), "Show the same passage beside its query score");
  };
  let score = Number(await current.getAttribute("data-current-score"));
  let hops = 0;
  await checkPassage(hops);
  const candidates = walk.locator("[data-neighbor-score]:visible");
  while (await forward.isEnabled()) {
    const best = await candidates.evaluateAll((rows) =>
      Math.max(...rows.map((row) => Number(row.dataset.neighborScore))));
    await forward.click();
    const next = Number(await current.getAttribute("data-current-score"));
    if (best > score) {
      check(next === best, "Follow the highest-scoring neighbor");
      hops++;
    } else {
      check(next === score && await forward.isDisabled(), "Stop when no neighbor improves the score");
    }
    score = next;
    await checkPassage(hops);
  }
  check(hops >= 3, "Show several improving hops before stopping");
  check(await walk.locator(".graph-hop:visible").count() === hops, "Keep each successful hop in the diagram");
  check(await walk.getByText("Best match in this example", { exact: true }).isVisible(), "Show the happy-path result");
  await back.click();
  check(await walk.getByText("Best match in this example", { exact: true }).isHidden(), "Rewind the result");
  await page.getByRole("button", { name: "Next slide" }).click();
  check(await page.getByText("GraphIndex.index · exps/greedy_graph.py · sketch").isVisible(), "Diagrams precede the code");
}

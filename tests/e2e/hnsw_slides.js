// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  await page.emulateMedia({ reducedMotion: "reduce" });
  const response = await page.goto(`http://localhost:8000/slides/hnsw.html?e2e=${Date.now()}`);
  check(response.ok(), "The HNSW deck should load");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const back = page.getByRole("button", { name: "Previous animation step" });
  const first = page.locator("#add-a-shortcut-layer");
  const base = first.locator(".graph-edges path");
  const probes = first.locator(".hnsw-probes circle:visible");
  const shortcuts = first.locator(".hnsw-shortcuts path:visible");
  const baseLinks = await base.count();
  check(baseLinks > 100 && await probes.count() === 0, "Start with the existing graph and no upper layer");
  check(await page.getByRole("button", { name: "Play animation" }).isVisible(), "Start paused");

  await forward.click();
  const count = await probes.count();
  const cloud = await first.locator(".pca-cloud circle").count();
  check(count > 1 && count < cloud / 4, "Promote a sparse subset");
  check(await first.locator(".hnsw-guides:not([data-unrevealed]) line").count() === count,
    "Match each probe to its base node");
  check(await shortcuts.count() === 0, "Show the probes before linking them");

  await forward.click();
  check(await base.count() === baseLinks, "Keep the original graph intact");
  check(await shortcuts.count() === count - 1, "Draw a sparse second graph");
  const newLinks = await shortcuts.evaluateAll((links) =>
    links.every((link) => ![...link.closest(".slide").querySelectorAll(".graph-edges path")].some((base) => {
      const key = (path) => path.getAttribute("d").slice(1).split(" L").sort().join("|");
      return key(base) === link.dataset.basePair;
    })));
  check(newLinks, "Shortcuts link nodes that are not directly linked on the base graph");
  await back.click();
  check(await shortcuts.count() === 0 && await base.count() === baseLinks, "Rewind the shortcuts only");

  const next = page.getByRole("button", { name: "Next slide" });
  check(await next.isEnabled(), "Follow the upper graph with the roadmap analogy");
  await next.click();
  check(new URL(page.url()).hash === "#interstate-and-surface-roads", "Open the roadmap slide");
  const map = page.locator("#interstate-and-surface-roads");
  const region = map.locator(".roadmap-region");
  const neighborhood = map.locator(".roadmap-neighborhood");
  check(await map.getByText("Seattle", { exact: true }).isVisible()
    && await map.getByText("Portland", { exact: true }).isVisible(), "Start with two cities on the map");
  check(await region.getByText("Denver", { exact: true }).isVisible()
    && await region.locator(".roadmap-states path").count() >= 10, "Show the Western US and its major cities");
  const connectedCities = await region.evaluate((map) => {
    const names = [...map.querySelectorAll(".roadmap-cities text, .roadmap-junctions text")]
      .map((label) => label.textContent);
    const routes = [...map.querySelectorAll(".roadmap-network [data-cities]")]
      .map((route) => route.dataset.cities.split("|"));
    const reached = new Set(["Seattle"]);
    let size;
    do {
      size = reached.size;
      for (const stops of routes) {
        if (stops.some((city) => reached.has(city))) stops.forEach((city) => reached.add(city));
      }
    } while (size !== reached.size);
    return names.every((name) => reached.has(name));
  });
  check(connectedCities, "Every overview city connects to the interstate network from the start");
  const car = map.locator(".roadmap-car:visible");
  const carPosition = () => car.getAttribute("transform");
  const startingPosition = await carPosition();
  const interstate = map.locator(".roadmap-interstate");
  const local = map.locator(".roadmap-local");
  check(await interstate.isHidden() && await local.isHidden(), "Start before highlighting the route");
  await forward.click();
  check(await interstate.isVisible() && await local.isHidden(), "Take the interstate first");
  const highwayArrival = await carPosition();
  check(highwayArrival !== startingPosition, "Drive from Seattle to Portland");
  await forward.click();
  check(await region.isHidden() && await neighborhood.isVisible() && await local.isVisible(),
    "Zoom from the Western US to Portland’s local streets");
  check(await neighborhood.getByText("Pearl District", { exact: true }).isVisible(), "Name the neighborhood");
  check(await carPosition() !== highwayArrival, "Carry the car into the neighborhood");
  check(await map.getByText("Powell’s Books", { exact: true }).isVisible(), "Reach the exact destination");
  await back.click();
  check(await local.isHidden() && await interstate.isVisible(), "Rewind only the local leg");

  check(await next.isEnabled(), "Follow the roadmap with HNSW insertion");
  await next.click();
  check(new URL(page.url()).hash === "#walk-the-upper-graph", "Open the upper insertion walk");
  const upper = page.locator("#walk-the-upper-graph");
  const upperFront = () => upper.locator(".graph-stage:visible .frontier-queue li b").textContent();
  for (const probe of ["Thames", "Seine", "Louvre"]) {
    check(await upperFront() === probe, `Keep ${probe} as the best upper candidate`);
    check(await upper.locator(".hnsw-upper-steps [data-upper-host]:visible").getAttribute("data-upper-host") === probe,
      "Move the query through upper probes");
    await forward.click();
  }
  const handoff = await upper.locator("[data-handoff]:visible").getAttribute("data-handoff");
  check(handoff === "Louvre", "Choose the base-layer entry without adding any links");
  check(await upper.locator(".insert-link").count() === 0, "Don't insert while walking the upper graph");

  await next.click();
  check(new URL(page.url()).hash === "#insert-from-a-better-entry", "Open the lower insertion walk");
  const lower = page.locator("#insert-from-a-better-entry");
  check(await lower.locator(".insert-stage:visible .frontier-queue li b").textContent() === handoff,
    "Seed the lower frontier with the same node");
  while (await forward.isEnabled()) {
    check(await lower.locator(".insert-link:visible").count() === 0, "Search the lower graph before linking");
    await forward.click();
  }
  const links = await lower.locator(".insert-link:visible").evaluateAll((paths) =>
    paths.map((path) => path.dataset.neighbor));
  check(links.join() === "Montmartre,Louvre,Lyon", "Attach the new node to the three best base candidates");

  check(await next.isEnabled(), "Follow the lower insertion with a promotion slide");
  await next.click();
  check(new URL(page.url()).hash === "#promote-a-new-node", "Open the promotion slide");
  const promotion = page.locator("#promote-a-new-node");
  const baseLinksAfterInsert = await promotion.locator(".insert-link:visible").evaluateAll((paths) =>
    paths.map((path) => path.dataset.neighbor));
  const lifted = promotion.locator(".hnsw-lift");
  const upperLink = promotion.locator(".hnsw-promoted-link");
  check(baseLinksAfterInsert.join() === links.join() && await lifted.isHidden(), "Keep the completed base insertion");
  await forward.click();
  check(await promotion.getByText("7% < 10%", { exact: true }).isVisible() && await lifted.isHidden(),
    "Show the successful draw before promotion");
  await forward.click();
  check(await lifted.isVisible() && await upperLink.isVisible(), "Show the new node and link in the upper graph");
  check(await upperLink.getAttribute("data-neighbor") === handoff, "Connect to the best upper probe");
  await back.click();
  check(await lifted.isHidden() && await promotion.locator(".insert-link:visible").count() === 3,
    "Rewind the upper insertion without undoing the base insertion");

  check(await next.isEnabled(), "Follow promotion with a complete query");
  await next.click();
  check(new URL(page.url()).hash === "#search-both-layers", "Open the final search slide");
  const search = page.locator("#search-both-layers");
  const query = search.locator(".hnsw-query-marker:visible");
  check(await search.locator(".hnsw-lift:visible").count() === 1, "Start with Paris museums already promoted");
  const route = [];
  while (await query.getAttribute("data-layer") === "upper") {
    route.push(await query.getAttribute("data-host"));
    await forward.click();
  }
  check(route.join() === "Thames,Seine,Louvre,Paris museums", "Walk the upper graph to the promoted node");
  check(await query.getAttribute("data-host") === route.at(-1), "Drop to the same document in the base graph");
  while (await forward.isEnabled()) await forward.click();
  check(await search.getByText("Top hit: Montmartre", { exact: true }).isVisible(),
    "Refine below and find the match that is absent upstairs");
  check(await search.locator(".insert-link:visible").count() === 3, "Leave the index unchanged");

  check(await page.locator(".slide").count() === 9, "Put three annotated code slides after all six visuals");
  for (const [anchor, phrase] of [
    ["add-probes", "random.random() < 0.1"],
    ["connect-probes", "probe_adjacencies[best_index].append"],
    ["search-upper-then-base", "start_indices=start_indices"],
  ]) {
    check(await next.isEnabled(), "Continue from the visual story into the code");
    await next.click();
    check(new URL(page.url()).hash === `#${anchor}`, `Open ${anchor}`);
    const codeSlide = page.locator(`#${anchor}`);
    check(await codeSlide.locator(".callout-code pre:visible").count() === 3,
      "Show annotated code blocks");
    check((await codeSlide.locator("pre code").allInnerTexts()).join("\n").includes(phrase),
      `Explain ${phrase}`);
  }
}

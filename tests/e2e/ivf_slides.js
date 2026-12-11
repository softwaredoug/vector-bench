// Run with Playwright's browser_run_code_unsafe while serving the repository on port 8765.
async (page) => {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const next = page.getByRole("button", { name: "Next animation step" });
  const back = page.getByRole("button", { name: "Previous animation step" });
  const jump = page.getByRole("combobox", { name: "Jump to slide" });
  const visible = (selector) => page.locator(selector).filter({ visible: true });
  const assert = (condition, message) => { if (!condition) throw new Error(message); };

  await page.goto("http://127.0.0.1:8765/slides/");
  await page.getByRole("link", { name: "Inverted-file (IVF) clustering" }).click();
  await page.waitForURL("**/ivf.html#ivf-train");
  assert(await back.isDisabled(), "Training should start paused at the first step");
  assert(await page.getByRole("button", { name: "Play animation" }).isVisible(), "Animation should not autoplay");
  await next.click();
  assert(await visible("#ivf-train .ivf-centroid").count() === 3, "Show three seed centers");
  await next.click();
  assert(await visible("#ivf-train .ivf-dot").count() === 144, "Assign every point in the shared cloud");
  const startingCenters = await visible("#ivf-train .ivf-centroid").evaluateAll((nodes) =>
    nodes.map((node) => node.getAttribute("transform")));
  await next.click();
  const movedCenters = await visible("#ivf-train .ivf-centroid").evaluateAll((nodes) =>
    nodes.map((node) => node.getAttribute("transform")));
  assert(movedCenters.length === 3 && movedCenters.some((center, i) => center !== startingCenters[i]),
    "Recompute the centers from their assigned points");

  await jump.selectOption("ivf-partition");
  await next.click();
  assert(await visible("#ivf-partition .ivf-list").count() === 3, "Invert membership into three posting lists");

  await jump.selectOption("ivf-route");
  await next.click();
  assert(await visible("#ivf-route .ivf-probe-line").count() === 3, "Compare the query to every center");
  await next.click();
  assert(await visible("#ivf-route .ivf-candidate").count() > 0, "Open the nearest partition");
  await next.click();
  assert(await visible("#ivf-route .ivf-result").count() === 3, "Return three ranked documents, not centroids");

  await jump.selectOption("ivf-probes");
  const snapshot = async () => {
    const rows = await visible("#ivf-probes .ivf-outcome").evaluateAll((nodes) =>
      nodes.map((node) => [Number(node.dataset.scored), Number(node.dataset.hits), node.dataset.best]));
    assert(rows.length === 1, "Show exactly one active outcome");
    return rows[0];
  };
  const one = await snapshot();
  assert(await visible("#ivf-probes .ivf-miss").count() === 1, "Show the missed best match");
  await next.click();
  const two = await snapshot();
  assert(await visible("#ivf-probes .ivf-miss").count() === 0, "The second list recovers the best match");
  await next.click();
  const all = await snapshot();
  assert(one[0] < two[0] && two[0] < all[0] && all[0] === 144, "Wider probing should score more vectors");
  assert(one[1] < two[1] && two[1] === 3 && all[1] === 3 && one[2] !== all[2] && two[2] === all[2],
    "Two probes should recover the exact top three in this example");
  await back.click();
  assert(JSON.stringify(await snapshot()) === JSON.stringify(two), "Stepping backward restores the same outcome");

  for (const slide of ["ivf-index-code", "ivf-query-code"]) {
    await jump.selectOption(slide);
    assert(await visible(`#${slide} .callout-note`).count() === 1, "Start with the first code callout");
    await next.click();
    await next.click();
    assert(await visible(`#${slide} .callout-note`).count() === 3, "Reveal all three code callouts");
  }
  assert(errors.length === 0, errors.join("\n"));
  return { one, two, all };
}

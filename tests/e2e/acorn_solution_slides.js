// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  await page.goto(`http://localhost:8000/slides/acorn.html?solution=${Date.now()}`);
  const jump = page.getByRole("combobox", { name: "Jump to slide" });
  const step = page.getByRole("button", { name: "Next animation step" });
  await jump.selectOption("two-hop-expansion", { timeout: 2000 });
  const bridge = page.locator("#two-hop-expansion");
  check(await bridge.locator(".pca-cloud circle").count() === 144, "Use the full 3D graph");
  check(await bridge.locator(".acorn-hop-cross:visible").count() === 0, "Do not reject the bridge before inspecting it");
  check(await bridge.getByText("No direct match").isHidden(), "Start at the news node");
  await step.click();
  check(await bridge.getByText("No direct match").isVisible(), "Show why one-hop filtering stalls");
  check(await bridge.locator(".acorn-hop-cross:visible").count() === 1, "Cross out the historical node");
  await step.click();
  check(await bridge.getByText("Keep the two-hop matches").isVisible(), "Follow the rejected bridge without queuing it");
  check(await bridge.locator('.acorn-hop-ring[data-reveal="2"]:visible').count() === 2,
    "Highlight both matching second-hop neighbors");
  check(await bridge.locator("svg").evaluate((plot) => {
    const edges = new Set([...plot.querySelectorAll(".graph-edges path")].map((path) => path.getAttribute("d")));
    return [...plot.querySelectorAll(".acorn-hop-link")].every((path) => {
      const [a, b] = path.getAttribute("d").slice(1).split(" L");
      return edges.has(`M${a} L${b}`) || edges.has(`M${b} L${a}`);
    });
  }), "Trace existing graph links, not shortcut edges");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#keep-the-beam-eligible", "Replay the filtered walk on the same graph");
  let finalCount = 0;
  do {
    const rows = page.locator("#keep-the-beam-eligible .frontier-queue:visible li");
    finalCount = await rows.count();
    check(finalCount <= 5, "Respect ef_search");
    check((await rows.allTextContents()).every((row) => row.includes("News article")), "Never queue a non-news candidate");
    if (await step.isDisabled()) break;
    await step.click();
  } while (true);
  check(finalCount === 5, "Recover five eligible candidates in this example");

  for (const anchor of ["filter-during-expansion", "wire-the-filtered-query"]) {
    await page.getByRole("button", { name: "Next slide" }).click();
    check(new URL(page.url()).hash === `#${anchor}`, "Follow the visualizations with implementation notes");
    const notes = page.locator(`#${anchor} .callout-note:visible`);
    check(await notes.count() === 1, "Start with one code annotation");
    await step.click();
    await step.click();
    check(await notes.count() === 3, "Reveal all three code annotations");
  }
}

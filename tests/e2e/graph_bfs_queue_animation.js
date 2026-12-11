// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  await page.emulateMedia({ reducedMotion: "no-preference" });
  const url = `http://localhost:8000/slides/graph_bfs.html?e2e=${Date.now()}#traverse-from-medulla`;
  check((await page.goto(url)).ok(), "Load the full traversal");
  const slide = page.locator("#traverse-from-medulla");
  check(await slide.getByRole("heading", { name: "Complete exploration", exact: true }).isVisible(),
    "Title the full traversal Complete exploration");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const stage = slide.locator(".beam5-stage:visible");
  const arrivals = stage.locator(".beam5-arrival");
  const departures = stage.locator(".beam5-departure");
  const rows = () => stage.locator(".beam5-queue li").evaluateAll((items) => items.map((row) => ({
    passage: row.querySelector("b").textContent,
    score: Number(row.querySelector("strong").textContent),
  })));
  const names = (items) => items.map(({ passage }) => passage).join("|");
  const animation = (row) => row.evaluate((node) => getComputedStyle(node).animationName);
  let previous = await rows();
  let firstReplacement;
  for (let step = 1; await forward.isVisible(); step++) {
    await forward.click();
    const current = await rows();
    const evicted = previous.filter((old) => !current.some((row) => row.passage === old.passage));
    const inserted = current.filter((row) => !previous.some((old) => old.passage === row.passage));
    check(current.length <= 5 && current.every((row, i) => i === 0 || current[i - 1].score >= row.score),
      "Keep the active queue bounded and score-sorted");
    check((await arrivals.locator("b").allTextContents()).join("|") === names(inserted),
      "Mark every newly retained candidate, even the one marked Next");
    check((await departures.locator("b").allTextContents()).join("|") === names(evicted),
      "Show only the old bottom rows that were displaced, not immediately rejected neighbors");
    if (evicted.length) {
      firstReplacement ??= step;
      check(inserted.every((row) => row.score >= evicted[0].score), "Better candidates displace the lowest scores");
      check(await animation(arrivals.first()) === "beam5-enter", "Slide the new candidate into rank");
      check(await animation(departures.first()) === "beam5-exit", "Let the old candidate slip below the queue");
    }
    previous = current;
  }
  check(firstReplacement !== undefined, "Demonstrate replacement in a full queue");
  try {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.reload();
    for (let step = 0; step < firstReplacement; step++) await forward.click();
    check(await animation(arrivals.first()) === "none" && await animation(departures.first()) === "none",
      "Keep the replacement legible without motion");
  } finally {
    await page.emulateMedia({ reducedMotion: null });
  }
}

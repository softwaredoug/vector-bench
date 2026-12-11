// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  const response = await page.goto("http://localhost:8000/slides/graph_trimmed.html");
  check(response.ok(), "The degree-limited graph deck should load");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const back = page.getByRole("button", { name: "Previous animation step" });
  const edges = () => page.locator(".graph-edges g:not([data-unrevealed]) > path").count();
  const entries = () => page.locator(".ram-reading:visible [data-ram-entries]").textContent().then(Number);
  const gauge = page.locator(".ram-state:visible");
  const fill = () => gauge.evaluate((el) => parseFloat(el.style.getPropertyValue("--level")));
  check(await page.getByRole("button", { name: "Play animation" }).isVisible(), "Start paused");
  check(await edges() === 0 && await entries() === 0, "Start with an unconnected cloud");
  let previousEdges = 0, previousFill = 0;
  while (await forward.isEnabled()) {
    await forward.click();
    const count = await edges();
    const level = await fill();
    check(count > previousEdges && level > previousFill, "Edges and RAM rise together");
    check(await entries() === 2 * count, "Count both neighbor IDs per edge");
    previousEdges = count;
    previousFill = level;
  }
  check(await page.getByText("Over budget", { exact: true }).isVisible(), "Finish over the illustrative budget");
  check(await gauge.locator(".ram-face").textContent() === "😱", "Reveal the panicked face");
  await back.click();
  check(await page.getByText("Over budget", { exact: true }).isHidden(), "Rewind the overflow");
  check(await edges() < previousEdges && await fill() < previousFill, "Rewind edges and RAM together");

  const nextSlide = page.getByRole("button", { name: "Next slide" });
  await nextSlide.click();
  check(new URL(page.url()).hash === "#brute-force-insertion", "Show the full scan before graph insertion");
  const scan = page.locator("#brute-force-insertion");
  const comparisons = () => scan.locator("[data-comparison-count]:visible").textContent().then(Number);
  const scanCursor = scan.locator(".brute-cursor:visible");
  const scanPosition = () => scanCursor.getAttribute("transform");
  check(await comparisons() === 0, "Start with an arriving vector and no comparisons");
  let compared = 0;
  let previousPosition = await scanPosition();
  while (await forward.isEnabled()) {
    await forward.click();
    const count = await comparisons();
    check(count > compared, "Every burst scores more vectors");
    const position = await scanPosition();
    check(position !== previousPosition, "The incoming marker jumps to a new position");
    previousPosition = position;
    compared = count;
  }
  const corpusSize = await scan.locator(".pca-cloud circle").count();
  const scored = await scan.locator("[data-compared-node]").evaluateAll((nodes) =>
    new Set(nodes.map((node) => node.dataset.comparedNode)).size);
  check(compared === corpusSize && scored === corpusSize, "Compare once with every existing vector");
  check(await scan.getByText("N comparisons per insert", { exact: true }).isVisible(), "State the full-scan cost");
  check(await scan.getByText("Nearest found", { exact: true }).isVisible(), "Highlight the nearest neighbor after the scan");
  await back.click();
  check(await comparisons() < compared, "Rewind the full scan");

  await nextSlide.click();
  check(new URL(page.url()).hash === "#insertion-is-a-search", "Open the insertion slide");
  const insert = page.locator("#insertion-is-a-search");
  const queue = insert.locator(".insert-stage:visible .frontier-queue");
  const names = () => queue.locator("li b").allTextContents();
  const links = () => insert.locator(".insert-link:visible").count();
  const cursor = () => insert.locator(".insert-vector:visible").getAttribute("data-cursor-host");
  check((await names()).join() === "Thames", "Seed the search with one existing node");
  let rounds = 0;
  const trail = [];
  while (await forward.isEnabled()) {
    check(await links() === 0, "Don't link the arriving vector while searching");
    trail.push(await cursor());
    await forward.click();
    rounds++;
  }
  check(rounds >= 3, "Search across the existing graph before linking");
  check(trail.join() === "Thames,Seine,Louvre,Montmartre", "Move the query marker through the explored graph");
  check(await cursor() === "inserted", "Place the query at its new node only after searching");
  const final = await names();
  const selected = await queue.locator(".insert-selected b").allTextContents();
  const connected = await insert.locator(".insert-link:visible").evaluateAll((paths) =>
    paths.map((path) => path.dataset.neighbor));
  check(selected.length === 3 && final.length === 4, "The beam is wider than the link cap");
  check(selected.join() === final.slice(0, 3).join(), "Only the top M frontier candidates are selected");
  check(selected.join() === "Montmartre,Louvre,Lyon", "Link the three most similar existing nodes");
  check(connected.join() === selected.join(), "Add only the selected links");
  await back.click();
  check(await links() === 0, "Rewind removes the new connections");

  for (const [anchor, callouts] of [
    ["connect-with-a-cap", ["Reuse beam search", "Cap existing nodes too", "Cap the new node"]],
    ["trim-neighbor-lists", ["Leave short lists alone", "Score from the list owner", "Keep only the best M"]],
  ]) {
    check(await nextSlide.isEnabled(), "Follow the diagrams with annotated code");
    await nextSlide.click();
    check(new URL(page.url()).hash === `#${anchor}`, "Navigate to the next code slide");
    const slide = page.locator(`#${anchor}`);
    check(await slide.locator(".callout-code pre:visible").count() === 3, "Keep the three code blocks visible");
    for (const [i, label] of callouts.entries()) {
      const note = slide.getByText(label, { exact: true });
      if (i > 0) {
        check(await note.isHidden(), "Wait to reveal the next annotation");
        await forward.click();
      }
      check(await note.isVisible(), `Reveal ${label}`);
    }
    await back.click();
    check(await slide.getByText(callouts.at(-1), { exact: true }).isHidden(), "Rewind the final annotation");
  }
}

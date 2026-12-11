// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  const response = await page.goto(`http://localhost:8000/slides/graph_bfs.html?e2e=${Date.now()}`);
  check(response.ok(), "The beam-search deck should load");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const current = page.locator("[data-current-score]:visible");
  const candidates = page.locator("[data-neighbor-score]:visible");
  const score = (row) => row.getAttribute("data-current-score").then(Number);
  const best = () => candidates.evaluateAll((rows) =>
    Math.max(...rows.map((row) => Number(row.dataset.neighborScore))));

  check(await page.locator(".slide").count() === 7, "Follow the frontier diagrams with a hyperparameter slide and three code slides");
  check((await current.textContent()).includes("The medulla oblongata"), "Start where the happy path starts");
  const firstHop = await best();
  await forward.click();
  check((await current.textContent()).includes("Thames"), "Follow the same first hop to the Thames");
  check(await score(current) === firstHop, "The first hop is greedy too");
  const branch = Number(await candidates.filter({ hasText: "France" }).getAttribute("data-neighbor-score"));
  check(branch > await score(current) && branch < await best(), "Greedy skips a weaker but improving branch");
  for (const passage of ["Seine", "Rouen"]) {
    const winner = await best();
    check(winner > await score(current), "Greedy has an improving neighbor");
    await forward.click();
    check(await score(current) === winner, "Greedy follows the highest-scoring neighbor");
    check((await current.textContent()).includes(passage), `Move to ${passage}`);
  }
  const stopped = await score(current);
  check(await best() < stopped, "Rouen is a dead end for greedy");
  check(await page.getByText("Wrong result: Rouen", { exact: true }).isVisible(), "Return Rouen");
  check(await page.locator(".graph-missed:visible").count() === 0, "Don't reveal the missed branch yet");
  await forward.click();
  check(await page.locator(".graph-missed path:visible").count() === 2, "Reveal the missed route to Paris");
  const existingRoute = await page.locator(".graph-walk[data-wrong-turn]").evaluate((plot) => {
    const edgeKey = (path) => path.getAttribute("d").slice(1).split(" L").sort().join("|");
    const edges = new Set([...plot.querySelectorAll(".graph-edges path")].map(edgeKey));
    return [...plot.querySelectorAll(".graph-missed path")].every((edge) => edges.has(edgeKey(edge)));
  });
  check(existingRoute, "The missed branch uses existing graph edges");
  check(Number(await page.locator("[data-missed-score]").getAttribute("data-missed-score")) > stopped,
    "Paris is a better result than Rouen");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#explore-the-frontier", "Open the frontier slide");
  const frontier = page.locator(".frontier-stage:visible");
  const queue = () => frontier.locator(".frontier-queue li").allTextContents();
  const expanded = () => frontier.locator("[data-expanded]").getAttribute("data-expanded");
  const checkQueue = async (...names) => {
    const rows = await queue();
    check(rows.length === names.length && names.every((name, i) => rows[i].startsWith(name)),
      `Expected frontier ${names.join(" → ")}; got ${rows.join(" → ")}`);
  };
  await checkQueue("Thames");
  await forward.click();
  check(await expanded() === "Thames", "Expand the head");
  await checkQueue("Seine", "France");
  await forward.click();
  check(await expanded() === "Seine", "Explore the stronger branch first");
  await checkQueue("France", "Rouen");
  await forward.click();
  check(await expanded() === "France", "Keep the weaker branch ahead of newly added Rouen");
  await checkQueue("Rouen", "Paris", "Lyon");
  await forward.click();
  check(await expanded() === "Rouen" && (await queue())[0].startsWith("Paris"), "The dead end leaves Paris queued");
  await forward.click();
  check(await expanded() === "Paris", "Reach the right answer");
  check(await frontier.getByText("Best match: Paris").isVisible(), "Show the outcome");
  await checkQueue("Lyon", "Montmartre", "Louvre");
  const allRows = await page.locator("#explore-the-frontier .frontier-queue li b").allTextContents();
  check(allRows.every((name) => !/^V\d+$/.test(name)), "Every queued node has a meaningful label");

  const nextSlide = page.getByRole("button", { name: "Next slide" });
  const back = page.getByRole("button", { name: "Previous animation step" });
  await nextSlide.click();
  check(new URL(page.url()).hash === "#traverse-from-medulla", "Show the broader traversal from the medulla");
  const medulla = page.locator("#traverse-from-medulla");
  const medullaStage = medulla.locator(".beam5-stage:visible");
  check((await medullaStage.innerText()).includes("ef_search = 5"), "Limit the beam to five candidates");
  check((await medullaStage.innerText()).includes("Medulla controls breathing"), "Seed with a passage snippet");
  let largestFrontier = 0;
  while (true) {
    const rows = await medullaStage.locator(".frontier-queue li").evaluateAll((items) =>
      items.map((row) => ({
        passage: row.querySelector("b").textContent.trim(),
        score: Number(row.querySelector("strong").textContent),
      })));
    check(rows.length <= 5, "Never show more candidates than ef_search");
    largestFrontier = Math.max(largestFrontier, rows.length);
    check(rows.every(({ passage }) => {
      const words = passage.split(/\s+/).length;
      return words >= 3 && words <= 4 && !/^V\d+$/.test(passage);
    }), "Use short passage snippets instead of vector IDs");
    check(rows.every((row, i) => i === 0 || rows[i - 1].score >= row.score),
      "Keep the frontier sorted by query score");
    if (await forward.isDisabled()) break;
    await forward.click();
  }
  check(largestFrontier === 5, "Fill the bounded beam to five candidates");
  check(await medullaStage.getByText("Done · all candidates in the top 5 are expanded").isVisible(),
    "Expand the top-five winners until the beam is done");
  await nextSlide.click();
  check(new URL(page.url()).hash === "#search-frontier-size", "Introduce ef_search before showing the code");
  const parameter = page.locator("#search-frontier-size");
  check(await parameter.getByRole("heading", { name: "Tune the search frontier" }).isVisible(),
    "Present the query-time frontier size as a hyperparameter");
  check(await parameter.getByText("ef_search", { exact: true }).isVisible(),
    "Name the search-time hyperparameter");
  const definition = (await parameter.innerText()).toLowerCase();
  check(definition.includes("candidates to maintain")
    && definition.includes("beam search frontier at query time"),
  "Define ef_search as the number of candidates the search frontier maintains");
  const tradeoff = (await parameter.innerText()).toLowerCase();
  check(tradeoff.includes("slower") && tradeoff.includes("more accurate"),
  "Explain the speed and accuracy tradeoff");
  for (const [anchor, notes] of [
    ["seed-the-beam", ["Score possible starts", "Keep the best ef starts", "Remember seen nodes"]],
    ["expand-the-beam", ["Look beyond one node", "Score unseen neighbors", "Keep the strongest candidates"]],
    ["use-the-beam", ["Find links during indexing", "Find matches at query time", "Return the top documents"]],
  ]) {
    await nextSlide.click();
    check(new URL(page.url()).hash === `#${anchor}`, "Open the next code slide");
    const slide = page.locator(`#${anchor}`);
    check(await slide.locator(".callout-code pre:visible").count() === 3, "Keep all code visible");
    for (const [i, text] of notes.entries()) {
      const note = slide.getByText(text, { exact: true });
      if (i > 0) {
        check(await note.isHidden(), "Keep the next callout hidden until its step");
        await forward.click();
      }
      check(await note.isVisible(), `Reveal ${text}`);
    }
    check(await forward.isDisabled(), "End after the third callout");
    await back.click();
    check(await slide.getByText(notes[2], { exact: true }).isHidden(), "Rewind the last callout");
  }
}

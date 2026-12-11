// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const check = (condition, message) => { if (!condition) throw new Error(message); };

  await page.goto(`http://localhost:8000/slides/acorn.html?e2e=${Date.now()}#filter-empties-the-beam`);
  check(await page.locator(".slide").count() === 6, "Keep the source-key slide and follow the filtered traversal with a solution");
  check(await page.getByRole("heading", { name: "Most of the beam is not news" }).isVisible(),
    "Frame the slide around the source mismatch");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const stage = page.locator(".acorn-beam-stage:visible");
  let largestFrontier = 0;
  let sawNonNewsMajority = false;
  let sawEviction = false;

  while (true) {
    const rows = await stage.locator(".acorn-beam-queue li").evaluateAll((items) =>
      items.map((row) => ({
        passage: row.querySelector(".acorn-beam-document b").textContent.trim(),
        source: row.querySelector(".acorn-source-label").textContent.trim(),
        score: Number(row.querySelector("strong").textContent),
      })));
    check(rows.length <= 5, "Keep the search frontier within ef_search = 5");
    largestFrontier = Math.max(largestFrontier, rows.length);
    check(rows.every(({ passage }) => {
      const words = passage.split(/\s+/).length;
      return words >= 3 && words <= 4 && !/^V\d+$/.test(passage);
    }), "Show short passage snippets instead of vector IDs");
    check(rows.every(({ source }) =>
      ["Tourist info", "Historical article", "News article · matches"].includes(source)),
    "Show the source category for each candidate");
    check(rows.every((row, i) => i === 0 || rows[i - 1].score >= row.score),
      "Keep candidates sorted by query score");
    sawNonNewsMajority ||= rows.length === 5 && rows.filter((row) => row.source !== "News article · matches").length >= 4;
    if (await stage.locator(".beam5-drop").count()) sawEviction = true;
    if (await forward.isDisabled()) break;
    await forward.click();
  }

  check(largestFrontier === 5, "Fill the beam to its five-candidate limit");
  check(sawNonNewsMajority, "Most top-five candidates should fail the news filter");
  check(sawEviction, "Show a low-scoring candidate falling out of the beam");
  check(await stage.getByText("Filter source:news · 1 of 5 eligible").isVisible(),
    "Return only the single news article from the final five candidates");
  check(await stage.locator(".acorn-beam-match").count() === 1, "Mark exactly one candidate as filter-eligible");
  check(errors.length === 0, errors.join("\n"));
}

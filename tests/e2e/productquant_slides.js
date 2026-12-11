// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  await page.goto(`http://localhost:8000/slides/productquant.html?e2e=${Date.now()}#pq-second-subvector`);
  await page.getByRole("button", { name: "Next slide" }).click();
  if (new URL(page.url()).hash !== "#pq-code-index") throw new Error("Show the index after encoding both slices");
  const rows = await page.locator("#pq-code-index tbody tr").allTextContents();
  for (const [city, a, b] of [["Paris", "A₁", "B₂"], ["London", "A₁", "B₀"], ["Stockholm", "A₂", "B₁"]]) {
    if (!rows.some((row) => [city, a, b].every((value) => row.includes(value)))) {
      throw new Error(`Missing ${city}'s two centroid IDs`);
    }
  }
  await page.getByRole("button", { name: "Next slide" }).click();
  if (new URL(page.url()).hash !== "#pq-encoded-query") throw new Error("Follow the index with an encoded query");
  const slide = page.locator("#pq-encoded-query");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const back = page.getByRole("button", { name: "Previous animation step" });
  const check = (condition, message) => { if (!condition) throw new Error(message); };
  check(await slide.getByText("What is the capital of Paris?").isVisible(), "Show the Paris query");
  const paris = slide.getByRole("row").filter({ hasText: "Paris" });
  check(await paris.getByText("0.1100").isHidden(), "Start with codes, not computed scores");
  await forward.click();
  check(await paris.getByText("0.1100").isVisible(), "Reveal the A slice dot product");
  check(await paris.getByText("0.5050").isHidden(), "Keep B hidden until its step");
  await forward.click();
  check(await paris.getByText("0.5050").isVisible(), "Reveal the B slice dot product");
  check(await paris.getByText("0.6150").isHidden(), "Wait to sum the slice scores");
  await forward.click();
  check(await paris.getByText("0.6150").isVisible(), "Add the two slice scores for the approximate dot product");
  check(await slide.getByText("0.4925").isVisible() && await slide.getByText("−0.1405").isVisible(),
    "Score the other indexed passages with the same lookup");
  await back.click();
  check(await paris.getByText("0.6150").isHidden(), "Rewind the approximate total");
}

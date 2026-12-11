// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  const response = await page.goto(`http://localhost:8000/slides/binaryquant.html?e2e=${Date.now()}#binary-hash`);
  check(response.ok(), "The binary-quantization deck should load");
  check(await page.locator(".slide").count() === 6, "Add the hash comparison before the code slides");
  const forward = page.getByRole("button", { name: "Next animation step" });
  for (let step = 0; step < 3; step++) await forward.click();
  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#binary-compare-index", "Compare indexed hashes after creating one hash");

  const comparison = page.locator("#binary-compare-index");
  const rows = comparison.locator(".binary-hash-table tbody tr");
  check(await rows.count() === 3, "Show Paris, London, and Stockholm in the hash index");
  const hashes = await rows.evaluateAll((nodes) =>
    Object.fromEntries(nodes.map((node) => [node.dataset.passage, node.querySelector("[data-binary-hash]").textContent])));
  check(hashes.Paris.replaceAll(" ", "") === "110", "Hash the Paris passage with all three planes");
  check(hashes.London.replaceAll(" ", "") === "011", "Hash the London passage with all three planes");
  check(hashes.Stockholm.replaceAll(" ", "") === "011", "Hash the Stockholm passage with all three planes");

  const query = comparison.locator(".binary-query-card");
  check(await query.isHidden(), "Reveal the query hash as the next animation step");
  check(await comparison.locator(".binary-shared-column:visible").count() === 0,
    "Keep the shared-bits column out of the initial index");
  await forward.click();
  check(await query.isVisible(), "Show the query hash");
  check((await query.locator("[data-binary-query-hash]").textContent()).replaceAll(" ", "") === "110",
    "Use the same planes and bit order for the Paris query");
  check(await comparison.locator(".binary-shared-column:visible").count() === 0,
    "Wait to add shared-bit counts until the last step");
  await forward.click();
  check(await comparison.locator(".binary-shared-column:visible").count() === 4,
    "Reveal the shared-bit heading and one count per passage");
  const counts = await rows.evaluateAll((nodes) =>
    Object.fromEntries(nodes.map((node) => [node.dataset.passage, node.querySelector("[data-shared-bits]").textContent.trim()])));
  check(counts.Paris === "3/3" && counts.London === "1/3" && counts.Stockholm === "1/3",
    "Rank the Paris passage highest by the number of shared bits");
  check(await rows.first().getAttribute("data-passage") === "Paris",
    "Place the best shared-bit match first");
}

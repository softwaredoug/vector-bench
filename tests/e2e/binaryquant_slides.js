// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  const response = await page.goto(`http://localhost:8000/slides/binaryquant.html?e2e=${Date.now()}#binary-hash`);
  check(response.ok(), "The binary-quantization deck should load");
  check(await page.locator(".slide").count() === 7, "Add a table slide after the graphical hash");
  const forward = page.getByRole("button", { name: "Next animation step" });
  const back = page.getByRole("button", { name: "Previous animation step" });
  const hash = page.locator("#binary-hash");
  const planes = hash.locator(".binary-planes polygon:visible");
  const drops = hash.locator(".binary-plane-drop:visible");
  const bits = hash.locator(".binary-bit-slot b:visible");
  check(await planes.count() === 0 && await drops.count() === 0,
    "Start with the selected vector and no hyperplane or dotted line");
  async function checkHashStep(step) {
    check(await planes.count() === 1 &&
      await hash.locator(`.binary-planes .binary-h${step} polygon:visible`).count() === 1,
    `Show only hyperplane H${step} when computing bit ${step}`);
    check(await drops.count() === 1 && await hash.locator(`.binary-h${step} .binary-plane-drop:visible`).count() === 1,
      `Show the dotted line to hyperplane H${step}`);
    check(await drops.evaluate((node) =>
      getComputedStyle(node).strokeDasharray !== "none" && node.getTotalLength() > 15),
      "Make the dotted line long enough to see beyond the vector marker");
    check(await hash.locator(".binary-normal-arrow:visible").count() === 0,
      "Leave the normal arrows off the hash slide");
    const sign = hash.locator(".binary-plane-sign:visible");
    const side = await hash.locator(`[data-plane-side="${step - 1}"]`).textContent();
    check(await sign.count() === 1 && await sign.textContent() === (side === "positive side" ? "+" : "−"),
      "Label the dotted line with the sign of the current side");
    check(await bits.count() === step, "Keep the bits revealed so far");
  }
  for (let step = 1; step <= 3; step++) {
    await forward.click();
    await checkHashStep(step);
  }
  await back.click();
  await checkHashStep(2);
  await forward.click();
  const expectedBits = await bits.allTextContents();
  const expectedVector = await hash.locator("[data-vector-coordinates]").textContent();
  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#binary-hash-table", "Follow the graph with the same hash as a table");
  const table = page.locator("#binary-hash-table");
  check(await table.locator("[data-vector-coordinates]:visible").textContent() === expectedVector,
    "Show the same vector on the left");
  const normals = table.locator("[data-plane-normal]:visible");
  const scores = table.locator("[data-plane-dot]:visible");
  const tableBits = table.locator("[data-plane-bit]:visible");
  check(await normals.count() === 0 && await tableBits.count() === 0, "Start with only the input vector");
  const readVector = (text) => text.slice(1, -1).replaceAll("−", "-").split(",").map(Number);
  const input = readVector(expectedVector);
  const isUnit = (vector) => Math.abs(Math.hypot(...vector) - 1) < .01;
  check(isUnit(input), "Display a unit input vector, within rounding precision");
  for (let step = 1; step <= 3; step++) {
    await forward.click();
    check(await normals.count() === step && await scores.count() === step,
      "Introduce one hyperplane normal and dot product per step");
    const normal = readVector(await normals.last().textContent());
    const dot = input.reduce((sum, coord, i) => sum + coord * normal[i], 0);
    const score = Number((await scores.last().textContent()).replace("−", "-"));
    check(isUnit(normal) && score >= -1 && score <= 1, "Use unit normals and keep dot products in [−1, 1]");
    check(Math.abs(dot - score) < .03 && (score >= 0 ? "1" : "0") === expectedBits[step - 1],
      "Display the dot product and use its sign to compute the bit");
    check((await tableBits.allTextContents()).join("") === expectedBits.slice(0, step).join(""),
      "Build the same bits as the graph in the right column");
  }
  await back.click();
  check(await normals.count() === 2 && await tableBits.count() === 2,
    "Stepping back hides the last normal and bit together");
  await forward.click();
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

// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  await page.goto("http://localhost:8000/slides/");
  await page.reload();
  const link = page.getByRole("link", { name: "WTF is a vector?" });
  check(await link.isVisible(), "Link the primer from the workshop index");
  const indexCredit = page.locator(".site-credit");
  check(await indexCredit.isVisible(), "Show the copyright footer on the slide index");
  check(await indexCredit.getByRole("link", { name: "Doug Turnbull" }).getAttribute("href")
    === "http://softwaredoug.com", "Link the footer credit to softwaredoug.com");
  check(await page.locator('.sections a[href="hnsw_filtered.html"]').count() === 0,
    "Keep the filtered graph implementation out of the slide index");
  check(await page.locator('.sections a[href="pylucene.html"]').count() === 0,
    "Keep the Lucene KNN implementation out of the slide index");
  check(await page.locator('.sections a[href="acorn.html"]').count() === 1,
    "Keep ACORN in Part 2");
  await link.click();
  await page.waitForURL("**/what-is-a-vector.html#vectors-in-space");
  await page.goto(`http://localhost:8000/slides/what-is-a-vector.html?e2e=${Date.now()}#vectors-in-space`);
  const deckCredit = page.locator(".deck-credit");
  check(await deckCredit.isVisible(), "Show the copyright footer throughout slide decks");
  check(await deckCredit.getByRole("link", { name: "Doug Turnbull" }).getAttribute("href")
    === "http://softwaredoug.com", "Link the slide footer credit to softwaredoug.com");
  const points = await page.locator(".vector-plot [data-vector-id]").evaluateAll((nodes) =>
    Object.fromEntries(nodes.map((node) => [node.dataset.vectorId, node.dataset.coordinates.split(",").map(Number)])));
  check(Object.keys(points).length === 7, "Draw the query and six document vectors");
  const distance = (a, b = "query") => Math.hypot(...points[a].map((value, i) => value - points[b][i]));
  check(Math.max(distance("capital"), distance("museums")) < Math.min(distance("london"), distance("stockholm")),
    "The Paris answers are closest to the query");
  check(distance("london", "stockholm") < distance("london", "medulla")
    && distance("medulla", "cerebellum") < distance("medulla", "query"),
    "The other related passages also cluster");
  const forward = page.getByRole("button", { name: "Next animation step" });
  await forward.click();
  check(await page.locator(".vector-clusters ellipse:visible").count() === 3, "Reveal the three groups");
  await forward.click();
  check(await page.locator(".vector-distances path:visible").count() === 2, "Show a near and a far comparison");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#read-the-embeddings", "Show the embedding table second");
  check(await page.getByRole("heading", { name: "… as a table" }).isVisible(), "Use the shorter table title");
  const rows = await page.locator(".embedding-table tbody tr").evaluateAll((nodes) =>
    Object.fromEntries(nodes.map((row) => [row.dataset.vectorId, [...row.querySelectorAll(".embedding-coordinate")]
      .map((cell) => Number(cell.textContent.replace("−", "-")))])));
  check(Object.keys(rows).length === 7, "Show a row for every plotted point");
  check(Object.entries(rows).every(([id, coords]) => coords.join() === points[id]?.join()),
    "Show the same numeric coordinates used in the plot");
  const extra = page.locator("td.embedding-more:visible");
  check(await extra.count() === 0, "Start with exactly three dimensions");
  await forward.click();
  check(await extra.count() === 7 && (await extra.allTextContents()).every((value) => value === "…"),
    "Reveal continuing dimensions for every row");
  check(await page.getByText("Hundreds or thousands of dimensions", { exact: true }).isVisible(),
    "Connect the toy example to real embedding sizes");
  const table = page.locator(".embedding-table");
  check(await table.locator("thead .coordinate-name:visible").count() === 3, "Start with x, y, z notation");
  await forward.click();
  check(await table.locator("thead .dimension-name:visible").allTextContents().then((names) => names.join()) === "d₁,d₂,d₃",
    "Name the coordinates with subscripts");
  check((await table.locator("thead").innerText()).includes("d₄ … dₙ"), "Continue the indexed dimensions");
  await page.getByRole("button", { name: "Previous animation step" }).click();
  check(await table.locator("thead .coordinate-name:visible").count() === 3, "Rewind to x, y, z coordinates");
  check(await extra.count() === 7, "Keep the extended dimensions visible when rewinding notation");
  await page.getByRole("button", { name: "Previous animation step" }).click();
  check(await extra.count() === 0, "Rewind to three dimensions");

  check(await page.locator(".slide").count() === 15, "Add query embedding, eyeball comparison, database scan, normalization, and NumPy code slides");
  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#embed-a-query", "Show a query coming in");
  const query = page.locator("#embed-a-query");
  check(await query.getByText("What is the capital of Paris?", { exact: true }).isVisible(),
    "Show the query text");
  const model = query.getByText("MiniLM", { exact: true });
  const vector = query.locator(".query-embedding");
  check(await model.isHidden(), "Start with only the question in the pipeline");
  check(await vector.isHidden(), "Start before generating the query embedding");
  await forward.click();
  check(await model.isVisible(), "Send the question to MiniLM before showing the vector");
  check(await vector.isHidden(), "Keep the output hidden while introducing the model");
  await forward.click();
  check(await model.isVisible(), "Keep the model between the question and the vector");
  check(await vector.isVisible(), "Generate a vector for the query");
  check(await query.locator(".query-arrow:visible").count() === 2, "Connect question, model, and vector");
  check((await vector.textContent()).includes("d₁") && (await vector.textContent()).includes("dₙ"),
    "Show coordinate values and the rest of the dimensions");
  await page.getByRole("button", { name: "Previous animation step" }).click();
  check(await model.isVisible() && await vector.isHidden(), "Rewind from the output to the model");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#eyeball-a-match", "Show a visual query-to-passage comparison as slide four");
  const eyeball = page.locator("#eyeball-a-match");
  check(await eyeball.getByRole("heading", { name: "Which passage looks closest?" }).isVisible(),
    "Ask which passage looks closest without naming a similarity formula");
  check((await eyeball.locator(".vector-match-query").innerText()).includes("[0.72, −0.19, 0.64]"),
    "Reuse the query vector from the previous slide");
  check(await eyeball.locator(".vector-match-table tbody tr").count() === 3,
    "Show a small table of passage vectors");
  check(await eyeball.locator(".vector-match-link:visible").count() === 0,
    "Start with no visual link between the query and passages");
  await forward.click();
  check(await eyeball.locator(".vector-match-link:visible").count() === 1,
    "Reveal a dotted line to the closest-looking passage");
  check(await eyeball.locator(".vector-match-paris[data-active-step]").isVisible(),
    "Highlight the Paris passage row");

  check(await page.locator(".slide").count() === 15, "Follow search with vector, normalization, and NumPy examples");
  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#represent-a-vector", "Continue from the visual match to a 1D NumPy array");
  const oneD = page.locator("#represent-a-vector");
  const vectorCode = await oneD.locator("pre code").innerText();
  check(vectorCode.includes("np.array([0.72, -0.19, 0.64])"), "Create a NumPy vector");
  check(vectorCode.includes("query.shape") && vectorCode.includes("(3,)"), "Show its 1D shape");
  check(await oneD.getByText("One vector · one dimension per number", { exact: true }).isVisible(),
    "Name the one-dimensional representation");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#normalize-a-vector", "Explain normalization after introducing a 1D vector");
  const normalization = page.locator("#normalize-a-vector");
  check(await normalization.locator(".normalization-original").isVisible(), "Start with the vector outside the unit sphere");
  check(await normalization.locator(".normalization-unit").isHidden(), "Keep the normalized vector hidden at first");
  const magnitude = normalization.getByText(/‖v‖₂ = √/, { exact: false });
  check(await magnitude.isHidden(), "Compute the magnitude in its own step");
  await forward.click();
  check(await magnitude.isVisible() && (await magnitude.textContent()).includes("= 3.9"),
    "Show the computed vector magnitude");
  await forward.click();
  check(await normalization.getByText("Divide each dimension", { exact: true }).isVisible(),
    "Divide every coordinate by the magnitude");
  check(await normalization.locator(".normalization-unit").isVisible()
    && await normalization.locator(".normalization-original").isHidden(),
  "Shrink the vector onto the sphere while showing the division");
  await forward.click();
  check(await normalization.getByText(/3\/13, 4\/13, 12\/13/).isVisible(),
    "Show the normalized coordinates");
  check(await normalization.getByText(/‖v̂‖₂ =/).isVisible()
    && (await normalization.locator(".normalization-result").textContent()).includes("= 1"),
  "Confirm the normalized vector has magnitude one");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#index-vectors-in-a-matrix", "Show the indexed vectors as a matrix");
  const twoD = page.locator("#index-vectors-in-a-matrix");
  const matrixCode = await twoD.locator("pre code").innerText();
  check(matrixCode.includes("vectors = np.array([") && matrixCode.includes("vectors.shape"),
    "Create the corpus matrix with NumPy");
  check(matrixCode.includes("(N, 3)"), "Show one row per indexed vector and one column per dimension");
  check(await twoD.getByText("Rows = indexed vectors", { exact: true }).isVisible(),
    "Explain the matrix rows");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#normalize-arrays", "Show array normalization after the vector matrix");
  const normalizeArrays = page.locator("#normalize-arrays");
  const normalizeCode = await normalizeArrays.locator("pre code").innerText();
  check(normalizeCode.includes("vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)"),
    "Normalize every corpus vector along its dimensions");
  check(normalizeCode.includes("query /= np.linalg.norm(query)"), "Normalize the query vector");
  check(await normalizeArrays.getByText(
    "NumPy allows us to operate on the entire array in one operation.", { exact: true }).isVisible(),
  "Explain NumPy's array-wide operation");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#normalized-vectors", "Show the normalized matrix after normalization");
  const normalizedVectors = page.locator("#normalized-vectors");
  const normalizedCode = await normalizedVectors.locator("pre code").innerText();
  const normalizedRows = [...normalizedCode.matchAll(/\[\s*(-?\d+\.\d+),\s*(-?\d+\.\d+),\s*(-?\d+\.\d+)\]/g)]
    .map((match) => match.slice(1).map(Number));
  check(normalizedRows.length === 3, "Show normalized values for the three example rows");
  check(normalizedRows.every((row) => Math.abs(Math.hypot(...row) - 1) < 0.001),
    "Make each displayed vector unit length");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#cosine-similarity", "Show cosine similarity after vector normalization");
  const cosine = page.locator("#cosine-similarity");
  check(await cosine.locator(".cosine-plot circle.unit-sphere").isVisible(), "Draw the unit sphere");
  check(await cosine.locator(".cosine-vector").count() === 2, "Draw both similar vectors on the unit sphere");
  check((await cosine.innerText()).includes("a · b = (1 × 0.8) + (0 × 0.6) + (0 × 0) = 0.8"),
    "Compute the dot product of the two displayed vectors");
  check(await cosine.getByText("Cosine similarity = 0.8", { exact: true }).isVisible(),
    "Label their cosine similarity");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#different-directions", "Contrast with different vector directions");
  const different = page.locator("#different-directions");
  check(await different.locator(".cosine-plot circle.unit-sphere").isVisible(),
    "Show different unit vectors on the sphere");
  check(await different.locator(".cosine-vector").count() === 2,
    "Draw the two perpendicular vectors");
  check((await different.innerText()).includes("a · c = (1 × 0) + (0 × 1) + (0 × 0) = 0"),
    "Compute the dot product of the different vectors");
  check(await different.getByText("Cosine similarity = 0", { exact: true }).isVisible(),
    "Show zero cosine similarity for perpendicular vectors");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#numpy-dot-product", "Show a NumPy dot product for one query and row");
  const dotProduct = page.locator("#numpy-dot-product");
  const dotCode = await dotProduct.locator("pre code").innerText();
  check(dotCode.includes("query = np.array([0.7333, -0.1935, 0.6518])"),
    "Use the normalized query vector");
  check(dotCode.includes("np.dot(query, vectors[0])"), "Compare the query with one corpus row using NumPy");
  check(dotCode.includes("≈ 1.0"), "Show the resulting cosine similarity");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#all-vector-similarities", "Show the brute-force similarity calculation");
  const allSimilarities = page.locator("#all-vector-similarities");
  const allCode = await allSimilarities.locator("pre code").innerText();
  check(allCode.includes("scores = vectors @ query"), "Compute one dot product per corpus vector");
  check(allCode.includes("scores.shape") && allCode.includes("(N,)"),
    "Show one similarity score for each vector row");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#scan-the-database", "Move the brute-force scan slide to the end");
  const scan = page.locator("#scan-the-database");
  check(await scan.getByRole("heading", { name: "Not reasonable to brute force" }).isVisible(),
    "Warn that a full database scan does not scale");
  check(await scan.locator(".database-notes").count() === 0, "Leave out the redundant scanning footer");
  check(await scan.getByText("Millions of vectors", { exact: true }).isVisible(), "Imply a very large database");
  check(await scan.locator(".database-ellipsis").isVisible(), "Omit the millions of middle rows");
  const read = (node) => node.getAttribute("data-read");
  const expected = ["Paris", "London", "Stockholm", "Millions of vectors", "Paris museums"];
  const activeRead = () => scan.locator("[data-active-step][data-read]");
  check(await read(activeRead()) === expected[0], "Start at the first row");
  check((await activeRead().locator("[data-cosine-score]").textContent()).trim() === "1.000",
    "Calculate and show cosine similarity for the first passage");
  check(await scan.locator('tr[data-read="London"] [data-cosine-score]').isHidden(),
    "Keep later passage scores hidden until the scan reaches them");
  for (const name of expected.slice(1)) {
    await forward.click();
    check(await read(activeRead()) === name, `Scan the ${name} row`);
    if (name !== "Millions of vectors") {
      const score = scan.locator(`tr[data-read="${name}"] [data-cosine-score]`);
      check(await score.isVisible() && Number.isFinite(Number(await score.textContent())),
        `Calculate cosine similarity for ${name} as the scan reaches it`);
    }
  }
  await forward.click();
  const exactTop = scan.locator("[data-true-top-k]");
  check(await exactTop.isVisible(), "Reveal the exact top three after scanning the rows");
  check((await exactTop.locator("li").allTextContents()).map((name) => name.split(" · ")[0]).join()
    === "Paris is the capital of France.,Paris is home to the Louvre.,London sits on the Thames.",
  "Rank the illustrated passages by their full-vector cosine scores");

  await page.getByRole("button", { name: "Next slide" }).click();
  check(new URL(page.url()).hash === "#vector-index-recall", "Show index results and compare them with the true top k");
  const recall = page.locator("#vector-index-recall");
  check(await recall.locator(".recall-query").isVisible() && await recall.locator(".abstract-vector-index").isVisible(),
    "Send the query vector into an abstract vector index");
  check(await recall.locator(".recall-returned").isHidden(), "Wait to show results until the index returns them");
  check(await recall.locator(".recall-ground-truth").isHidden(), "Hold the true top k at the bottom until after retrieval");
  await forward.click();
  check(await recall.locator(".recall-returned").isVisible(), "Return top k document IDs from the index");
  await forward.click();
  check(await recall.locator(".recall-ground-truth").isVisible(), "Bring the true top k up from below");
  check((await recall.locator(".recall-ground-truth .recall-id-list code").allTextContents()).join()
    === "000001,000123,000002", "Use the exact top-three ordering shown by the cosine scan");
  await forward.click();
  check(await recall.locator(".recall-summary").isVisible(), "Compare returned IDs and compute recall");
  check((await recall.locator(".recall-summary").innerText()).includes("Recall@3 = 2/3"),
    "Calculate recall from the two shared IDs out of three true results");
}

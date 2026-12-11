// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  await page.goto(`http://localhost:8000/slides/getting-oriented.html?e2e=${Date.now()}#start-the-index`);
  const heading = page.locator("#start-the-index h2");
  const title = (await heading.innerText()).replace(/\s+/g, " ").trim();
  check(title === "Build the index", `Expected “Build the index”; got “${title}”`);
}

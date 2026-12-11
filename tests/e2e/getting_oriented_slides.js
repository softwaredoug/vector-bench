// Run with Playwright's browser_run_code_unsafe against the README slides server.
async (page) => {
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  const url = (anchor) =>
    `http://localhost:8000/slides/getting-oriented.html?e2e=${Date.now()}#${anchor}`;

  await page.goto(url("setup-codebase"));
  const setup = page.locator("#setup-codebase");
  check(await setup.getByRole("heading", { name: "Set up the codebase" }).isVisible(),
    "Start the section with codebase setup");
  const setupText = await setup.innerText();
  check(setupText.includes("git clone https://github.com/softwaredoug/vector-bench.git")
    && setupText.includes("uv sync")
    && setupText.includes("Python 3.11+"),
  "Show clone, install, and Python version requirements");
  const installAnnotation = await setup.locator(".callout-note").nth(2).textContent();
  check(await setup.locator(".code-callout").count() === 4
    && await setup.locator(".callout-outline").count() === 4
    && installAnnotation.includes("Creates .venv"),
  "Use the deck's existing annotated-code pattern for setup commands");

  await page.goto(url("join-community"));
  const community = page.locator("#join-community");
  check(await community.getByRole("heading", { name: "Join the course community" }).isVisible(),
    "Invite everyone to the course community");
  check((await community.innerText()).includes("DM me (Doug Turnbull) to join the private course channel."),
    "Explain how to join the private course channel");
  check(await community.getByRole("link", { name: "Join the course Slack" })
    .getAttribute("href") === "https://join.slack.com/t/relevancy/shared_invite/zt-3yfvcl05y-NTqqXlPpKC6OscJYUw7~uA",
  "Link to the course Slack invite");
  check(await community.locator("img").getAttribute("src") === "slack.png",
    "Use the provided Slack image as the centerpiece");

  await page.goto(url("start-the-index"));
  check(await page.locator(".slide").count() === 9, "Add the codebase setup and community slides");
  const heading = page.locator("#start-the-index h2");
  const title = (await heading.innerText()).replace(/\s+/g, " ").trim();
  check(title === "Build the index", `Expected “Build the index”; got “${title}”`);
}

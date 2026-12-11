// Run with Playwright's browser_run_code_unsafe while serving the repository on port 8765.
async (page) => {
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const forward = page.locator(".deck-nav [data-next]");
  const back = page.locator(".deck-nav [data-prev]");
  const activeSteps = (slide) => page.locator(`${slide} [data-active-step]`);

  const url = "http://127.0.0.1:8765/slides/what-is-a-vector.html?e2e=" + Date.now();
  await page.goto(url + "#vectors-in-space");
  assert(await page.locator(".animation-controls").count() === 0,
    "Keep animation controls out of the separate floating control group");
  assert(await page.locator(".deck-nav button[data-prev], .deck-nav button[data-next]").count() === 2,
    "Use only one back and one forward button in the bottom navigation");
  assert(await page.getByRole("button", { name: /play animation/i }).count() === 0,
    "Do not show a play control");
  assert(await activeSteps("#vectors-in-space").count() > 0, "Start at the first animation tick");

  await forward.click();
  assert((await activeSteps("#vectors-in-space").first().getAttribute("data-step")) === "1",
    "Forward advances one animation tick");
  await back.click();
  assert((await activeSteps("#vectors-in-space").first().getAttribute("data-step")) === "0",
    "Back returns one animation tick");

  await forward.click();
  await forward.click();
  assert((await activeSteps("#vectors-in-space").first().getAttribute("data-step")) === "2",
    "Advance to the final animation tick");
  await forward.click();
  assert(new URL(page.url()).hash === "#read-the-embeddings",
    "Forward after the final animation tick opens the next slide");
  assert((await activeSteps("#read-the-embeddings").first().getAttribute("data-step")) === "0",
    "The next slide starts at its first animation tick");

  await back.click();
  assert(new URL(page.url()).hash === "#vectors-in-space",
    "Back from the first tick returns to the previous slide");
  assert((await activeSteps("#vectors-in-space").first().getAttribute("data-step")) === "2",
    "The previous slide returns to its final animation tick");

  await forward.click();
  await forward.click();
  await forward.click();
  await page.goto(url + "#vectors-in-space");
  assert((await activeSteps("#vectors-in-space").first().getAttribute("data-step")) === "0",
    "Visiting an anchor resets its animation");
  await forward.click();
  await page.reload();
  assert((await activeSteps("#vectors-in-space").first().getAttribute("data-step")) === "0",
    "Refreshing resets the animation");
}

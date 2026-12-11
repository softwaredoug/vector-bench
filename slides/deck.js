const slides = [...document.querySelectorAll(".slide")].map((element) => ({
  element,
  events: [...element.querySelectorAll("[data-event]")]
    .sort((a, b) => eventIndex(a) - eventIndex(b))
    .map((event) => event.dataset.event),
  targets: [...element.querySelectorAll("[data-step], [data-reveal]")],
}));

const credit = document.createElement("footer");
credit.className = "site-credit deck-credit";
credit.append("(C) ");
const creditLink = document.createElement("a");
creditLink.href = "http://softwaredoug.com";
creditLink.target = "_blank";
creditLink.rel = "noopener noreferrer";
creditLink.textContent = "Doug Turnbull";
credit.append(creditLink, " (authored with help from GPT-6 Luna + Sol)");
document.body.append(credit);

function eventIndex({ dataset }) {
  return Number(dataset.reveal ?? dataset.step.split(" ")[0]);
}

function createNavigation() {
  const navigation = document.createElement("nav");
  navigation.className = "deck-nav";
  navigation.setAttribute("aria-label", "Slide navigation");
  navigation.innerHTML = `
    <div class="deck-home">
      <a class="text-link" href="index.html">↖ Index</a>
      <span class="nav-count" data-count></span>
    </div>
    <select aria-label="Jump to slide" data-jump></select>
    <div class="deck-buttons">
      <button type="button" data-prev aria-label="Back" title="Back (←)">←</button>
      <button type="button" data-next aria-label="Forward" title="Forward (→)">→</button>
      <button type="button" data-fullscreen aria-label="Enter full screen" title="Enter full screen (F)" hidden>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/></svg>
      </button>
    </div>
  `;
  document.body.append(navigation);
  return navigation;
}

const navigation = createNavigation();
const jump = navigation.querySelector("[data-jump]");
const count = navigation.querySelector("[data-count]");
const previous = navigation.querySelector("[data-prev]");
const next = navigation.querySelector("[data-next]");
const fullscreen = navigation.querySelector("[data-fullscreen]");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let current = -1;
let step = 0;

function show(index, animate = false) {
  const { element, targets } = slides[current];
  step = index;
  element.setAttribute("data-storyboard", "");
  element.removeAttribute("data-motion");
  for (const target of targets) {
    target.toggleAttribute("data-active-step", target.dataset.step?.split(" ").includes(String(step)));
    target.toggleAttribute("data-unrevealed",
      step < Number(target.dataset.reveal ?? 0) || step >= Number(target.dataset.until ?? Infinity));
  }
  if (animate && !reducedMotion.matches) {
    // Consecutive steps can animate the same card; restart its CSS animation.
    void element.offsetWidth;
    element.setAttribute("data-motion", "");
  }
  syncNavigation();
}

function activate(index) {
  if (index === current) return;
  if (current >= 0) slides[current].element.removeAttribute("data-motion");
  current = index;
  const { element } = slides[index];
  jump.value = element.id;
  count.textContent = `${index + 1} / ${slides.length}`;
  const anchor = `#${element.id}`;
  if (location.hash !== anchor) history.replaceState(history.state, "", anchor);
  show(0);
}

function go(index) {
  if (!slides[index]) return;
  slides[index].element.scrollIntoView({ block: "start", behavior: "instant" });
  activate(index);
}

function syncNavigation() {
  const lastStep = Math.max(slides[current].events.length - 1, 0);
  const atFirstStep = step === 0;
  const atLastStep = step >= lastStep;
  previous.disabled = current === 0 && atFirstStep;
  next.disabled = current === slides.length - 1 && atLastStep;
  const backAction = atFirstStep ? "Previous slide" : "Previous animation step";
  const forwardAction = atLastStep ? "Next slide" : "Next animation step";
  previous.setAttribute("aria-label", backAction);
  previous.title = `${backAction} (←)`;
  next.setAttribute("aria-label", forwardAction);
  next.title = `${forwardAction} (→)`;
}

function forwardStep() {
  const lastStep = Math.max(slides[current].events.length - 1, 0);
  if (step < lastStep) show(step + 1, true);
  else go(current + 1);
}

function backStep() {
  if (step > 0) show(step - 1);
  else if (current > 0) {
    go(current - 1);
    show(Math.max(slides[current].events.length - 1, 0));
  }
}

previous.addEventListener("click", backStep);
next.addEventListener("click", forwardStep);
jump.addEventListener("change", () => go(jump.selectedIndex));

function toggleFullscreen() {
  if (!fullscreen || fullscreen.hidden) return;
  const change = document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen();
  change.catch(() => {
    // A browser can deny fullscreen, for example in an embedded deck.
  });
}

if (fullscreen && document.fullscreenEnabled) {
  fullscreen.hidden = false;
  fullscreen.addEventListener("click", toggleFullscreen);
  document.addEventListener("fullscreenchange", () => {
    const action = document.fullscreenElement ? "Exit full screen" : "Enter full screen";
    fullscreen.setAttribute("aria-label", action);
    fullscreen.title = `${action} (F)`;
  });
}

document.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey
      || event.target.closest("select, pre")) return;
  const action = {
    ArrowLeft: backStep,
    ArrowRight: forwardStep,
    PageUp: backStep,
    PageDown: forwardStep,
    f: toggleFullscreen,
  }[event.key];
  if (!action) return;
  event.preventDefault();
  action();
});

let scrollFrame;
function followScroll() {
  if (scrollFrame) return;
  scrollFrame = requestAnimationFrame(() => {
    scrollFrame = undefined;
    const readingLine = innerHeight * 0.4;
    const index = slides.findIndex(({ element }) => element.getBoundingClientRect().bottom > readingLine);
    if (index >= 0) activate(index);
  });
}

const indexFromHash = () => slides.findIndex(({ element }) => `#${element.id}` === location.hash);
slides.forEach(({ element }, index) => {
  const title = document.getElementById(element.getAttribute("aria-labelledby")).textContent;
  jump.add(new Option(`${index + 1}. ${title}`, element.id));
});
go(Math.max(0, indexFromHash()));
window.addEventListener("scroll", followScroll, { passive: true });
window.addEventListener("resize", followScroll);
window.addEventListener("hashchange", () => go(indexFromHash()));

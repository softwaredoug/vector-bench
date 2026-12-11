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
credit.append(creditLink);
document.body.append(credit);

function eventIndex({ dataset }) {
  return Number(dataset.reveal ?? dataset.step.split(" ")[0]);
}

const jump = document.querySelector("[data-jump]");
const count = document.querySelector("[data-count]");
const previous = document.querySelector("[data-prev]");
const next = document.querySelector("[data-next]");
const fullscreen = document.querySelector("[data-fullscreen]");
const controls = document.querySelector(".animation-controls");
const label = document.querySelector("[data-event-label]");
const back = document.querySelector("[data-event-back]");
const toggle = document.querySelector("[data-event-toggle]");
const forward = document.querySelector("[data-event-forward]");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const stageDuration = 2300;
let current = -1;
let step, timer, deadline, remaining;
let playing = false;
let finished = false;

function syncControls() {
  const { events } = slides[current];
  controls.hidden = events.length < 2;
  label.textContent = `${step + 1}/${events.length} · ${events[step]}`;
  back.disabled = step === 0;
  forward.disabled = step === events.length - 1;
  const action = playing ? "Pause animation" : finished ? "Replay animation" : "Play animation";
  toggle.textContent = playing ? "Ⅱ" : "▶";
  toggle.setAttribute("aria-label", action);
  toggle.title = action;
}

function show(index, animate) {
  const { element, targets } = slides[current];
  step = index;
  remaining = stageDuration;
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
  syncControls();
}

function schedule() {
  deadline = performance.now() + remaining;
  timer = setTimeout(() => {
    if (step === slides[current].events.length - 1) {
      playing = false;
      finished = true;
      syncControls();
    } else {
      show(step + 1, true);
      schedule();
    }
  }, remaining);
}

function restart(autoplay) {
  clearTimeout(timer);
  const { element } = slides[current];
  playing = autoplay;
  finished = false;
  element.removeAttribute("data-paused");
  show(0, autoplay);
  if (autoplay) schedule();
}

function activate(index) {
  if (index === current) return;
  if (current >= 0) slides[current].element.removeAttribute("data-motion");
  current = index;
  const { element } = slides[index];
  jump.value = element.id;
  count.textContent = `${index + 1} / ${slides.length}`;
  previous.disabled = index === 0;
  next.disabled = index === slides.length - 1;
  const anchor = `#${element.id}`;
  if (location.hash !== anchor) history.replaceState(history.state, "", anchor);
  restart(false);
}

function go(index) {
  if (!slides[index]) return;
  slides[index].element.scrollIntoView({ block: "start", behavior: "instant" });
  activate(index);
}

function moveStep(direction) {
  const target = step + direction;
  if (target < 0 || target >= slides[current].events.length) return;
  clearTimeout(timer);
  playing = false;
  finished = target === slides[current].events.length - 1;
  slides[current].element.removeAttribute("data-paused");
  show(target, direction > 0);
}

toggle.addEventListener("click", () => {
  const { element } = slides[current];
  if (playing) {
    clearTimeout(timer);
    remaining = Math.max(0, deadline - performance.now());
    playing = false;
    element.setAttribute("data-paused", "");
  } else if (finished) {
    restart(true);
    return;
  } else {
    playing = true;
    element.removeAttribute("data-paused");
    schedule();
  }
  syncControls();
});
back.addEventListener("click", () => moveStep(-1));
forward.addEventListener("click", () => moveStep(1));
previous.addEventListener("click", () => go(current - 1));
next.addEventListener("click", () => go(current + 1));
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
    ArrowLeft: () => moveStep(-1),
    ArrowRight: () => moveStep(1),
    PageUp: () => go(current - 1),
    PageDown: () => go(current + 1),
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
for (const control of [jump, previous, next]) control.hidden = false;
go(Math.max(0, indexFromHash()));
window.addEventListener("scroll", followScroll, { passive: true });
window.addEventListener("resize", followScroll);
window.addEventListener("hashchange", () => go(indexFromHash()));

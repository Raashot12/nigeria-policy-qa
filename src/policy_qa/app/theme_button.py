"""The "Light / dark" button, and two things on the page that only a browser script can do.

Streamlit already has a light and dark setting, which it remembers for each visitor, but it hides
it in the corner menu and gives Python no way to change it. This button presses that setting, so
the page changes at once and keeps the answer on screen. If a later Streamlit moves the setting,
the button saves the choice itself and reloads the page.

Two more jobs, because Python can't do them. The page moves to the newest question (the ``question``
given in ``data``), or its answer would arrive below the screen. And on a phone the sidebar covers
the page, and Streamlit leaves it open after a button in it is pressed, so the script closes it.
"""

from streamlit.components.v2 import component

HTML = """
<button type="button" title="Switch between light and dark">
  <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
    <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.5"/>
    <path d="M8 1.5a6.5 6.5 0 0 1 0 13z" fill="currentColor"/>
  </svg>
  Light / dark
</button>
"""

CSS = """
button {
  display: inline-flex; align-items: center; gap: 0.5rem; min-height: 2.5rem;
  padding: 0.25rem 0.75rem; white-space: nowrap; cursor: pointer;
  font: inherit; color: var(--st-text-color); background: var(--st-background-color);
  border: 1px solid var(--st-border-color); border-radius: var(--st-button-radius);
}
button:hover { border-color: var(--st-primary-color); }
button:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
"""

JS = """
const find = (id) => document.querySelector(`[data-testid="${id}"]`);

async function waitFor(id) {
  for (let i = 0; i < 20 && !find(id); i++) await new Promise((r) => setTimeout(r, 25));
  return find(id);
}

function isDark(element) {
  const probe = document.createElement("span");
  probe.style.color = getComputedStyle(element).getPropertyValue("--st-background-color");
  document.body.append(probe);
  const [r, g, b] = getComputedStyle(probe).color.match(/[\\d.]+/g).map(Number);
  probe.remove();
  return r + g + b < 384;
}

function closeSidebarOnPhone(event) {
  const sidebar = event.target.closest?.('[data-testid="stSidebar"]');
  const pressed = event.target.closest?.('[data-testid="stButton"] button');
  if (sidebar && pressed && window.innerWidth < 768) {
    setTimeout(() => find("stSidebarCollapseButton")?.querySelector("button")?.click(), 150);
  }
}

// Keeps the question at the top of the screen while its answer arrives, until the visitor acts.
function follow(question) {
  if (window.policyQaQuestion === question) return;
  window.policyQaQuestion = question;
  if (!question) return;
  const acts = ["wheel", "touchmove", "pointerdown", "keydown"];
  const started = Date.now();
  const stop = () => {
    clearInterval(timer);
    acts.forEach((act) => window.removeEventListener(act, stop));
  };
  const timer = setInterval(() => {
    if (window.policyQaQuestion !== question || Date.now() - started > 90000) return stop();
    document.querySelector(`.st-key-${question}`)?.scrollIntoView({ block: "start" });
  }, 250);
  acts.forEach((act) => window.addEventListener(act, stop, { passive: true }));
}

export default function ({ parentElement, setTriggerValue, data }) {
  follow(data?.question);
  if (!window.policyQaSidebar) {
    window.policyQaSidebar = true;
    document.addEventListener("click", closeSidebarOnPhone);
  }
  const button = parentElement.querySelector("button");
  button.onclick = async () => {
    const next = isDark(button) ? "Light" : "Dark";
    const item = `stMainMenuItem-theme-${next}`;
    const menu = find("stMainMenu")?.querySelector("button") ?? find("stMainMenuButton");
    if (!find(item)) menu?.click();
    const choice = await waitFor(item);
    if (choice) {
      choice.click();
      if (find(item)) menu?.click();
      button.focus();
      setTimeout(() => setTriggerValue("switched", next), 300);  // Python redraws the logo
    } else {
      localStorage.setItem(`stActiveTheme-${location.pathname}-v2`, JSON.stringify(next));
      location.reload();
    }
  };
}
"""

theme_button = component("light_dark", html=HTML, css=CSS, js=JS)

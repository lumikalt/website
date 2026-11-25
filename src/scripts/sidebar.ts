// Hides and shows the site graph on the right.
// The choice is kept in localStorage and applied to <html>, which is swapped on navigation.

const KEY = "graph-hidden";

// on a phone the graph takes a third of the screen, so it starts hidden until the reader chooses
function stored() {
  try {
    const value = localStorage.getItem(KEY);

    if (value !== null) return value === "1";
  } catch {
    // no stored choice
  }

  return matchMedia("(max-width: 700px)").matches;
}

let hidden = stored();

function apply() {
  document.documentElement.classList.toggle("graph-hidden", hidden);

  const button = document.querySelector<HTMLButtonElement>(".graph-toggle");

  if (!button) return;

  button.textContent = hidden ? "show graph" : "hide graph";
  button.setAttribute("aria-pressed", String(hidden));
}

function setup() {
  const button = document.querySelector<HTMLButtonElement>(".graph-toggle");

  if (button && !button.dataset.ready) {
    button.dataset.ready = "1";
    button.addEventListener("click", () => {
      hidden = !hidden;

      try {
        localStorage.setItem(KEY, hidden ? "1" : "0");
      } catch {
        // the choice just does not outlive the page
      }

      apply();
    });
  }

  apply();
}

document.addEventListener("astro:page-load", setup);
document.addEventListener("astro:after-swap", apply);

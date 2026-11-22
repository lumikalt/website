// A git graph in the sidebar for posts that show project files.
// It lists the stages (milestone commits) the post covers and opens the
// commits of the stage whose code block is currently being read.

interface Commit {
  sha: string;
  date: string;
  subject: string;
}

interface Stage {
  id: string;
  title: string;
  rev: string;
  date: string;
  commits: Commit[];
}

interface Data {
  project: string;
  stages: Stage[];
}

let data: Data | undefined;
let currentId: string | undefined;
let frame: number | undefined;

const panel = () => document.querySelector<HTMLElement>(".git-panel");

function el(tag: string, className: string, text?: string) {
  const node = document.createElement(tag);

  node.className = className;

  if (text !== undefined) node.textContent = text;

  return node;
}

function render() {
  const root = panel();

  if (!root) return;

  if (!data) {
    root.hidden = true;
    root.replaceChildren();

    return;
  }

  root.hidden = false;

  const rail = el("ol", "git-rail");

  for (const stage of data.stages) {
    const open = stage.id === currentId;
    const item = el("li", `git-stage${open ? " open" : ""}`);

    item.dataset.stage = stage.id;

    // oldest first, so the lane reads top to bottom and the milestone ends the stage
    if (open) {
      const others = stage.commits.slice(0, -1);

      if (others.length) {
        const commits = el("ol", "git-commits");

        for (const commit of others) {
          const row = el("li", "git-row git-commit");

          row.append(
            el("span", "git-node"),
            el("span", "git-sha", commit.sha),
            el("span", "git-subject", commit.subject)
          );
          commits.append(row);
        }

        item.append(commits);
      }
    }

    // the milestone commit is the square, the rest are dots
    const head = el("div", "git-row git-milestone");

    head.append(
      el("span", "git-node"),
      el("span", "git-sha", stage.rev),
      el("span", "git-title", stage.title)
    );
    item.append(head);

    if (!open) {
      item.append(
        el(
          "div",
          "git-collapsed",
          `${stage.commits.length} commit${stage.commits.length === 1 ? "" : "s"}`
        )
      );
    }

    rail.append(item);
  }

  root.replaceChildren(el("div", "git-heading", `git · ${data.project}`), rail);

  // keep the open stage in view without moving the page
  const open = root.querySelector<HTMLElement>(".git-stage.open");

  if (open) {
    root.scrollTo({
      top: open.offsetTop - 32,
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"
    });
  }
}

// the stage of the code block closest to the middle of the screen
function pick() {
  frame = undefined;

  if (!data) return;

  const figures = [
    ...document.querySelectorAll<HTMLElement>(".project-file[data-stage]")
  ];

  let stage = figures[0]?.dataset.stage ?? data.stages[0]?.id;

  for (const figure of figures) {
    if (figure.getBoundingClientRect().top < innerHeight * 0.55) {
      stage = figure.dataset.stage;
    }
  }

  if (stage !== currentId) {
    currentId = stage;
    render();
  }
}

function schedule() {
  frame ??= requestAnimationFrame(pick);
}

function load() {
  const script = document.querySelector("#project-graph-data");

  data = script ? (JSON.parse(script.textContent ?? "null") as Data) : undefined;
  currentId = undefined;
  pick();
  render();
}

// the page scrolls inside .frame, so listen to every scroll in the capture phase
document.addEventListener("scroll", schedule, { capture: true, passive: true });
document.addEventListener("astro:page-load", load);

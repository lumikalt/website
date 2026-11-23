// Stage bar and file explorer for posts that are split into project stages
// (see utils/remark-project-file.ts).
//
// The bar is a fixed overlay with one node per stage of the project. Picking a
// node shows that stage's section of the post and a file explorer for the
// whole project as it was then. Without JS every section is simply shown.

interface Commit {
  sha: string;
  date: string;
  subject: string;
}

interface FileEntry {
  path: string;
  status: "added" | "modified" | "same";
}

interface Stage {
  // the intro comes before any commit, so it has no files to explore
  root?: boolean;
  id: string;
  title: string;
  rev: string;
  commits: Commit[];
  files: FileEntry[];
}

interface Data {
  project: string;
  intro?: boolean;
  stages: Stage[];
}

interface State {
  data: Data;
  bar: HTMLElement;
  current: string;
}

let state: State | undefined;

const fragments = new Map<string, Promise<string>>();
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = "",
  text?: string
) {
  const node = document.createElement(tag);

  node.className = className;

  if (text !== undefined) node.textContent = text;

  return node;
}

// ---------------------------------------------------------------- explorer

// the highlighted <pre> of a file lives on its own static page
function fragment(url: string) {
  let found = fragments.get(url);

  if (!found) {
    found = fetch(url)
      .then(response => {
        if (!response.ok) throw new Error(String(response.status));

        return response.text();
      })
      .then(html => new DOMParser().parseFromString(html, "text/html").body.innerHTML);
    fragments.set(url, found);
  }

  return found;
}

function explorer(data: Data, stage: Stage) {
  const root = el("div", "explorer");
  const tree = el("div", "explorer-tree");
  const view = el("div", "explorer-view");
  const bar = el("div", "explorer-bar");
  const name = el("span", "explorer-name");
  const toggle = el("button", "explorer-toggle");
  const body = el("div", "explorer-body");

  toggle.type = "button";
  bar.append(name, toggle);
  view.append(bar, body);
  root.append(tree, view);

  let selected = "";
  let variant: "full" | "diff" = "full";
  let token = 0;

  const open = async (file: FileEntry) => {
    const mine = ++token;
    const canDiff = file.status !== "same";

    selected = file.path;

    // a file the stage did not touch has no diff to show
    if (!canDiff) variant = "full";

    // the full view of a changed file has its changed lines marked
    name.textContent = file.path + (variant === "full" && file.status === "modified" ? " · changed lines marked" : "");
    toggle.hidden = !canDiff;
    toggle.textContent = variant === "diff" ? "show full file" : "show changes";
    tree.querySelectorAll("button.file").forEach(button => {
      button.classList.toggle("selected", (button as HTMLElement).dataset.path === file.path);
    });

    // paths are encoded one segment at a time, dotfiles included
    const url = `/explore/${data.project}/${stage.id}/${variant}/${file.path
      .split("/")
      .map(encodeURIComponent)
      .join("/")}/`;

    body.textContent = "loading…";

    try {
      const html = await fragment(url);

      if (mine === token) body.innerHTML = html;
    } catch {
      if (mine === token) body.textContent = "could not load this file";
    }
  };

  toggle.addEventListener("click", () => {
    variant = variant === "diff" ? "full" : "diff";
    void open(stage.files.find(file => file.path === selected)!);
  });

  // directories first, as a nested list
  type Node = { dirs: Map<string, Node>; files: FileEntry[] };
  const top: Node = { dirs: new Map(), files: [] };

  for (const file of stage.files) {
    let node = top;
    const parts = file.path.split("/");

    for (const part of parts.slice(0, -1)) {
      if (!node.dirs.has(part)) node.dirs.set(part, { dirs: new Map(), files: [] });

      node = node.dirs.get(part)!;
    }

    node.files.push(file);
  }

  const mark = { added: "+", modified: "~", same: "" };

  const list = (node: Node): HTMLElement => {
    const ul = el("ul");

    for (const [dirName, child] of [...node.dirs].sort(([a], [b]) => a.localeCompare(b))) {
      const li = el("li", "dir");
      const details = el("details");
      const summary = el("summary", "", dirName + "/");

      details.open = true;
      details.append(summary, list(child));
      li.append(details);
      ul.append(li);
    }

    for (const file of [...node.files].sort((a, b) => a.path.localeCompare(b.path))) {
      const li = el("li");
      const button = el("button", `file ${file.status}`);

      button.type = "button";
      button.dataset.path = file.path;
      button.append(
        el("span", "file-name", file.path.split("/").at(-1)),
        el("span", "file-mark", mark[file.status])
      );
      button.addEventListener("click", () => void open(file));
      li.append(button);
      ul.append(li);
    }

    return ul;
  };

  tree.append(list(top));
  tree.append(el("p", "explorer-legend", "+ new   ~ changed since the previous stage"));

  const first =
    stage.files.find(file => file.status !== "same") ?? stage.files[0];

  if (first) void open(first);

  return root;
}

// ------------------------------------------------------------------ stages

function sectionOf(id: string) {
  return document.querySelector<HTMLElement>(`.project-stage[data-stage="${id}"]`);
}

// a stage the post does not talk about still gets its explorer
function placeholder(stage: Stage) {
  const section = el("section", "project-stage generated");

  section.dataset.stage = stage.id;
  section.append(el("h2", "", stage.title));
  document.querySelector(".blog")?.append(section);

  return section;
}

function show(id: string) {
  if (!state) return;

  const { data, bar } = state;
  const stage = data.stages.find(candidate => candidate.id === id) ?? data.stages[0];

  state.current = stage.id;

  document.querySelectorAll<HTMLElement>(".project-stage").forEach(section => {
    const active = section.dataset.stage === stage.id;

    section.classList.toggle("active", active);

    // both the explorer and the link under it, not just the first of them
    if (!active) section.querySelectorAll(".explorer, .stage-next").forEach(node => node.remove());
  });

  const section = sectionOf(stage.id) ?? placeholder(stage);

  section.classList.add("active");

  if (!section.querySelector(".stage-next")) {
    if (!stage.root) section.append(explorer(data, stage));

    const next = data.stages[data.stages.indexOf(stage) + 1];

    if (next) {
      const link = el("a", "stage-next", `next: ${next.title} →`);

      link.href = `#${next.id}`;
      section.append(link);
    }
  }

  bar.querySelectorAll<HTMLElement>(".stage-node").forEach(node => {
    const active = node.dataset.stage === stage.id;

    node.classList.toggle("active", active);
    node.toggleAttribute("aria-current", active);

    if (active) node.setAttribute("aria-current", "step");
  });

  bar.querySelector(".stage-node.active")?.scrollIntoView({ inline: "center", block: "nearest" });
}

function activate(id: string, scroll: boolean) {
  const change = () => {
    show(id);

    if (scroll) {
      const frame = document.querySelector<HTMLElement>(".frame");
      const section = sectionOf(state?.current ?? id);

      // the page scrolls inside .frame
      frame?.scrollTo({ top: Math.max(0, (section?.offsetTop ?? 0) - 16) });
    }
  };

  // reuses the page dissolve, and nothing happens without support or with reduced motion
  if (document.startViewTransition && !reduced()) {
    document.startViewTransition(change);
  } else {
    change();
  }
}

function build(data: Data) {
  const bar = el("nav", "stage-bar");
  const list = el("ol");

  bar.setAttribute("aria-label", "Project stages");

  for (const stage of data.stages) {
    const item = el("li");
    const ticks = el("span", "stage-ticks");
    const node = el("a", "stage-node");

    // one tick per commit that leads up to this stage, the stage itself is the node
    for (const commit of stage.commits.slice(0, -1)) {
      const tick = el("span", "stage-tick");

      tick.title = `${commit.sha} ${commit.subject}`;
      ticks.append(tick);
    }

    node.href = `#${stage.id}`;
    node.dataset.stage = stage.id;
    node.title = stage.root ? stage.title : `${stage.rev} ${stage.title}`;
    node.append(el("span", "stage-dot"), el("span", "stage-label", stage.title));
    item.append(ticks, node);
    list.append(item);
  }

  bar.append(list);

  bar.addEventListener("click", event => {
    const node = (event.target as Element).closest<HTMLAnchorElement>(".stage-node");

    if (!node) return;

    event.preventDefault();
    history.pushState({}, "", `#${node.dataset.stage}`);
    activate(node.dataset.stage!, true);
  });

  // the bar is not inside the scrolling frame, so a wheel over it would scroll nothing
  // vertical turns go to the page and sideways ones are left to scroll the bar itself
  bar.addEventListener(
    "wheel",
    event => {
      if (Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;

      event.preventDefault();
      document.querySelector(".frame")?.scrollBy({ top: event.deltaY * (event.deltaMode === 1 ? 16 : 1) });
    },
    { passive: false }
  );

  // left and right only count while the bar has focus, the site graph uses the arrows too
  bar.addEventListener("keydown", event => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];

    if (!step || !state) return;

    const index = data.stages.findIndex(stage => stage.id === state!.current) + step;
    const target = data.stages[index];

    if (!target) return;

    event.preventDefault();
    history.pushState({}, "", `#${target.id}`);
    activate(target.id, true);
    bar.querySelector<HTMLElement>(`.stage-node[data-stage="${target.id}"]`)?.focus();
  });

  return bar;
}

function load() {
  state = undefined;
  document.querySelector(".stage-bar")?.remove();
  document.body.classList.remove("has-stages");

  const script = document.querySelector("#project-stages-data");

  if (!script) return;

  const data = JSON.parse(script.textContent ?? "null") as Data;

  // the intro is the first stop on the bar
  if (data.intro) {
    data.stages.unshift({ root: true, id: "intro", title: "intro", rev: "", commits: [], files: [] });
  }

  const bar = build(data);

  document.body.append(bar);
  document.body.classList.add("has-stages");
  state = { data, bar, current: data.stages[0].id };

  const wanted = location.hash.slice(1);
  const id = data.stages.some(stage => stage.id === wanted) ? wanted : data.stages[0].id;

  show(id);

  if (wanted === id) {
    const frame = document.querySelector<HTMLElement>(".frame");

    frame?.scrollTo({ top: Math.max(0, (sectionOf(id)?.offsetTop ?? 0) - 16) });
  }
}

// links to the next stage are plain hashes, ClientRouter does not turn them into navigations
document.addEventListener("click", event => {
  const link = (event.target as Element).closest?.<HTMLAnchorElement>("a.stage-next");

  if (!link || !state) return;

  event.preventDefault();
  history.pushState({}, "", link.hash);
  activate(link.hash.slice(1), true);
});

window.addEventListener("popstate", () => {
  if (state) activate(location.hash.slice(1) || state.data.stages[0].id, true);
});

document.addEventListener("astro:page-load", load);

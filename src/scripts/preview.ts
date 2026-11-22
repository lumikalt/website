// Hover cards for links to other pages of the site.

interface PageLink {
  id: string;
  title: string;
  excerpt: string;
  kind: string;
}

const offset = { x: 22, y: -30 };
const edge = 16;
const hideDelay = 65;

let hideTimer: number | undefined;
let current: HTMLAnchorElement | undefined;
const cache = new WeakMap<Element, Map<string, PageLink>>();

function pages() {
  const script = document.querySelector("#preview-data");

  if (!script) return undefined;

  let map = cache.get(script);

  if (!map) {
    const list: PageLink[] = JSON.parse(script.textContent ?? "[]");

    map = new Map(list.map(page => [page.id, page]));
    cache.set(script, map);
  }

  return map;
}

function lookup(link: HTMLAnchorElement) {
  if (link.closest(".hover-preview")) return undefined;

  // svg anchors have an SVGAnimatedString for .href, so read the attribute
  const href = link.getAttribute("href") ?? "";

  // links within the page, like the stage bar, are not other pages
  if (href.startsWith("#")) return undefined;

  const url = new URL(href, location.href);

  if (url.origin !== location.origin) return undefined;

  return pages()?.get(url.pathname.replace(/\/$/, "") || "/");
}

function card() {
  let el = document.querySelector<HTMLElement>(".hover-preview");

  if (el) return el;

  el = document.createElement("div");
  el.className = "hover-preview";
  el.setAttribute("role", "tooltip");
  el.setAttribute("aria-hidden", "true");
  el.innerHTML = `<div class="preview-bar"><span class="preview-light"></span><span class="preview-kind"></span></div>
<div class="preview-body"><strong class="preview-title"></strong><p class="preview-excerpt"></p></div>`;
  document.body.append(el);

  return el;
}

function place(el: HTMLElement, x: number, y: number) {
  const { width, height } = el.getBoundingClientRect();
  const left = Math.min(Math.max(x + offset.x, edge), innerWidth - width - edge);
  const top = Math.min(Math.max(y + offset.y, edge), innerHeight - height - edge);

  el.style.left = `${Math.round(left)}px`;
  el.style.top = `${Math.round(top)}px`;
}

function show(link: HTMLAnchorElement, x: number, y: number) {
  const page = lookup(link);

  if (!page) return;

  clearTimeout(hideTimer);
  current = link;

  const el = card();

  el.querySelector(".preview-kind")!.textContent = `${page.kind} ${page.id}`;
  el.querySelector(".preview-title")!.textContent = page.title;
  el.querySelector(".preview-excerpt")!.textContent = page.excerpt;
  place(el, x, y);
  el.setAttribute("aria-hidden", "false");
  link.setAttribute("aria-describedby", "preview-card");
  el.id = "preview-card";
  el.classList.remove("visible");
  // restart the dissolve in animation
  void el.offsetWidth;
  el.classList.add("visible");
}

function hide() {
  const el = document.querySelector<HTMLElement>(".hover-preview");

  current?.removeAttribute("aria-describedby");
  current = undefined;
  el?.classList.remove("visible");
  el?.setAttribute("aria-hidden", "true");
}

function hideSoon() {
  clearTimeout(hideTimer);
  hideTimer = window.setTimeout(hide, hideDelay);
}

function linkOf(event: Event) {
  return (event.target as Element | null)?.closest?.("a[href]") as
    | HTMLAnchorElement
    | null
    | undefined;
}

document.addEventListener("pointerover", event => {
  if (event.pointerType === "touch") return;

  const link = linkOf(event);

  if (link) show(link, event.clientX, event.clientY);
});

document.addEventListener("pointermove", event => {
  const link = linkOf(event);
  const el = document.querySelector<HTMLElement>(".hover-preview.visible");

  if (link && el && link === current) place(el, event.clientX, event.clientY);
});

document.addEventListener("pointerout", event => {
  if (linkOf(event)) hideSoon();
});

document.addEventListener("focusin", event => {
  const link = linkOf(event);

  if (!link) return;

  const rect = link.getBoundingClientRect();

  show(link, rect.left, rect.bottom);
});

document.addEventListener("focusout", hideSoon);
document.addEventListener("scroll", hide, { capture: true, passive: true });
document.addEventListener("astro:before-swap", hide);
document.addEventListener("keydown", event => {
  if (event.key === "Escape") hide();
});

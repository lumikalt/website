import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY
} from "d3-force";
import { drag } from "d3-drag";
import { select } from "d3-selection";

interface GraphNode {
  id: string;
  href: string;
  title: string;
  kind: "page" | "post" | "external";
  x: number;
  y: number;
  vx: number;
  vy: number;
  fx?: number | null;
  fy?: number | null;
}

interface GraphData {
  current: string;
  nodes: GraphNode[];
  edges: [string, string][];
}

const svgNs = "http://www.w3.org/2000/svg";
// ring is the outline shape around the core, hit is the pointer target
const size = { core: 2, ring: 8, halo: 11, hit: 15 };
const labelHeight = 14;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

let mounted:
  | { container: HTMLElement; setCurrent: () => void; dispose: () => void }
  | undefined;

function element<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number> = {}
) {
  const el = document.createElementNS(svgNs, tag);

  for (const [key, value] of Object.entries(attrs)) {
    el.setAttribute(key, String(value));
  }

  return el;
}

// the outline around a node: pages are squares, posts circles and everything else diamonds
function outline(node: GraphNode, half: number, className: string) {
  if (node.kind === "post") {
    return element("circle", { class: className, r: half });
  }

  if (node.kind === "external") {
    const d = half * 1.3;

    return element("polygon", {
      class: className,
      points: `0,${-d} ${d},0 0,${d} ${-d},0`
    });
  }

  return element("rect", {
    class: className,
    x: -half,
    y: -half,
    width: half * 2,
    height: half * 2
  });
}

function mount(container: HTMLElement) {
  const data: GraphData = JSON.parse(
    container.querySelector("[data-graph-data]")!.textContent!
  );
  const svg = container.querySelector("svg")!;
  const fallback = container.querySelector<HTMLElement>(".graph-fallback")!;

  fallback.hidden = true;
  svg.replaceChildren();

  const nodes = data.nodes.map(node => ({ ...node }));
  const byId = new Map(nodes.map(node => [node.id, node]));
  const edges = data.edges.map(([a, b]) => ({
    source: byId.get(a)!,
    target: byId.get(b)!
  }));

  const neighbours = new Map<string, Set<string>>(
    nodes.map(node => [node.id, new Set()])
  );

  for (const edge of edges) {
    neighbours.get(edge.source.id)!.add(edge.target.id);
    neighbours.get(edge.target.id)!.add(edge.source.id);
  }

  const edgeLayer = element("g", { class: "graph-edges" });
  const nodeLayer = element("g", { class: "graph-nodes" });

  svg.append(edgeLayer, nodeLayer);

  const edgeEls = edges.map(() => {
    const line = element("line");

    edgeLayer.append(line);

    return line;
  });

  const nodeEls = new Map<string, SVGAElement>();
  const labelEls = new Map<string, SVGTextElement>();

  for (const node of nodes) {
    const link = element("a", {
      class: "graph-node",
      href: node.href,
      "aria-label": `Open ${node.title}`,
      "data-kind": node.kind
    });

    if (node.kind === "external") {
      link.setAttribute("target", "_blank");
      link.setAttribute("rel", "noreferrer");
    }

    const label = element("text", {
      class: "node-label",
      x: 0,
      y: size.ring + 14,
      "text-anchor": "middle"
    });

    label.textContent = node.title;
    labelEls.set(node.id, label);
    link.append(
      element("circle", { class: "node-hit-area", r: size.hit }),
      outline(node, size.halo, "node-halo"),
      outline(node, size.ring, "node-ring"),
      element("rect", {
        class: "node-core",
        x: -size.core,
        y: -size.core,
        width: size.core * 2,
        height: size.core * 2
      }),
      label
    );
    nodeLayer.append(link);
    nodeEls.set(node.id, link as unknown as SVGAElement);
  }

  let width = 0;
  let height = 0;

  // leave room for the ring, and for the label below the node
  const limitX = (x: number) => Math.max(24, Math.min(width - 24, x));
  const limitY = (y: number) => Math.max(24, Math.min(height - 36, y));

  const clamp = (node: GraphNode) => {
    node.x = limitX(node.x);
    node.y = limitY(node.y);
  };

  const labelWidths = new Map<string, number>();

  const measure = () => {
    for (const node of nodes) {
      const label = labelEls.get(node.id)!;

      labelWidths.set(
        node.id,
        label.getComputedTextLength?.() || node.title.length * 8
      );
    }
  };

  // greedy by priority: a label is hidden when it would touch another label or node
  const layoutLabels = () => {
    const rank = (node: GraphNode) => {
      const el = nodeEls.get(node.id)!;

      return (
        (el.classList.contains("focused") ? 8 : 0) +
        (el.classList.contains("current") ? 4 : 0) +
        (el.classList.contains("linked") ? 2 : 0)
      );
    };

    type Box = { x0: number; y0: number; x1: number; y1: number };
    const hits = (a: Box, b: Box) =>
      a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;

    const nodeBoxes = new Map<string, Box>(
      nodes.map(node => [
        node.id,
        {
          x0: node.x - size.halo,
          y0: node.y - size.halo,
          x1: node.x + size.halo,
          y1: node.y + size.halo
        }
      ])
    );
    const placed: Box[] = [];

    [...nodes]
      .sort((a, b) => rank(b) - rank(a))
      .forEach(node => {
        const w = (labelWidths.get(node.id) ?? 0) + 4;
        // slide the label sideways rather than letting it clip at the edge
        const cx = Math.max(w / 2 + 2, Math.min(width - w / 2 - 2, node.x));
        const box = {
          x0: cx - w / 2,
          y0: node.y + size.ring + 2,
          x1: cx + w / 2,
          y1: node.y + size.ring + 2 + labelHeight
        };

        labelEls.get(node.id)!.setAttribute("x", String(Math.round(cx - node.x)));

        const clear =
          box.y1 <= height &&
          !placed.some(other => hits(box, other)) &&
          !nodes.some(
            other => other !== node && hits(box, nodeBoxes.get(other.id)!)
          );

        // the focused label is always shown
        const show = clear || rank(node) >= 8;

        labelEls.get(node.id)!.classList.toggle("hidden", !show);

        if (show) placed.push(box);
      });
  };

  const paint = () => {
    edges.forEach((edge, i) => {
      const line = edgeEls[i];

      line.setAttribute("x1", String(Math.round(edge.source.x)));
      line.setAttribute("y1", String(Math.round(edge.source.y)));
      line.setAttribute("x2", String(Math.round(edge.target.x)));
      line.setAttribute("y2", String(Math.round(edge.target.y)));
    });

    for (const node of nodes) {
      nodeEls
        .get(node.id)!
        .setAttribute(
          "transform",
          `translate(${Math.round(node.x)} ${Math.round(node.y)})`
        );
    }

    layoutLabels();
  };

  // keeps posts and pages loosely grouped
  const clusters = (alpha: number) => {
    const centroid = new Map<string, { x: number; y: number; n: number }>();

    for (const node of nodes) {
      const c = centroid.get(node.kind) ?? { x: 0, y: 0, n: 0 };

      c.x += node.x;
      c.y += node.y;
      c.n++;
      centroid.set(node.kind, c);
    }

    for (const node of nodes) {
      const c = centroid.get(node.kind)!;

      node.vx += (c.x / c.n - node.x) * 0.12 * alpha;
      node.vy += (c.y / c.n - node.y) * 0.12 * alpha;
    }
  };

  const simulation = forceSimulation(nodes as any)
    .alphaDecay(0.045)
    .stop();

  const resize = () => {
    const rect = svg.getBoundingClientRect();
    const previousWidth = width;
    const previousHeight = height;

    width = Math.max(1, Math.round(rect.width));
    height = Math.max(1, Math.round(rect.height));
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const side = Math.min(width, height);

    if (previousWidth === 0) {
      // golden-angle spiral, home in the middle
      nodes.forEach((node, i) => {
        const angle = i * 2.399963;
        const dist = i === 0 ? 0 : 14 * Math.sqrt(i + 0.5) + side * 0.1;

        node.x = width / 2 + Math.cos(angle) * dist;
        node.y = height / 2 + Math.sin(angle) * dist;
      });
    } else {
      for (const node of nodes) {
        node.x *= width / previousWidth;
        node.y *= height / previousHeight;
      }
    }

    simulation
      .force(
        "link",
        forceLink(edges as any)
          .distance(Math.min(150, side * 0.38))
          .strength(0.25)
      )
      .force("charge", forceManyBody().strength(-Math.min(600, side * side * 0.0035)))
      .force("collide", forceCollide(42).strength(0.8))
      .force("x", forceX(width / 2).strength(0.05))
      .force("y", forceY(height / 2).strength(0.02))
      .force("clusters", clusters as any);
  };

  const settle = () => {
    if (reducedMotion.matches) {
      simulation.stop().tick(160);
      nodes.forEach(clamp);
      paint();
    } else {
      simulation.alpha(0.45).restart();
    }
  };

  simulation.on("tick", () => {
    nodes.forEach(clamp);
    paint();
  });

  measure();
  // the pixel font changes label widths once it loads
  void document.fonts?.ready.then(() => {
    measure();
    layoutLabels();
  });

  resize();
  simulation.tick(200);
  paint();
  settle();

  const observer = new ResizeObserver(() => {
    const rect = svg.getBoundingClientRect();

    // hidden, or shown again at the size it had, the layout stays as it was
    if (rect.width === 0 || rect.height === 0) return;
    if (Math.round(rect.width) === width && Math.round(rect.height) === height) return;

    resize();
    settle();
  });

  observer.observe(svg);

  // highlight a node and its neighbours
  const highlight = (node?: GraphNode) => {
    const linked = node ? neighbours.get(node.id)! : undefined;

    container.classList.toggle("has-focus", Boolean(node));
    edges.forEach((edge, i) => {
      edgeEls[i].classList.toggle(
        "lit",
        Boolean(node) &&
          (edge.source.id === node!.id || edge.target.id === node!.id)
      );
    });

    for (const other of nodes) {
      const el = nodeEls.get(other.id)!;

      el.classList.toggle("focused", other.id === node?.id);
      el.classList.toggle("linked", Boolean(linked?.has(other.id)));
    }

    layoutLabels();
  };

  for (const node of nodes) {
    const el = nodeEls.get(node.id)!;

    el.addEventListener("pointerenter", () => highlight(node));
    el.addEventListener("pointerleave", () => highlight());
    el.addEventListener("focus", () => highlight(node));
    el.addEventListener("blur", () => highlight());
  }

  select(nodeLayer)
    .selectAll<SVGAElement, GraphNode>("a")
    .data(nodes)
    .call(
      drag<SVGAElement, GraphNode>()
        .on("start", (event, node) => {
          if (!reducedMotion.matches) simulation.alphaTarget(0.12).restart();

          node.fx = node.x;
          node.fy = node.y;
        })
        .on("drag", (event, node) => {
          node.fx = limitX(event.x);
          node.fy = limitY(event.y);

          if (reducedMotion.matches) {
            simulation.tick();
            paint();
          }
        })
        .on("end", (event, node) => {
          simulation.alphaTarget(0);
          node.fx = null;
          node.fy = null;

          if (reducedMotion.matches) {
            simulation.tick(30);
            paint();
          }
        })
    );

  // arrow keys nudge the focused node, shift for bigger steps
  nodeLayer.addEventListener("keydown", event => {
    const key = (event as KeyboardEvent).key;
    const step = (event as KeyboardEvent).shiftKey ? 24 : 8;
    const delta: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step]
    };

    if (!delta[key]) return;

    const id = (event.target as Element).closest("a")?.getAttribute("href");
    const node = nodes.find(n => n.href === id);

    if (!node) return;

    event.preventDefault();
    node.x += delta[key][0];
    node.y += delta[key][1];
    clamp(node);
    paint();
    settle();
  });

  // the graph lives in a persisted element, so the current page changes under it
  const setCurrent = () => {
    const id = location.pathname.replace(/\/$/, "") || "/";

    for (const node of nodes) {
      nodeEls.get(node.id)!.classList.toggle("current", node.id === id);
    }

    layoutLabels();
  };

  setCurrent();

  return {
    setCurrent,
    dispose: () => {
      simulation.stop();
      observer.disconnect();
    }
  };
}

function init() {
  const container = document.querySelector<HTMLElement>(".link-graph");

  // a persisted graph survives navigation, only the current page changes
  if (mounted && container === mounted.container) {
    mounted.setCurrent();

    return;
  }

  mounted?.dispose();
  mounted = undefined;

  if (!container) return;

  try {
    mounted = { container, ...mount(container) };
  } catch (error) {
    console.error(error);
    container.querySelector<HTMLElement>(".graph-fallback")!.hidden = false;
  }
}

document.addEventListener("astro:page-load", init);

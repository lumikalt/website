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
  kind: "page" | "post";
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
const radius = { current: 6, normal: 4, hit: 15 };
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

let dispose: (() => void) | undefined;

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

// pages are squares, posts are circles, and the current page is lavender via css
function shape(node: GraphNode, size: number) {
  if (node.kind === "post") {
    return element("circle", { r: size });
  }

  return element("rect", {
    x: -size,
    y: -size,
    width: size * 2,
    height: size * 2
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

  for (const node of nodes) {
    const isCurrent = node.id === data.current;
    const link = element("a", {
      class: `graph-node${isCurrent ? " current" : ""}`,
      href: node.href,
      "aria-label": `Open ${node.title}`,
      "data-kind": node.kind
    });

    const label = element("text", { x: 12, y: 5 });

    label.textContent = node.title;
    link.append(
      element("circle", { class: "node-hit-area", r: radius.hit }),
      shape(node, isCurrent ? radius.current : radius.normal),
      label
    );
    nodeLayer.append(link);
    nodeEls.set(node.id, link as unknown as SVGAElement);
  }

  let width = 0;
  let height = 0;

  const clamp = (node: GraphNode) => {
    node.x = Math.max(16, Math.min(width - 16, node.x));
    node.y = Math.max(16, Math.min(height - 16, node.y));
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
          .distance(Math.min(140, side * 0.28))
          .strength(0.25)
      )
      .force("charge", forceManyBody().strength(-Math.min(240, side * side * 0.0008)))
      .force("collide", forceCollide(34).strength(0.8))
      .force("x", forceX(width / 2).strength(0.035))
      .force("y", forceY(height / 2).strength(0.045))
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

  resize();
  simulation.tick(40);
  paint();
  settle();

  const observer = new ResizeObserver(() => {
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
          node.fx = Math.max(16, Math.min(width - 16, event.x));
          node.fy = Math.max(16, Math.min(height - 16, event.y));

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

  return () => {
    simulation.stop();
    observer.disconnect();
  };
}

function init() {
  dispose?.();
  dispose = undefined;

  const container = document.querySelector<HTMLElement>(".link-graph");

  if (!container) return;

  try {
    dispose = mount(container);
  } catch (error) {
    console.error(error);
    container.querySelector<HTMLElement>(".graph-fallback")!.hidden = false;
  }
}

document.addEventListener("astro:before-swap", () => {
  dispose?.();
  dispose = undefined;
});
document.addEventListener("astro:page-load", init);

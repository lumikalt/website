// Builds the masks used by the ASCII dissolve page transition.
// Each level is a tile of 2px cells that are either solid or empty,
// and cells only ever get added as the level rises so the dissolve is monotonic.

const levels = 8;
const cell = 2;
const cols = 96;
const rows = 72;
// above 1 makes the hidden (black) cells win for most of the dissolve
const skew = 2.2;
const styleId = "dissolve-masks";

function seeded(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

function buildCss() {
  const rand = seeded(1337);
  const threshold = Array.from({ length: cols * rows }, () => rand());

  const canvas = document.createElement("canvas");
  canvas.width = cols * cell;
  canvas.height = rows * cell;

  const ctx = canvas.getContext("2d");

  if (!ctx) return "";

  const masks: string[] = [];

  for (let level = 0; level <= levels; level++) {
    const density = (level / levels) ** skew;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (let i = 0; i < threshold.length; i++) {
      const x = (i % cols) * cell;
      const y = Math.floor(i / cols) * cell;

      if (threshold[i] < density) ctx.fillRect(x, y, cell, cell);
    }

    masks.push(`url("${canvas.toDataURL()}")`);
  }

  const frame = (name: string, order: number[]) =>
    `@keyframes ${name} {${order
      .map(
        (level, i) =>
          `${Math.round((i / order.length) * 100)}% { mask-image: ${masks[level]}; -webkit-mask-image: ${masks[level]}; }`
      )
      .join("\n")}
    100% { mask-image: ${masks[order[order.length - 1]]}; -webkit-mask-image: ${masks[order[order.length - 1]]}; }}`;

  const up = Array.from({ length: levels + 1 }, (_, i) => i);
  const down = [...up].reverse();

  return `${frame("ascii-arrive", up)}
${frame("ascii-depart", down)}`;
}

function ensure() {
  if (document.getElementById(styleId)) return;

  const style = document.createElement("style");

  style.id = styleId;
  style.textContent = buildCss();
  document.head.append(style);
}

ensure();
// astro replaces the head on navigation, so put the style back
document.addEventListener("astro:after-swap", ensure);

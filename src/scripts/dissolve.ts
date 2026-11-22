// Builds the masks used by the ASCII dissolve page transition.
// Each level is a tile of cells that are either solid, a glyph or empty,
// and cells only ever get added as the level rises so the dissolve is monotonic.

const levels = 8;
const cell = 16;
const cols = 12;
const rows = 9;
const glyphs = "#%&@*+=:;/\\|<>[]{}";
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
  const glyph = Array.from({ length: cols * rows }, () =>
    glyphs[Math.floor(rand() * glyphs.length)]
  );

  const canvas = document.createElement("canvas");
  canvas.width = cols * cell;
  canvas.height = rows * cell;

  const ctx = canvas.getContext("2d");

  if (!ctx) return "";

  ctx.font = `bold ${cell - 2}px monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  const masks: string[] = [];

  for (let level = 0; level <= levels; level++) {
    const density = level / levels;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (let i = 0; i < threshold.length; i++) {
      const x = (i % cols) * cell;
      const y = Math.floor(i / cols) * cell;

      if (threshold[i] < density) {
        ctx.fillRect(x, y, cell, cell);
      } else if (threshold[i] < density + 0.14) {
        ctx.fillText(glyph[i], x + cell / 2, y + cell / 2 + 1);
      }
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

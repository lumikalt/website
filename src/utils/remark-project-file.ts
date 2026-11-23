// Shows a side project's files as they were at chosen stages.
// The files come from `snapshots/` (see scripts/snapshot-project.mjs).
//
// A post is split into stages with a leaf directive. Everything after it, up to
// the next one, belongs to that stage. Text before the first directive is the
// intro, a stage of its own that comes first on the bar (before any commit).
//
//   ::stage{id=rules}
//
// Inside a stage, code blocks pull in a file (the block's own contents are ignored):
//
//   ```rust file=src/rules.rs stage=rules lines=10-45
//   ```
//   ```rust file=src/rules.rs stage=rules diff
//   ```                  what changed since the previous stage
//
// `stage=` defaults to the surrounding stage and `project=` to the post's
// `project:` frontmatter. The sidebar-free bar, the file explorer and the
// switching live in scripts/stages.ts.

import fs from "node:fs";
import path from "node:path";
import { visit } from "unist-util-visit";

const languages: Record<string, string> = {
  rs: "rust",
  cu: "cpp",
  wgsl: "wgsl",
  py: "python",
  toml: "toml",
  nix: "nix",
  json: "json",
  md: "markdown",
  sh: "bash"
};

function options(meta: string | null | undefined) {
  const result: Record<string, string> = {};

  for (const token of (meta ?? "").split(/\s+/).filter(Boolean)) {
    const [key, ...value] = token.split("=");

    result[key] = value.length ? value.join("=") : "true";
  }

  return result;
}

// blockquote is only a carrier, data.hName decides the html element
function wrap(hName: string, children: any[], hProperties: Record<string, unknown> = {}) {
  return { type: "blockquote", data: { hName, hProperties }, children };
}

function text(hName: string, value: string) {
  return {
    type: "paragraph",
    data: { hName, hProperties: {} },
    children: [{ type: "text", value }]
  };
}

// a snippet from the middle of a file loses the indentation it only had for its context
function dedent(code: string) {
  const lines = code.split("\n");
  const indents = lines
    .filter(line => line.trim())
    .map(line => line.match(/^[ \t]*/)![0].length);
  const strip = indents.length ? Math.min(...indents) : 0;

  return lines.map(line => line.slice(Math.min(strip, line.length))).join("\n");
}

function stages(project: string) {
  const dir = path.join("snapshots", project);

  if (!fs.existsSync(dir)) {
    throw new Error(
      `No snapshots for ${project}. Run \`pnpm snapshots\` (needs the project checked out, see snapshots.json).`
    );
  }

  return fs
    .readdirSync(dir)
    .map(id => JSON.parse(fs.readFileSync(path.join(dir, id, "meta.json"), "utf8")))
    .sort((a, b) => a.index - b.index);
}

export default function remarkProjectFile() {
  return (root: any, file: any) => {
    const project = file?.data?.astro?.frontmatter?.project as string | undefined;
    const all = project ? stages(project) : [];
    const byId = new Map(all.map(stage => [stage.id, stage]));

    // group the top level into sections, one per ::stage directive
    const intro: any[] = [];
    const sections: { id: string; nodes: any[] }[] = [];

    for (const node of root.children) {
      if (node.type === "leafDirective" && node.name === "stage") {
        const id = node.attributes?.id as string | undefined;

        if (!project || !id || !byId.has(id)) {
          throw new Error(`::stage{id=${id}} needs a \`project:\` in the frontmatter and a known stage`);
        }

        sections.push({ id, nodes: [] });
      } else {
        (sections.at(-1)?.nodes ?? intro).push(node);
      }
    }

    // code blocks that show a file at a stage
    const expand = (nodes: any[], current?: string) => {
      const holder = { type: "root", children: nodes };

      visit(holder, "code", (node: any, index: number | undefined, parent: any) => {
        if (index === undefined || !parent) return;

        const opts = options(node.meta);

        if (!opts.file) return;

        const stage = opts.stage ?? current;
        const meta = stage ? byId.get(stage) : undefined;

        if (!project || !meta) {
          throw new Error(`Code block with file=${opts.file} needs a project and a known stage`);
        }

        const dir = path.join("snapshots", project, meta.id);
        const source = path.join(dir, "files", opts.file);

        if (!fs.existsSync(source)) {
          throw new Error(`${opts.file} is not in ${project}/${meta.id}`);
        }

        const full = fs.readFileSync(source, "utf8");
        const lang = node.lang ?? languages[path.extname(opts.file).slice(1)] ?? "text";

        let shown = full;
        let caption = `${opts.file} · ${meta.title}`;

        if (opts.diff) {
          const previous = all[meta.index - 1];
          const diffFile = path.join(dir, "diffs", `${opts.file}.diff`);

          shown = fs.existsSync(diffFile)
            ? fs.readFileSync(diffFile, "utf8")
            : "(unchanged since the previous stage)\n";
          caption += previous ? ` · changes since "${previous.title}"` : " · changes";
        } else if (opts.lines) {
          const [from, to = from] = opts.lines.split("-").map(Number);

          shown = dedent(full.split("\n").slice(from - 1, to).join("\n"));
          caption += ` · lines ${from}–${to}`;
        }

        parent.children[index] = wrap(
          "figure",
          [
            text("figcaption", caption),
            { type: "code", lang: opts.diff ? "diff" : lang, value: shown.trimEnd() }
          ],
          { className: ["project-file"] }
        );
      });
    };

    if (!sections.length) {
      expand(root.children);

      return;
    }

    expand(intro);

    const children: any[] = [];

    if (intro.length) {
      children.push(
        wrap("section", intro, {
          className: ["project-stage"],
          id: "stage-intro",
          dataStage: "intro"
        })
      );
    }

    for (const section of sections) {
      expand(section.nodes, section.id);
      children.push(
        wrap("section", section.nodes, {
          className: ["project-stage"],
          id: `stage-${section.id}`,
          dataStage: section.id
        })
      );
    }

    // everything the bar and the explorer need, for every stage of the project
    const data = {
      project,
      intro: intro.length > 0,
      stages: all.map(({ id, title, rev, date, commits, files }) => ({
        id,
        title,
        rev: rev.slice(0, 7),
        date,
        commits,
        files
      }))
    };

    children.push({
      type: "paragraph",
      data: {
        hName: "script",
        hProperties: { type: "application/json", id: "project-stages-data" }
      },
      children: [{ type: "text", value: JSON.stringify(data).replaceAll("<", "\\u003c") }]
    });

    root.children = children;
  };
}

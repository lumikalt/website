// Shows files of a side project as they were at a chosen stage.
// The files come from `snapshots/` (see scripts/snapshot-project.mjs).
//
//   ```rust file=src/rules.rs stage=rules lines=10-45
//   ```                 ^ the code block's own contents are ignored
//
//   ```rust file=src/rules.rs stage=rules diff
//   ```                 shows what changed since the previous stage
//
//   ```project-tree stage=rules
//   ```                 file tree with new and modified files marked
//
// Options: `project=` (or `project:` in the post's frontmatter), `stage=`,
// `lines=a-b` (a snippet, with the full file under a toggle) and `diff`.

import fs from "node:fs";
import path from "node:path";
import { visit } from "unist-util-visit";

const languages: Record<string, string> = {
  rs: "rust",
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

function wrap(
  hName: string,
  children: any[],
  hProperties: Record<string, unknown> = {}
) {
  // blockquote is only a carrier, data.hName decides the html element
  return { type: "blockquote", data: { hName, hProperties }, children };
}

function text(hName: string, value: string, hProperties = {}) {
  return {
    type: "paragraph",
    data: { hName, hProperties },
    children: [{ type: "text", value }]
  };
}

function load(project: string, stage: string) {
  const dir = path.join("snapshots", project, stage);

  if (!fs.existsSync(path.join(dir, "meta.json"))) {
    throw new Error(
      `No snapshot for ${project}/${stage}. Run \`pnpm snapshots\` (needs the project checked out, see snapshots.json).`
    );
  }

  return {
    dir,
    meta: JSON.parse(fs.readFileSync(path.join(dir, "meta.json"), "utf8"))
  };
}

function tree(files: { path: string; status: string }[]) {
  const lines: string[] = [];
  const seen = new Set<string>();

  for (const file of [...files].sort((a, b) => a.path.localeCompare(b.path))) {
    const parts = file.path.split("/");

    parts.slice(0, -1).forEach((part, depth) => {
      const key = parts.slice(0, depth + 1).join("/");

      if (!seen.has(key)) {
        seen.add(key);
        lines.push(`${"  ".repeat(depth)}${part}/`);
      }
    });

    const mark = { added: "+", modified: "~", same: " " }[file.status] ?? " ";

    lines.push(`${"  ".repeat(parts.length - 1)}${parts.at(-1)}`.padEnd(32) + mark);
  }

  return lines.join("\n") + "\n\n+ new   ~ changed since the previous stage";
}

export default function remarkProjectFile() {
  return (root: any, file: any) => {
    const fallback = file?.data?.astro?.frontmatter?.project as string | undefined;
    // the stages a post shows, so the sidebar can draw their commits
    const used = new Map<string, Map<string, any>>();
    const note = (project: string, meta: any) => {
      if (!used.has(project)) used.set(project, new Map());

      used.get(project)!.set(meta.id, meta);
    };

    visit(root, "code", (node: any, index: number | undefined, parent: any) => {
      if (index === undefined || !parent) return;

      const opts = options(node.meta);
      const project = opts.project ?? fallback;

      if (node.lang === "project-tree") {
        const { meta } = load(project!, opts.stage);

        parent.children[index] = wrap(
          "figure",
          [
            text("figcaption", `project files · ${meta.title}`),
            { type: "code", lang: "text", value: tree(meta.files) }
          ],
          { className: ["project-file"], dataStage: opts.stage, dataProject: project }
        );
        note(project!, meta);

        return;
      }

      if (!opts.file) return;

      if (!project || !opts.stage) {
        throw new Error(`Code block with file=${opts.file} needs project and stage`);
      }

      const { dir, meta } = load(project, opts.stage);
      const source = path.join(dir, "files", opts.file);

      if (!fs.existsSync(source)) {
        throw new Error(`${opts.file} is not in ${project}/${opts.stage}`);
      }

      const full: string = fs.readFileSync(source, "utf8");
      const lang =
        node.lang ?? languages[path.extname(opts.file).slice(1)] ?? "text";

      let shown = full;
      let caption = `${opts.file} · ${meta.title}`;

      if (opts.diff) {
        const diffFile = path.join(dir, "diffs", `${opts.file}.diff`);

        shown = fs.existsSync(diffFile)
          ? fs.readFileSync(diffFile, "utf8")
          : "(unchanged since the previous stage)\n";
        caption += " · changes";
      } else if (opts.lines) {
        const [from, to = from] = opts.lines.split("-").map(Number);

        shown = full.split("\n").slice(from - 1, to).join("\n");
        caption += ` · lines ${from}–${to}`;
      }

      const children: any[] = [
        text("figcaption", caption),
        { type: "code", lang: opts.diff ? "diff" : lang, value: shown.trimEnd() }
      ];

      if (opts.diff || opts.lines) {
        children.push(
          wrap("details", [
            text("summary", `full file at this point (${full.split("\n").length} lines)`),
            { type: "code", lang, value: full.trimEnd() }
          ])
        );
      }

      note(project, meta);
      parent.children[index] = wrap("figure", children, {
        className: ["project-file"],
        dataStage: opts.stage,
        dataProject: project
      });
    });

    // one json blob per post for the sidebar's git graph
    for (const [project, stages] of used) {
      const data = {
        project,
        stages: [...stages.values()]
          .sort((a, b) => a.index - b.index)
          .map(({ id, title, rev, date, commits }) => ({
            id,
            title,
            rev: rev.slice(0, 7),
            date,
            commits
          }))
      };

      root.children.push({
        type: "paragraph",
        data: {
          hName: "script",
          hProperties: { type: "application/json", id: "project-graph-data" }
        },
        children: [
          { type: "text", value: JSON.stringify(data).replaceAll("<", "\\u003c") }
        ]
      });
    }
  };
}

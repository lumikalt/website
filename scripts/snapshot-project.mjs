// Exports the files of a project at chosen commits so blog posts can show
// "the file as it was at this point" without needing the project's git repo
// at build time (the site only builds from this repo).
//
// usage: node scripts/snapshot-project.mjs [project]
// config: snapshots.json, a project lists its stages in one of two ways
//   "stages": [{ "id", "rev", "title" }]   explicit commits
//   "tags": "max-subarray/*"               every tag matching the glob, in version order,
//                                          the id is what follows the glob's prefix and the
//                                          title is the tag message's first line
// "base" is a branch the stages grew from (main for super-performance), the first stage
// is then compared with the merge-base so only what the branch added counts as new.
// output: snapshots/<project>/<stage>/{meta.json,files/**,diffs/**}

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const manifest = JSON.parse(fs.readFileSync("snapshots.json", "utf8"));
const only = process.argv[2];

function git(repo, ...args) {
  return execFileSync("git", ["-C", repo, ...args], {
    encoding: "buffer",
    stdio: ["ignore", "pipe", "ignore"],
    maxBuffer: 64 * 1024 * 1024
  });
}

function matches(file, patterns) {
  return patterns.some(pattern => {
    const regex = new RegExp(
      "^" + pattern.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*") + "$"
    );

    return regex.test(file) || regex.test(path.basename(file));
  });
}

for (const [name, project] of Object.entries(manifest)) {
  if (only && only !== name) continue;

  const repo = project.repo.replace(/^~/, os.homedir());
  const out = path.join("snapshots", name);

  fs.rmSync(out, { recursive: true, force: true });

  let stages = project.stages;

  if (project.tags) {
    const prefix = project.tags.replace(/\*$/, "");

    stages = git(
      repo,
      "tag",
      "--list",
      project.tags,
      "--sort=version:refname",
      "--format=%(refname:short)%09%(contents:subject)"
    )
      .toString()
      .split("\n")
      .filter(Boolean)
      .map(line => {
        const [name, ...title] = line.split("\t");

        return { id: name.slice(prefix.length), rev: name, title: title.join("\t") || name };
      });
  }

  if (!stages?.length) throw new Error(`${name} has no stages`);

  let previous;

  if (project.base) {
    previous = git(repo, "merge-base", project.base, stages[0].rev).toString().trim();
  }

  for (const [index, stage] of stages.entries()) {
    const rev = git(repo, "rev-parse", "--verify", `${stage.rev}^{commit}`)
      .toString()
      .trim();
    const date = git(repo, "show", "-s", "--format=%ad", "--date=short", rev)
      .toString()
      .trim();
    const listed = git(repo, "ls-tree", "-r", "--name-only", "-z", rev)
      .toString()
      .split("\0")
      .filter(Boolean)
      .filter(file => !matches(file, project.ignore ?? []));

    // the commits this stage adds on top of the previous one, oldest first
    const commits = git(
      repo,
      "log",
      "--reverse",
      "--first-parent",
      "--format=%h%x09%ad%x09%s",
      "--date=short",
      previous ? `${previous}..${rev}` : rev
    )
      .toString()
      .split("\n")
      .filter(Boolean)
      .map(line => {
        const [sha, commitDate, ...subject] = line.split("\t");

        return { sha, date: commitDate, subject: subject.join("\t") };
      });

    const files = [];

    for (const file of listed) {
      const content = git(repo, "show", `${rev}:${file}`);

      // skip binary files
      if (content.includes(0)) continue;

      const dest = path.join(out, stage.id, "files", file);

      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.writeFileSync(dest, content);

      let status = "added";

      if (previous) {
        try {
          const before = git(repo, "show", `${previous}:${file}`);

          status = before.equals(content) ? "same" : "modified";
        } catch {
          status = "added";
        }
      }

      if (previous && status !== "same") {
        const diff = git(
          repo,
          "diff",
          "--no-color",
          "-U3",
          previous,
          rev,
          "--",
          file
        );
        const diffDest = path.join(out, stage.id, "diffs", `${file}.diff`);

        fs.mkdirSync(path.dirname(diffDest), { recursive: true });
        fs.writeFileSync(diffDest, diff);
      }

      files.push({ path: file, status: previous ? status : "same" });
    }

    fs.writeFileSync(
      path.join(out, stage.id, "meta.json"),
      JSON.stringify(
        { id: stage.id, index, title: stage.title, rev, date, commits, files },
        null,
        2
      )
    );

    console.log(`${name}/${stage.id} @ ${rev.slice(0, 7)}: ${files.length} files`);
    previous = rev;
  }
}

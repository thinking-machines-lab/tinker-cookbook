# Lore conventions

Keep lore concise, verified, and worth reading. If a note does not fit here, it probably
belongs in a docstring, a code comment, or a PR description.

## 1. One concept per file

One rule topic, one subsystem or boundary, one migration, or one problem per file. Split
a file when it grows a second subject.

## 2. Frontmatter

Every content file starts with YAML frontmatter carrying a short human title and tags:

```yaml
---
title: Short human title
tags: [architecture, rl]
---
```

Directory `README.md` indexes do not need frontmatter.

## 3. Every directory has a README index

List one line per entry with a relative Markdown link and a one-line hook (for example,
`- ` followed by the file link and a brief description). Keep every directory's
`README.md` current when adding, renaming, or removing files.

## 4. Slugs and links

- Filenames are `kebab-case.md`.
- Cross-link with relative paths so the repository's link checker validates them (e.g.
  [`README.md`](README.md)).
- Reference only files and symbols that exist in the PR's tree; never cite unmerged work
  or guessed history.

## 5. Rules are imperative, numbered, and justified

Each rule is a numbered imperative statement (`### R1. ...`), optional detail, and a
**Why:** paragraph. Cite rules across files by filename and rule number (for example,
`some-rules.md#R1`).

## 6. Knowledge is descriptive

Knowledge pages explain how a subsystem is structured and why its boundaries exist. Put
normative "you must / never" statements in [`rules/`](rules/README.md) and link to them.

## 7. Prefer links over duplication

Do not restate what `AGENTS.md`, `skills/`, docstrings, or another lore page already
covers. Record the design rationale and cross-module invariants that individual files do
not show on their own.

# Lore

Structured knowledge and rules for `tinker-cookbook`, so architectural rationale,
interface boundaries, and codebase invariants live in one navigable place for humans and
coding agents.

Read [`CONVENTIONS.md`](CONVENTIONS.md) before adding or editing any lore file.

## Categories

| Directory | Question it answers |
|---|---|
| [`knowledge/`](knowledge/README.md) | *How does this part of the cookbook work, and why is it built this way?* |
| [`rules/`](rules/README.md) | *What must I do or not do when changing this code?* |
| `migrations/` *(created when needed)* | *What multi-PR transition is currently in flight, and what remains?* |
| `problems/` *(created when needed)* | *What known tech debt or rough edge is unresolved?* |

`knowledge/` vs `rules/` is the load-bearing split: knowledge explains, rules prescribe.
A rule links to the knowledge page that justifies it; a knowledge page stays descriptive
and avoids normative "you must / never" language.

## Growing lore incrementally

Add or update a lore entry in the PR that introduces or changes a boundary, invariant, or
design decision. There is no need to backfill existing code; lore grows organically as
subsystems are touched. Subdirectories (such as `knowledge/architecture/`, `migrations/`,
or `problems/`) are created when their first page lands rather than scaffolding empty
trees. Delete a migration once its final step lands, moving any durable invariant into
`knowledge/` or `rules/`.

## Public visibility

Everything in `lore/` is part of the public `tinker-cookbook` repository. Write for an
external audience and verify every file path and symbol against the repository as it
exists in that PR.

## How agents find lore

[`../AGENTS.md`](../AGENTS.md) points here so agents check [`rules/`](rules/README.md)
and [`knowledge/`](knowledge/README.md) before changing cookbook internals, without
duplicating subsystem rationale in every prompt.

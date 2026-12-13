# Rules

Normative rules for changing code in `tinker-cookbook`. These complement
[`../../AGENTS.md`](../../AGENTS.md) with concrete codebase invariants tied to subsystem
architecture.

## Rule-file format

One topic per file. Rules are numbered and imperative, each with a **Why**:

```markdown
### R1. Short imperative statement.

Optional detail.

**Why:** the reason this rule exists.
```

Cite rules across files by filename and rule number (for example, `some-rules.md#R1`).

## Index

- [`sample-response-conversion.md`](sample-response-conversion.md): Convert `tinker.SampleResponse` through `TokensWithLogprobs.from_sample_response()` so provenance and prefix-cache metadata are preserved.

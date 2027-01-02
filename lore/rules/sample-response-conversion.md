---
title: SampleResponse conversion rules
tags: [rules, sampling, rl]
---

# SampleResponse conversion rules

Rules for converting `tinker.SampleResponse` objects into `TokensWithLogprobs` across
[`tinker_cookbook/completers.py`](../../tinker_cookbook/completers.py) and any custom
completers, proxies, or rollout relays.

### R1. Convert `tinker.SampleResponse` via `TokensWithLogprobs.from_sample_response()`.

Do not manually unpack `sample_result.sequences[0]` into `TokensWithLogprobs(...)` in
completers, sampling wrappers, or rollout relays. Call
`TokensWithLogprobs.from_sample_response(sample_result)` so tokens, logprobs,
`stop_reason`, `sequence_id`, and `prompt_cache_hit_tokens` are copied in one place and
single-sequence and logprobs invariants are validated consistently.

**Why:** Downstream RL training-loop consumers depend on metadata beyond `tokens` and
`maybe_logprobs`. Dropping `prompt_cache_hit_tokens` causes
`compute_trajectory_metrics()`, `rollout_usage()`, and `CostTracker` to bill cached
prompt tokens at the uncached prefill rate; dropping `sequence_id` strips datum
provenance required by `stable_reinforce` (see
[`tinker_cookbook/rl/data_processing.py`](../../tinker_cookbook/rl/data_processing.py)
and [`tinker_cookbook/rl/train.py`](../../tinker_cookbook/rl/train.py)).

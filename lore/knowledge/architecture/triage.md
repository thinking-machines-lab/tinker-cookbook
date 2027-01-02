---
title: TRIAGE in the RL training loop
tags: [architecture, rl, training]
---

# TRIAGE in the RL training loop

[TRIAGE](https://arxiv.org/abs/2610.07043) uses the gap between learner and
sampler log probabilities in two directions. In negative-advantage segments,
Gate reduces the relative weight of negative-gap tokens while preserving each
response's total weight. In positive-advantage segments, Repair penalizes a
mean gap below its threshold.

The default mean, severe, and tail gap thresholds are `-0.15`, `-0.45`, and
`-1.5`; the looser `-0.5`, `-1.5`, and `-6.0` settings from Table 9 of the
[paper](https://arxiv.org/pdf/2610.07043) can be configured directly on
`TriageConfig`. When KL shaping varies the advantages within a segment, the
sign of their masked sum selects Gate or Repair. A zero sum selects neither.

The [datum builder](../../../tinker_cookbook/rl/data_processing.py) can combine
several turns in one datum. The [custom loss](../../../tinker_cookbook/rl/triage.py)
uses the datum's mask to anchor both segment grids at the first active token.
Observations and masked parse errors occupy positions but contribute nothing to
the segment statistics. This is why the [trainer](../../../tinker_cookbook/rl/train.py)
passes full datums to `forward_backward_custom` and strips the mask only on the
standard server loss path.

The math recipe enables TRIAGE with PPO as follows.

```sh
python -m tinker_cookbook.recipes.math_rl.train loss_fn=ppo triage=TriageConfig
```

`loss_fn=importance_sampling` selects an unclipped objective. A setting of
`triage.repair_coef=0` leaves Gate enabled. Omitting `triage` keeps the usual
server loss, which defaults to `stable_reinforce`.

The sampler log probabilities serve as the old policy for the importance
ratio. The policy loss uses token-mean reduction after Gate normalizes each
response. Repair averages over all nonempty Repair segments in the optimizer
update, including those with zero penalty.

With streaming, the trainer prepares each minibatch as it arrives and submits
one custom loss per optimizer substep. This delays the backward pass until the
substep's token and segment counts are known, including when filtering or
shutdown shortens it. The step's `triage/` metrics pool unscaled values by
their token or segment counts.

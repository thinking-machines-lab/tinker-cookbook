# Architecture

How `tinker-cookbook` subsystems connect, what contracts sit on their boundaries, and why
those seams are shaped the way they are.

## Index

- [`rollout-loops.md`](rollout-loops.md): How `RolloutLoop` and its `EnvGroupBuilder` subclass turn a dataset item into a `TrajectoryGroup`, how an `EnvGroupBuilder` owns its rollout strategy and termination policy, and how the RL training loop fills in model defaults.
- [`rl-renderer-resolution.md`](rl-renderer-resolution.md): How the RL training loop resolves `renderer_name` from `Config` and `RLDatasetBuilder` and catches conflicts at startup.

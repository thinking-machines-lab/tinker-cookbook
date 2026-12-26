"""
Implements on-policy distillation. For more details, see:
https://thinkingmachines.ai/blog/on-policy-distillation
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from tinker_cookbook.stores.training_store import TrainingRunStore

import chz
import tinker
import torch
from tinker.types import LossFnType

from tinker_cookbook import checkpoint_utils
from tinker_cookbook.display import colorize_example
from tinker_cookbook.distillation.datasets import (
    CompositeDataset,
    DistillationDatasetConfig,
)
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator, SamplingClientEvaluatorBuilder
from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.rl.data_processing import (
    assemble_training_data,
    compute_advantages,
)
from tinker_cookbook.rl.metric_util import RLTestSetEvaluator, compute_trajectory_metrics
from tinker_cookbook.rl.metrics import discounted_future_sum_vectorized
from tinker_cookbook.rl.train import (
    compute_full_batch_metrics_and_get_sampling_client,
    do_group_rollout_and_filter_constant_reward,
    save_checkpoint_and_get_sampling_client,
    train_step,
)
from tinker_cookbook.rl.types import (
    RolloutLoop,
    TrajectoryGroup,
)
from tinker_cookbook.tokenizer_utils import Tokenizer, get_tokenizer
from tinker_cookbook.utils import ml_log, trace
from tinker_cookbook.utils.git_rev import recipe_user_metadata
from tinker_cookbook.utils.misc_utils import iteration_dir, safezip
from tinker_cookbook.utils.session_naming import resolve_session_display_name

logger = logging.getLogger(__name__)


def _resolve_dataset_kl_coef(
    dataset_idx: int,
    default_coef: float,
    kl_penalty_coef_by_dataset: Sequence[float | None] | None,
) -> float:
    if kl_penalty_coef_by_dataset is None:
        return default_coef
    override = kl_penalty_coef_by_dataset[dataset_idx]
    return default_coef if override is None else override


@trace.scope
async def incorporate_kl_penalty(
    data_D: list[tinker.Datum],
    teacher_clients_D: list[tinker.SamplingClient],
    dataset_indices_D: list[int],
    kl_penalty_coef: float,
    kl_discount_factor: float,
    *,
    kl_penalty_coef_by_dataset: Sequence[float | None] | None = None,
    kl_advantage_clip: float | None = None,
) -> dict[str, float]:
    """
    Compute reverse KL between the student (log p) and the teacher model (log q), computed as
    log p - log q. We then adjust the advantages in-place as the negative reverse KL.

    Args:
        data_D: List of datums to compute KL for
        teacher_clients_D: List of teacher sampling clients, one per datum
        dataset_indices_D: List of dataset indices, one per datum
        kl_penalty_coef: Default coefficient for KL penalty
        kl_discount_factor: Discount factor for future KL
        kl_penalty_coef_by_dataset: Optional per-dataset KL penalty overrides
            indexed by ``dataset_indices_D``. ``None`` entries fall back to
            ``kl_penalty_coef``; ``0.0`` skips teacher scoring for that dataset.
        kl_advantage_clip: Optional positive symmetric bound used to clamp
            per-token KL advantages to ``[-kl_advantage_clip, kl_advantage_clip]``.
    """
    if kl_advantage_clip is not None and (
        not math.isfinite(kl_advantage_clip) or kl_advantage_clip <= 0
    ):
        raise ConfigurationError(
            f"kl_advantage_clip must be finite and > 0, got {kl_advantage_clip}"
        )

    coefs_D = [
        _resolve_dataset_kl_coef(dataset_idx, kl_penalty_coef, kl_penalty_coef_by_dataset)
        for dataset_idx in dataset_indices_D
    ]
    for coef in coefs_D:
        if not math.isfinite(coef) or coef < 0:
            raise ConfigurationError(f"kl_penalty_coef must be finite and >= 0, got {coef}")

    active_indices = [i for i, coef in enumerate(coefs_D) if coef > 0]
    if not active_indices:
        return {}

    # Note: if your teacher has a different renderer than the student, you may want to modify
    #       the full_sequence_inputs_D to match the teacher's renderer.
    full_sequence_inputs_active = [
        data_D[i].model_input.append_int(
            cast(int, data_D[i].loss_fn_inputs["target_tokens"].data[-1])
        )
        for i in active_indices
    ]
    # Compute the teacher's logprobs for each active element of the batch
    # Each datum uses its corresponding teacher sampling client
    teacher_logprobs_active = await asyncio.gather(
        *[
            teacher_clients_D[i].compute_logprobs(sequence_input).coroutine()
            for i, sequence_input in safezip(active_indices, full_sequence_inputs_active)
        ]
    )
    # The reverse KL is computed as KL[p||q] = log p - log q, where
    #   - p: sampled_logprobs
    #   - q: teacher_logprobs
    sampled_logprobs_active = [
        data_D[i].loss_fn_inputs["logprobs"].to_torch() for i in active_indices
    ]
    float_masks_active = [
        data_D[i].loss_fn_inputs["mask"].to_torch().float() for i in active_indices
    ]
    reverse_kl_active = [
        (
            sampled_logprobs
            - torch.tensor(
                [0.0 if lp is None else float(lp) for lp in teacher_logprobs[1:]],
                dtype=sampled_logprobs.dtype,
            )
        )
        * mask
        for teacher_logprobs, sampled_logprobs, mask in safezip(
            teacher_logprobs_active, sampled_logprobs_active, float_masks_active
        )
    ]
    # Track per-dataset KL for logging
    # dataset_idx -> (sum of KL, sum of mask)
    per_dataset_kl: dict[int, tuple[float, float]] = {}

    for i, rev_kl, mask in safezip(active_indices, reverse_kl_active, float_masks_active):
        datum = data_D[i]
        coef = coefs_D[i]
        # The advantage is the negative reverse KL. We can optionally apply a discount factor.
        kl_advantages = -coef * mask * rev_kl
        if kl_discount_factor > 0:
            kl_advantages = discounted_future_sum_vectorized(kl_advantages, kl_discount_factor)
        if kl_advantage_clip is not None:
            kl_advantages = (
                torch.clamp(kl_advantages, min=-kl_advantage_clip, max=kl_advantage_clip) * mask
            )
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(
            datum.loss_fn_inputs["advantages"].to_torch() + kl_advantages
        )

        # Accumulate per-dataset KL
        dataset_idx = dataset_indices_D[i]
        kl_sum = rev_kl.sum().item()
        mask_sum = mask.sum().item()
        if dataset_idx not in per_dataset_kl:
            per_dataset_kl[dataset_idx] = (0.0, 0.0)
        prev_kl_sum, prev_mask_sum = per_dataset_kl[dataset_idx]
        per_dataset_kl[dataset_idx] = (prev_kl_sum + kl_sum, prev_mask_sum + mask_sum)

    # Compute average reverse KL over active tokens for logging purposes
    total_kl = sum(diff.sum().item() for diff in reverse_kl_active)
    total_mask = sum(mask.sum().item() for mask in float_masks_active)
    avg_logp_diff = total_kl / total_mask if total_mask > 0 else 0.0

    # Compute per-dataset metrics
    metrics = {"teacher_kl": float(avg_logp_diff)}
    for dataset_idx, (kl_sum, mask_sum) in per_dataset_kl.items():
        if mask_sum > 0:
            metrics[f"teacher_kl/dataset_{dataset_idx}"] = float(kl_sum / mask_sum)

    return metrics


@chz.chz
class Config:
    learning_rate: float
    dataset_configs: list[DistillationDatasetConfig]
    model_name: str
    recipe_name: str
    max_tokens: int
    temperature: float = 1.0
    compute_post_kl: bool = False
    evaluator_builders: list[SamplingClientEvaluatorBuilder] = chz.field(default_factory=list)
    lora_rank: int = 32

    kl_penalty_coef: float = 1.0
    kl_discount_factor: float = 0.0
    # Optional symmetric clip bound on per-token KL advantages (None = unclipped).
    kl_advantage_clip: float | None = None

    # Loss function and configuration.
    # See https://tinker-docs.thinkingmachines.ai/losses
    loss_fn: LossFnType = "importance_sampling"
    loss_fn_config: dict[str, Any] | None = None

    # Number of optimizer steps per training iteration.
    # Useful for very large batch sizes.
    num_substeps: int = 1

    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name when set.
    session_name: str | None = None

    log_path: str = chz.field(munger=lambda _, s: str(Path(s).expanduser()))
    base_url: str | None = None
    enable_trace: bool = False
    span_chart_every: int = 0

    eval_every: int = 20
    save_every: int = 20
    load_checkpoint_path: str | None = None

    # Maximum number of training steps. If None, train on the full dataset.
    max_steps: int | None = None

    @chz.validate
    def _validate_distillation_config(self) -> None:
        if not math.isfinite(self.kl_penalty_coef) or self.kl_penalty_coef < 0:
            raise ConfigurationError(
                f"kl_penalty_coef must be finite and >= 0, got {self.kl_penalty_coef}"
            )
        if self.kl_advantage_clip is not None and (
            not math.isfinite(self.kl_advantage_clip) or self.kl_advantage_clip <= 0
        ):
            raise ConfigurationError(
                f"kl_advantage_clip must be finite and > 0, got {self.kl_advantage_clip}"
            )


@trace.scope
async def prepare_minibatch(
    rollout_loops_P: Sequence[RolloutLoop],
    trajectory_groups_P: list[TrajectoryGroup],
    tokenizer: Tokenizer,
    dataset_indices_P: list[int],
    teacher_clients: list[tinker.SamplingClient],
    kl_penalty_coef: float,
    kl_discount_factor: float,
    *,
    kl_penalty_coef_by_dataset: Sequence[float | None] | None = None,
    kl_advantage_clip: float | None = None,
) -> tuple[list[tinker.Datum], dict[str, Any]]:
    """Converts the trajectories into a minibatch, and provides metrics about the minibatch"""

    # Compute trajectory metrics
    metrics = {}
    taglist_P = [rollout_loop.logging_tags() for rollout_loop in rollout_loops_P]
    metrics.update(compute_trajectory_metrics(trajectory_groups_P, taglist_P))

    # Assemble training data
    async with trace.scope_span("assemble_training_data"):
        advantages_P = compute_advantages(trajectory_groups_P)
        data_D, metadata_D = assemble_training_data(trajectory_groups_P, advantages_P)

    dataset_indices_D = [dataset_indices_P[metadata["group_idx"]] for metadata in metadata_D]

    # Print one datum per dataset
    printed_datasets = set()
    for datum, dataset_idx in safezip(data_D, dataset_indices_D):
        if dataset_idx not in printed_datasets:
            logger.info(colorize_example(datum, tokenizer, key="mask"))
            printed_datasets.add(dataset_idx)

    has_active_kl = any(
        _resolve_dataset_kl_coef(dataset_idx, kl_penalty_coef, kl_penalty_coef_by_dataset) > 0
        for dataset_idx in dataset_indices_D
    )
    # Incorporate KL penalty if any datum has a positive effective KL coefficient
    if has_active_kl:
        async with trace.scope_span("compute_kl_penalty"):
            teacher_clients_D = [teacher_clients[dataset_idx] for dataset_idx in dataset_indices_D]
            kl_penalty_metrics = await incorporate_kl_penalty(
                data_D,
                teacher_clients_D,
                dataset_indices_D,
                kl_penalty_coef,
                kl_discount_factor,
                kl_penalty_coef_by_dataset=kl_penalty_coef_by_dataset,
                kl_advantage_clip=kl_advantage_clip,
            )
        metrics.update(kl_penalty_metrics)

    return data_D, metrics


@trace.scope
async def do_train_step_and_get_sampling_client(
    config: Config,
    i_batch: int,
    training_client: tinker.TrainingClient,
    checkpoint_mgr: checkpoint_utils.CheckpointManager,
    service_client: tinker.ServiceClient,
    tokenizer: Tokenizer,
    rollout_loops_P: Sequence[RolloutLoop],
    trajectory_groups_P: list[TrajectoryGroup],
    dataset_indices_P: list[int],
    teacher_clients: list[tinker.SamplingClient],
    store: TrainingRunStore | None = None,
) -> tuple[tinker.SamplingClient, dict[str, Any]]:
    trace.update_scope_context({"step": i_batch})

    kl_penalty_coef_by_dataset = (
        [dc.kl_penalty_coef for dc in config.dataset_configs]
        if len(config.dataset_configs) == len(teacher_clients)
        else None
    )

    metrics = {}
    data_D, prepare_minibatch_metrics = await prepare_minibatch(
        rollout_loops_P,
        trajectory_groups_P,
        tokenizer,
        dataset_indices_P,
        teacher_clients,
        kl_penalty_coef=config.kl_penalty_coef,
        kl_discount_factor=config.kl_discount_factor,
        kl_penalty_coef_by_dataset=kl_penalty_coef_by_dataset,
        kl_advantage_clip=config.kl_advantage_clip,
    )
    metrics.update(prepare_minibatch_metrics)

    async with trace.scope_span("train"):
        training_logprobs_D = await train_step(
            data_D=data_D,
            training_client=training_client,
            learning_rate=config.learning_rate,
            num_substeps=config.num_substeps,
            loss_fn=config.loss_fn,
            loss_fn_config=config.loss_fn_config,
            metrics=metrics,
        )

    sampling_client, full_batch_metrics = await compute_full_batch_metrics_and_get_sampling_client(
        training_client,
        checkpoint_mgr,
        # NOTE: saving the checkpoint as the i + 1 step
        i_batch + 1,
        data_D,
        training_logprobs_D,
        config.compute_post_kl,
    )
    metrics.update(full_batch_metrics)

    return sampling_client, metrics


@trace.scope
async def do_sync_training(
    start_batch: int,
    end_batch: int,
    num_batches: int,
    config: Config,
    training_client: tinker.TrainingClient,
    checkpoint_mgr: checkpoint_utils.CheckpointManager,
    service_client: tinker.ServiceClient,
    evaluators: list[SamplingClientEvaluator],
    dataset: CompositeDataset,
    teacher_clients: list[tinker.SamplingClient],
    ml_logger: ml_log.Logger,
    tokenizer: Tokenizer,
):
    """Implements fully synchronous on-policy training"""

    # Initial sampling client
    sampling_client, _ = await save_checkpoint_and_get_sampling_client(
        training_client, checkpoint_mgr, start_batch, start_batch
    )

    log_path = Path(config.log_path)

    for i_batch in range(start_batch, end_batch):
        metrics = {
            "progress/batch": i_batch,
            "optim/lr": config.learning_rate,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }

        with trace.trace_iteration(step=i_batch) as window:
            # Run evaluations
            if config.eval_every > 0 and i_batch % config.eval_every == 0:
                async with trace.scope_span("run_evals"):
                    for evaluator in evaluators:
                        eval_metrics = await evaluator(sampling_client)
                        metrics.update({f"test/{k}": v for k, v in eval_metrics.items()})

            # Get batch and sample trajectories
            rollout_loops_P, dataset_indices_P = dataset.get_batch(i_batch)
            async with trace.scope_span("sample"):
                trajectory_groups_P = await asyncio.gather(
                    *[
                        asyncio.create_task(
                            do_group_rollout_and_filter_constant_reward(
                                sampling_client,
                                builder,
                                temperature=config.temperature,
                                max_tokens=config.max_tokens,
                                do_remove_constant_reward_groups=False,
                            ),
                            name=f"sample_task_{i}",
                        )
                        for i, builder in enumerate(rollout_loops_P)
                    ],
                )
            trajectory_groups_P = [
                trajectory_group
                for trajectory_group in trajectory_groups_P
                if trajectory_group is not None
            ]

            # Train step
            sampling_client, train_step_metrics = await do_train_step_and_get_sampling_client(
                config,
                i_batch,
                training_client,
                checkpoint_mgr,
                service_client,
                tokenizer,
                rollout_loops_P,
                trajectory_groups_P,
                dataset_indices_P,
                teacher_clients,
            )

            metrics.update(train_step_metrics)

        # Log timing metrics from trace_iteration window
        metrics.update(window.get_timing_metrics())
        window.save_timing(i_batch, store=ml_logger.store)
        if config.span_chart_every > 0 and i_batch % config.span_chart_every == 0:
            iter_dir = iteration_dir(log_path, i_batch)
            if iter_dir is not None:
                iter_dir.mkdir(parents=True, exist_ok=True)
                trace.save_gantt_chart_html(window, i_batch, iter_dir / "timing_gantt.html")
        ml_logger.log_metrics(metrics, step=i_batch)


@trace.scope
async def main(
    config: Config,
):
    """Main training loop for on-policy distillation."""

    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        config=config,
        wandb_name=config.wandb_name,
    )
    if config.enable_trace:
        # Get and rename the current (main) task
        current_task = asyncio.current_task()
        if current_task is not None:
            current_task.set_name("main")
        trace_events_path = str(Path(config.log_path) / "trace_events.jsonl")
        logger.info(f"Tracing is enabled. Trace events will be saved to {trace_events_path}")
        logger.info(
            f"Run `python tinker_cookbook/utils/trace.py {trace_events_path} trace.json` and visualize in chrome://tracing or https://ui.perfetto.dev/"
        )
        trace.trace_init(output_file=trace_events_path)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pylatexenc").setLevel(logging.WARNING)

    resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    if resume_info:
        start_batch = resume_info.batch
    else:
        start_batch = 0

    session_display_name = resolve_session_display_name(
        session_name=config.session_name,
        wandb_name=config.wandb_name,
    )
    if session_display_name is not None:
        logger.info(f"Tinker session display name: {session_display_name}")
    service_client = tinker.ServiceClient(
        base_url=config.base_url,
        user_metadata=recipe_user_metadata(config.recipe_name),
        display_name=session_display_name,
    )
    user_metadata: dict[str, str] = {}
    if wandb_link := ml_logger.get_logger_url():
        user_metadata["wandb_link"] = wandb_link
    # Record the student renderer only when all dataset builders share one.
    builder_renderers = {c.dataset_builder.get_renderer() for c in config.dataset_configs}
    renderer = builder_renderers.pop() if len(builder_renderers) == 1 else None
    checkpoint_utils.add_renderer_to_user_metadata(user_metadata, renderer)

    if resume_info:
        # Resuming interrupted training - load optimizer state for proper continuation
        await checkpoint_utils.check_renderer_for_checkpoint_async(
            service_client, resume_info.state_path, renderer
        )
        training_client = await service_client.create_training_client_from_state_with_optimizer(
            resume_info.state_path, user_metadata=user_metadata
        )
        logger.info(f"Resumed training from {resume_info.state_path}")
    elif config.load_checkpoint_path:
        # Starting fresh from a checkpoint - load weights only (fresh optimizer)
        await checkpoint_utils.check_renderer_for_checkpoint_async(
            service_client, config.load_checkpoint_path, renderer
        )
        training_client = await service_client.create_training_client_from_state(
            config.load_checkpoint_path, user_metadata=user_metadata
        )
        logger.info(f"Loaded weights from {config.load_checkpoint_path}")
    else:
        training_client = await service_client.create_lora_training_client(
            config.model_name, rank=config.lora_rank, user_metadata=user_metadata
        )

    tokenizer = get_tokenizer(config.model_name)

    # Create datasets and teacher sampling clients from configs
    datasets = []
    teacher_clients = []
    groups_per_batch_list = []
    evaluators = [evaluator() for evaluator in config.evaluator_builders]

    for dataset_config in config.dataset_configs:
        # Create dataset
        dataset, maybe_test_dataset = await dataset_config.dataset_builder()
        datasets.append(dataset)
        groups_per_batch_list.append(dataset_config.groups_per_batch)

        # Add test dataset evaluator if present
        if maybe_test_dataset is not None:
            evaluators.append(RLTestSetEvaluator(maybe_test_dataset, max_tokens=config.max_tokens))

        # Create teacher sampling client
        teacher_config = dataset_config.teacher_config
        teacher_client = service_client.create_sampling_client(
            base_model=teacher_config.base_model
        ).result()
        # Load teacher checkpoint if specified
        if teacher_config.load_checkpoint_path is not None:
            teacher_client = service_client.create_sampling_client(
                base_model=teacher_config.base_model,
                model_path=teacher_config.load_checkpoint_path,
            ).result()
        teacher_clients.append(teacher_client)
        logger.info(
            f"Created teacher sampling client for {teacher_config.base_model} "
            f"(checkpoint: {teacher_config.load_checkpoint_path})"
        )

    # Wrap datasets in CompositeDataset
    composite_dataset = CompositeDataset(datasets, groups_per_batch_list)
    num_batches = len(composite_dataset)
    num_batches = (
        min(config.max_steps, num_batches) if config.max_steps is not None else num_batches
    )
    logger.info(f"Will train on {num_batches} batches (dataset has {num_batches})")

    checkpoint_mgr = checkpoint_utils.CheckpointManager(
        training_client=training_client,
        service_client=service_client,
        log_path=config.log_path,
        save_every=config.save_every,
        store=ml_logger.store,
    )

    # Training loop
    await do_sync_training(
        start_batch=start_batch,
        end_batch=num_batches,
        num_batches=num_batches,
        config=config,
        training_client=training_client,
        checkpoint_mgr=checkpoint_mgr,
        service_client=service_client,
        evaluators=evaluators,
        dataset=composite_dataset,
        teacher_clients=teacher_clients,
        ml_logger=ml_logger,
        tokenizer=tokenizer,
    )

    # Save final checkpoint
    if start_batch < num_batches:
        await checkpoint_mgr.save_final_async(loop_state={"batch": num_batches})
    else:
        logger.info("Training was already complete; nothing to do")

    # Cleanup
    ml_logger.close()
    logger.info("Training completed successfully")

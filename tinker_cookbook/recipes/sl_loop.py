"""
Minimal supervised fine-tuning script without abstractions.
Uses existing modules but with a simple, flat training loop.
"""

import logging
import time
from collections import deque

import chz
import datasets
import tinker
from tml_renderers import renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook import checkpoint_utils, cli_utils
from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.supervised.common import compute_bpb, compute_mean_nll
from tinker_cookbook.supervised.data import conversation_to_datums
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log
from tinker_cookbook.utils.git_rev import recipe_user_metadata
from tinker_cookbook.utils.session_naming import default_cookbook_session_name

DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini-Base"

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)


@chz.chz
class Config:
    base_url: str | None = None
    log_path: str = cli_utils.runs_path("sl-loop")
    model_name: str = DEFAULT_MODEL_NAME
    batch_size: int = 128
    learning_rate: float = 1e-4
    max_length: int = 32768
    train_on_what: TrainOnWhat = TrainOnWhat.ALL_ASSISTANT_MESSAGES
    lora_rank: int = 32
    save_every: int = 20  # 0 = disabled
    ttl_seconds: int | None = 604800  # 7 days
    max_steps: int | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name when set, otherwise a
    # default name based on the recipe is used.
    session_name: str | None = None


def _renderer(model_name: str) -> Renderer:
    if model_name.split(":", 1)[0] == DEFAULT_MODEL_NAME:
        # Teach Mini-Base the Inkling chat format, not its default Inkling2RoleColon format.
        return renderers.Inkling2()
    return get_default_renderer(model_name)


def main(config: Config):
    # Setup logging
    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        wandb_name=config.wandb_name,
        config=config,
        do_configure_logging_module=True,
    )

    # Get tokenizer and renderer
    tokenizer = get_tokenizer(config.model_name)
    renderer = _renderer(config.model_name)
    logger.info(f"Using renderer: {renderer!r}")

    # Load No Robots dataset
    logger.info("Loading dataset...")
    dataset = datasets.load_dataset("HuggingFaceH4/no_robots")
    assert isinstance(dataset, datasets.DatasetDict)
    train_dataset = dataset["train"]

    # Drop the last incomplete batch (like PyTorch's drop_last=True) — a partial
    # batch has different effective gradient magnitude, which can cause a training spike.
    n_train_batches = len(train_dataset) // config.batch_size
    n_dropped = len(train_dataset) % config.batch_size
    if n_dropped:
        logger.info(
            f"Dropping last {n_dropped} examples to keep batch size uniform at {config.batch_size}"
        )
    logger.info(f"Train batches: {n_train_batches}")

    # Setup training client
    service_client = tinker.ServiceClient(
        base_url=config.base_url,
        user_metadata=recipe_user_metadata("recipe_sl_loop"),
        display_name=config.session_name
        or default_cookbook_session_name("sl-loop", wandb_name=config.wandb_name),
    )

    # Check for resuming
    resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    if resume_info:
        training_client = service_client.create_training_client_from_state_with_optimizer(
            resume_info.state_path
        ).result()
        start_batch = resume_info.batch
        logger.info(f"Resuming from batch {start_batch}")
    else:
        training_client = service_client.create_lora_training_client(
            base_model=config.model_name, rank=config.lora_rank
        ).result()
        start_batch = 0

    # Training loop (single epoch)
    total_steps = (
        n_train_batches if config.max_steps is None else min(n_train_batches, config.max_steps)
    )
    logger.info(f"Training for {total_steps} steps")

    # Shuffle dataset
    train_dataset = train_dataset.shuffle(seed=0)

    next_batch = start_batch
    pending = deque()

    def finish_batch(
        step: int,
        batch: list[tinker.Datum],
        current_lr: float,
        start_time: float,
        fwd_bwd_future: tinker.APIFuture[tinker.ForwardBackwardOutput],
        optim_step_future: tinker.APIFuture[tinker.OptimStepResponse],
    ) -> None:
        nonlocal next_batch
        fwd_bwd_result = fwd_bwd_future.result()
        optim_result = optim_step_future.result()
        next_batch = step + 1
        metrics = {}
        if optim_result.metrics:
            metrics.update(optim_result.metrics)

        # Compute train metrics
        train_logprobs = [x["logprobs"] for x in fwd_bwd_result.loss_fn_outputs]
        train_weights = [d.loss_fn_inputs["weights"] for d in batch]
        train_target_tokens = [d.loss_fn_inputs["target_tokens"] for d in batch]
        train_nll = compute_mean_nll(train_logprobs, train_weights)
        # Bits per byte: a tokenizer-independent counterpart to train_mean_nll.
        train_bpb = compute_bpb(train_logprobs, train_weights, train_target_tokens, tokenizer)

        metrics.update(
            num_sequences=len(batch),
            num_tokens=sum(d.model_input.length for d in batch),
            learning_rate=current_lr,
            train_mean_nll=train_nll,
            train_mean_bpb=train_bpb,
            progress=step / n_train_batches,
            time_latency=time.time() - start_time,
        )
        ml_logger.log_metrics(metrics=metrics, step=step)

    for batch_idx in range(start_batch, total_steps):
        step = batch_idx

        # Drain before submitting this batch so weights and the resume cursor agree.
        if config.save_every > 0 and step % config.save_every == 0 and step > 0:
            while pending:
                finish_batch(*pending.popleft())
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"{step:06d}",
                log_path=config.log_path,
                kind="state",
                loop_state={"batch": batch_idx},
                ttl_seconds=config.ttl_seconds,
            )

        start_time = time.time()

        # Linear learning rate schedule
        lr_mult = max(0.0, 1.0 - step / n_train_batches)
        current_lr = config.learning_rate * lr_mult
        adam_params = tinker.AdamParams(learning_rate=current_lr, beta1=0.9, beta2=0.95, eps=1e-8)

        # Get training batch and convert to datums online
        batch_start = batch_idx * config.batch_size
        batch_end = min((batch_idx + 1) * config.batch_size, len(train_dataset))
        batch_rows = train_dataset.select(range(batch_start, batch_end))

        batch = [
            datum
            for row in batch_rows
            for datum in conversation_to_datums(
                row["messages"],  # type: ignore
                renderer,
                config.max_length,
                config.train_on_what,
            )
        ]

        # Submit one step ahead before waiting; this client's requests run in order.
        fwd_bwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
        optim_step_future = training_client.optim_step(adam_params)
        pending.append((step, batch, current_lr, start_time, fwd_bwd_future, optim_step_future))
        if len(pending) >= 2:
            finish_batch(*pending.popleft())

    while pending:
        finish_batch(*pending.popleft())

    # Save final checkpoint
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="final",
        log_path=config.log_path,
        kind="both",
        loop_state={"batch": next_batch},
        ttl_seconds=None,
    )

    ml_logger.close()
    logger.info("Training completed")


if __name__ == "__main__":
    chz.nested_entrypoint(main)

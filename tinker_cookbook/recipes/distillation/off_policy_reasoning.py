"""
Supervised fine-tuning for reasoning tasks using OpenThoughts3.

This script implements standard supervised learning on the OpenThoughts3 dataset,
which contains reasoning traces with chain-of-thought style responses.

Example usage:
    python -m tinker_cookbook.recipes.distillation.off_policy_reasoning \
        model_name=thinkingmachines/Inkling-2-Mini-Base \
        learning_rate=1e-4 \
        batch_size=128 \
        lora_rank=64 \
        wandb_project=cookbook_distillation
"""

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import cast

import chz
import datasets
import tinker
import torch
from tml_renderers import renderers
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Renderer

from tinker_cookbook import checkpoint_utils, cli_utils
from tinker_cookbook.messages import Message, TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.data import (
    StreamingSupervisedDatasetFromHFDataset,
    conversation_to_datums,
)
from tinker_cookbook.supervised.types import (
    ChatDatasetBuilder,
    ChatDatasetBuilderCommonConfig,
    SupervisedDataset,
)
from tinker_cookbook.third_party.tml_renderers_compat import (
    tinker_messages_to_message_list,
    tinker_messages_to_sft_message_list,
)
from tinker_cookbook.utils.lr_scheduling import LRSchedule

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini-Base"


def _split_reply(value: str) -> tuple[str, str | None] | None:
    """Split an OpenThoughts3 reply, ``<think> {reasoning}\\n</think>\\n\\n{answer}``.

    The whitespace after ``<think>`` is dropped. A reply that the teacher's length cap cut has
    no answer. A reply whose think block closes more than once gives ``None``: a finished reply
    with a second ``</think>``, or a cut-off reply that has any ``</think>``.
    """
    if not value.startswith("<think>"):
        raise ValueError(f"OpenThoughts3 reply does not open with <think>: {value[:40]!r}")
    body = value.removeprefix("<think>").lstrip()
    reasoning, sep, answer = body.partition("\n</think>\n\n")
    if "</think>" in reasoning or "</think>" in answer:
        return None
    return (reasoning, answer) if sep else (body, None)


def _message(msg: dict) -> Message:
    """Convert an OpenThoughts3 turn (from/value) to a cookbook message."""
    if msg["from"] == "human":
        return {"role": "user", "content": msg["value"]}
    split = _split_reply(msg["value"])
    if split is None:
        raise ValueError("an assistant turn before the last closes its think block more than once")
    reasoning, answer = split
    if answer is None:
        raise ValueError("an assistant turn before the last has no answer")
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": reasoning}, {"type": "text", "text": answer}],
    }


def _cut_off_datum(
    renderer: Renderer, prompt: list[Message], reasoning: str, max_length: int | None
) -> tinker.Datum:
    """Train a trace cut at the teacher's length cap as its reasoning only.

    An SFT target would close the reasoning with a marker the teacher never wrote. So the datum
    is the generation prompt, the tokens that open the reply's reasoning block, and the
    reasoning, with no end token, because the teacher did not finish the trace.
    """
    spans, _ = renderer.render_for_completion(tinker_messages_to_message_list(prompt))
    prompt_tokens = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
    target = _reasoning_opener(renderer, prompt, prompt_tokens)
    target += renderer.tokenizer.encode_ordinary(reasoning)
    weights = torch.tensor([0.0] * len(prompt_tokens) + [1.0] * len(target))
    return datum_from_model_input_weights(
        tinker.ModelInput.from_ints(prompt_tokens + target), weights, max_length, reduction="mean"
    )


_PROBE = "probe"


def _reasoning_opener(
    renderer: Renderer, prompt: list[Message], prompt_tokens: list[int]
) -> list[int]:
    """Return the tokens a reply writes after the generation prompt and before its reasoning.

    Qwen's generation prompt already opens ``<think>``, so this is empty. An Inkling 2 reply
    opens a thinking message (``<|message_model|><|content_thinking|>``). The tokens come from
    rendering a reply whose reasoning is a known probe text.
    """
    reply: Message = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": _PROBE}, {"type": "text", "text": "x"}],
    }
    sft_input = tinker_messages_to_sft_message_list(
        [*prompt, reply], TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    probe = renderer.tokenizer.encode_ordinary(_PROBE)
    for example in renderer.render_for_sft(sft_input):
        model_input, _ = tml_tinker.training_example_to_tinker_model_input_and_weights(example)
        tokens = model_input.to_ints()
        if tokens[: len(prompt_tokens)] != prompt_tokens:
            continue
        after = tokens[len(prompt_tokens) :]
        for i in range(len(after) - len(probe) + 1):
            if after[i : i + len(probe)] == probe:
                return after[:i]
    raise ValueError(f"{type(renderer).__name__} writes no reasoning after its generation prompt")


def _row_datums(
    row: dict, renderer: Renderer, max_length: int | None, train_on_what: TrainOnWhat
) -> list[tinker.Datum]:
    *history, last = row.get("conversations", [])
    split = _split_reply(last["value"])
    if split is None:
        # The think block closes more than once: skip the row.
        return []
    reasoning, answer = split
    if answer is None:
        # Cut at the teacher's length cap: reasoning with no answer.
        prompt = [_message(msg) for msg in history]
        return [_cut_off_datum(renderer, prompt, reasoning, max_length)]
    return conversation_to_datums(
        [_message(msg) for msg in [*history, last]], renderer, max_length, train_on_what
    )


@chz.chz
class OpenThoughts3Builder(ChatDatasetBuilder):
    """Builder for OpenThoughts3 dataset with streaming support."""

    buffer_size: int = 128 * 3000  # Buffer for shuffle
    max_prompts: int = 128 * 3000  # Maximum number of prompts to train on

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        # Load streaming dataset
        ds = datasets.load_dataset(
            "open-thoughts/OpenThoughts3-1.2M", split="train", streaming=True
        )
        ds = cast(datasets.IterableDataset, ds)

        # Use train_on_what from common_config if provided, otherwise default to ALL_ASSISTANT_MESSAGES
        train_on_what = (
            self.common_config.train_on_what
            if self.common_config.train_on_what
            else TrainOnWhat.ALL_ASSISTANT_MESSAGES
        )

        renderer = self.renderer

        def flatmap_fn(row: dict) -> list[tinker.Datum]:
            return _row_datums(row, renderer, self.common_config.max_length, train_on_what)

        train_dataset = StreamingSupervisedDatasetFromHFDataset(
            hf_dataset=ds,
            batch_size=self.common_config.batch_size,
            length=self.max_prompts,
            flatmap_fn=flatmap_fn,
            buffer_size=self.buffer_size,
        )

        # No test dataset for OpenThoughts3
        return train_dataset, None


@chz.chz
class CLIConfig:
    """Command-line configuration for SFT on OpenThoughts3."""

    # Model configuration
    model_name: str = DEFAULT_MODEL_NAME
    lora_rank: int = 64
    renderer: Renderer | None = None
    load_checkpoint_path: str | None = None

    # Training hyperparameters
    batch_size: int = 128
    learning_rate: float = 1e-3
    lr_schedule: LRSchedule = "linear"
    num_epochs: int = 1
    max_length: int = 16384

    # Dataset configuration
    buffer_size: int = 128 * 3000  # Buffer for randomized shuffle
    max_prompts: int = 128 * 3000  # Maximum number of prompts to train on

    # Logging configuration
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name, or the
    # generated run name when wandb_name is unset.
    session_name: str | None = None

    # Evaluation and checkpointing
    eval_every: int = 50
    save_every: int = 50

    # Service configuration
    base_url: str | None = None

    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"

    max_steps: int | None = None


def _renderer(
    model_name: str,
    renderer: Renderer | None,
    load_checkpoint_path: str | None,
    base_url: str | None,
) -> Renderer:
    if renderer is not None:
        return renderer
    if model_name.split(":", 1)[0] == DEFAULT_MODEL_NAME:
        # Teach Mini-Base the Inkling chat format, not its default Inkling2RoleColon format.
        return renderers.Inkling2()
    return checkpoint_utils.resolve_renderer(
        model_name=model_name,
        renderer=None,
        load_checkpoint_path=load_checkpoint_path,
        base_url=base_url,
    )


def cli_main(cli_config: CLIConfig):
    """Convert CLI config to full config and run training."""

    renderer = _renderer(
        cli_config.model_name,
        cli_config.renderer,
        cli_config.load_checkpoint_path,
        cli_config.base_url,
    )

    # Create log path if not specified
    if cli_config.log_path is not None:
        log_path = cli_config.log_path
        run_name = Path(log_path).name
    else:
        model_name = cli_config.model_name.replace("/", "-")
        run_name = (
            f"sft-openthoughts3-{model_name}-"
            f"{cli_config.lora_rank}rank-{cli_config.learning_rate}lr-"
            f"{cli_config.batch_size}batch-{datetime.now().strftime('%Y-%m-%d-%H-%M')}"
        )
        log_path = cli_utils.runs_path("distillation", run_name)

    # Create wandb name if not specified
    if cli_config.wandb_name is not None:
        wandb_name = cli_config.wandb_name
    else:
        wandb_name = run_name

    cli_utils.check_log_dir(log_path, behavior_if_exists=cli_config.behavior_if_log_dir_exists)

    # Create dataset builder
    common_config = ChatDatasetBuilderCommonConfig(
        renderer=renderer,
        max_length=cli_config.max_length,
        batch_size=cli_config.batch_size,
        train_on_what=None,  # Use default in OpenThoughts3Builder
    )

    dataset_builder = OpenThoughts3Builder(
        common_config=common_config,
        buffer_size=cli_config.buffer_size,
        max_prompts=cli_config.max_prompts,
    )

    # Create full config
    config = train.Config(
        log_path=log_path,
        model_name=cli_config.model_name,
        recipe_name="recipe_distillation_off_policy_reasoning",
        load_checkpoint_path=cli_config.load_checkpoint_path,
        dataset_builder=dataset_builder,
        evaluator_builders=[],
        infrequent_evaluator_builders=[],
        learning_rate=cli_config.learning_rate,
        lr_schedule=cli_config.lr_schedule,
        num_epochs=cli_config.num_epochs,
        base_url=cli_config.base_url,
        wandb_project=cli_config.wandb_project,
        wandb_name=wandb_name,
        session_name=cli_config.session_name or wandb_name,
        lora_rank=cli_config.lora_rank,
        save_every=cli_config.save_every,
        eval_every=cli_config.eval_every,
        max_steps=cli_config.max_steps,
    )

    # Run training
    asyncio.run(train.main(config))


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    cli_main(cli_config)

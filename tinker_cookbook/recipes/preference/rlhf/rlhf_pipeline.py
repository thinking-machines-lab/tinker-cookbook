import asyncio
import logging
from pathlib import Path

import chz
import torch

from tinker_cookbook import checkpoint_utils, cli_utils, model_info, renderers
from tinker_cookbook.preference.comparison_policy_evaluator import ComparisonEvaluator
from tinker_cookbook.preference.preference_datasets import ChatDatasetBuilderFromComparisons
from tinker_cookbook.preference.types import (
    Comparison,
    ComparisonRendererFromChatRenderer,
    LabeledComparison,
    PreferenceModelBuilderFromChatRenderer,
)
from tinker_cookbook.recipes.chat_sl.chat_datasets import NoRobotsBuilder
from tinker_cookbook.recipes.preference.datasets import HHHComparisonBuilder
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.rl import preference_envs, train
from tinker_cookbook.supervised import train as supervised_train
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils.session_naming import default_cookbook_session_name

logger = logging.getLogger(__name__)


DEFAULT_MODEL_NAME = "thinkingmachines/Inkling-2-Mini-Base"


@chz.chz
class CLIConfig:
    base_model: str = DEFAULT_MODEL_NAME
    short_name: str = "inkling_2_mini_base"
    # Policy renderer for the SFT and RL stages. The reward model uses rm_renderer_name.
    renderer_name: str | None = None
    run_sft: bool = True
    run_rm: bool = True
    run_rl: bool = True
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name prefix for the Tinker sessions; each stage appends -sft, -rm, or -rl.
    # Defaults to the stage's wandb_name when set, otherwise a default name based on the
    # recipe is used.
    session_name: str | None = None
    lora_rank: int = 64
    max_length: int = 16384
    batch_size: int = 256

    sft_learning_rate: float = 2e-4
    rm_learning_rate: float = 3e-4
    rl_learning_rate: float = 1e-5
    rl_max_tokens: int = 1024
    rl_group_size: int = 4

    save_every: int = 100
    eval_every: int = 20

    # Logtree configuration - number of groups to log per iteration (0 = disable)
    num_groups_to_log: int = 4

    max_steps: int | None = None


def _stage_name(name: str | None, stage: str) -> str | None:
    return f"{name}-{stage}" if name else None


def sft_stage(
    log_path: str,
    base_model: str,
    wandb_project: str | None,
    wandb_name: str | None,
    lora_rank: int,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    save_every: int,
    eval_every: int,
    max_steps: int | None = None,
    session_name: str | None = None,
    *,
    renderer_name: str,
):
    """
    Train base policy on NoRobots dataset
    """
    # Create common config for the dataset builder
    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=base_model,
        renderer_name=renderer_name,
        max_length=max_length,
        batch_size=batch_size,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )

    # Use NoRobots dataset for SFT
    dataset_builder = NoRobotsBuilder(common_config=common_config)

    # Create training config
    config = supervised_train.Config(
        log_path=log_path,
        model_name=base_model,
        recipe_name="recipe_preference_rlhf_sft",
        renderer_name=renderer_name,
        dataset_builder=dataset_builder,
        evaluator_builders=[],  # Could add evaluators here
        num_epochs=1,
        learning_rate=learning_rate,
        lr_schedule="linear",
        save_every=save_every,
        eval_every=eval_every,
        lora_rank=lora_rank,
        wandb_project=wandb_project,
        wandb_name=_stage_name(wandb_name, "sft"),
        session_name=_stage_name(session_name, "sft")
        or default_cookbook_session_name("rlhf-sft", wandb_name=_stage_name(wandb_name, "sft")),
        max_steps=max_steps,
    )

    # Run training
    asyncio.run(supervised_train.main(config))


def rm_renderer_name(base_model: str) -> str:
    return model_info.get_recommended_renderer_name(base_model)


def train_rm(
    log_path: str,
    base_model: str,
    wandb_project: str | None,
    wandb_name: str | None,
    lora_rank: int,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    save_every: int,
    eval_every: int,
    max_steps: int | None = None,
    session_name: str | None = None,
):
    """Train reward model using Anthropic HHH preference comparisons."""
    # Use HHH comparison builder for Anthropic data
    comparison_builder = HHHComparisonBuilder()

    renderer_name = rm_renderer_name(base_model)

    # Create common config for the dataset builder
    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=base_model,
        renderer_name=renderer_name,
        max_length=max_length,
        batch_size=batch_size,
    )

    # Create the dataset builder that wraps comparisons with rendering
    dataset_builder = ChatDatasetBuilderFromComparisons(
        common_config=common_config, comparison_builder=comparison_builder
    )

    # Create training config
    config = supervised_train.Config(
        log_path=log_path,
        model_name=base_model,
        recipe_name="recipe_preference_rlhf_rm",
        renderer_name=renderer_name,
        dataset_builder=dataset_builder,
        evaluator_builders=[],  # Could add evaluators here
        num_epochs=1,
        learning_rate=learning_rate,
        lr_schedule="linear",
        save_every=save_every,
        eval_every=eval_every,
        lora_rank=lora_rank,
        wandb_project=wandb_project,
        wandb_name=_stage_name(wandb_name, "rm"),
        session_name=_stage_name(session_name, "rm")
        or default_cookbook_session_name("rlhf-rm", wandb_name=_stage_name(wandb_name, "rm")),
        max_steps=max_steps,
    )

    # Run training
    asyncio.run(supervised_train.main(config))


async def train_rl(
    log_path: str,
    sft_log_path: str,
    rm_log_path: str,
    base_model: str,
    wandb_project: str | None,
    wandb_name: str | None,
    lora_rank: int,
    group_size: int,
    batch_size: int,
    learning_rate: float,
    max_tokens: int,
    save_every: int,
    eval_every: int,
    num_groups_to_log: int = 4,
    max_steps: int | None = None,
    session_name: str | None = None,
    *,
    renderer_name: str,
):
    """Train policy using RL with prompts from Anthropic HHH data."""
    # Get checkpoints from previous stages
    sft_checkpoint_dict = checkpoint_utils.get_last_checkpoint(sft_log_path)
    rm_checkpoint_dict = checkpoint_utils.get_last_checkpoint(rm_log_path)

    if sft_checkpoint_dict is None:
        raise ValueError(f"No SFT checkpoint found in {sft_log_path}")
    if rm_checkpoint_dict is None:
        raise ValueError(f"No RM checkpoint found in {rm_log_path}")

    sft_checkpoint = sft_checkpoint_dict.state_path
    rm_weights_path = rm_checkpoint_dict.sampler_path

    # Use HHH comparison builder for prompts
    comparison_builder = HHHComparisonBuilder()

    preference_model_builder = PreferenceModelBuilderFromChatRenderer(
        renderer_name=rm_renderer_name(base_model),
        model_name=base_model,
        rm_weights_path=rm_weights_path,
    )

    rl_dataset_builder = preference_envs.PairwisePreferenceRLDatasetBuilder(
        comparison_builder=comparison_builder,
        policy_renderer_name=renderer_name,
        policy_model_name=base_model,
        preference_model_builder=preference_model_builder,
        batch_size=batch_size,
        group_size=group_size,
        tournament_pattern=preference_envs.TournamentPattern.ALL_PAIRS_BOTH_WAYS,
    )

    def get_evaluator_builder() -> ComparisonEvaluator:
        comparison_builder_eval = HHHComparisonBuilder(test_size=256)
        _, test_dataset = comparison_builder_eval.get_train_and_test_datasets()
        assert test_dataset is not None
        test_labeled_comparisons = [
            comparison_builder_eval.example_to_labeled_comparison(example)  # type: ignore
            for example in test_dataset
        ]
        test_comparisons = [lc.comparison for lc in test_labeled_comparisons if lc is not None]
        return ComparisonEvaluator(
            preference_model_builder=preference_model_builder,
            comparisons=test_comparisons,
            renderer_name=renderer_name,
            model_name_for_tokenizer=base_model,
        )

    config = train.Config(
        model_name=base_model,
        recipe_name="recipe_preference_rlhf_rl",
        renderer_name=renderer_name,
        dataset_builder=rl_dataset_builder,
        load_checkpoint_path=sft_checkpoint,
        learning_rate=learning_rate,
        max_tokens=max_tokens,
        log_path=log_path,
        evaluator_builders=[get_evaluator_builder],
        wandb_project=wandb_project,
        wandb_name=_stage_name(wandb_name, "rl"),
        session_name=_stage_name(session_name, "rl")
        or default_cookbook_session_name("rlhf-rl", wandb_name=_stage_name(wandb_name, "rl")),
        lora_rank=lora_rank,
        save_every=save_every,
        eval_every=eval_every,
        num_groups_to_log=num_groups_to_log,
        max_steps=max_steps,
    )
    await train.main(config)


def check_reward_model_renderer(base_model: str) -> None:
    """Raise ValueError if the reward model would not train on the label token first."""
    # The reward model reads the first token of its answer as the "A" or "B" label.
    renderer_name = rm_renderer_name(base_model)
    comparison_renderer = ComparisonRendererFromChatRenderer(
        renderers.get_renderer(renderer_name, get_tokenizer(base_model))
    )
    probe = LabeledComparison(
        comparison=Comparison(
            prompt_conversation=[{"role": "user", "content": "Say hi."}],
            completion_A=[{"role": "assistant", "content": "Hi!"}],
            completion_B=[{"role": "assistant", "content": "No."}],
        ),
        label="A",
    )
    model_input, weights = comparison_renderer.to_model_input_weights(probe)
    trained = torch.nonzero(weights == 1.0)
    first_token = (
        str(comparison_renderer.tokenizer.decode([model_input.to_ints()[int(trained[0])]]))
        if len(trained) > 0
        else None
    )
    if first_token is None or first_token.strip() != "A":
        raise ValueError(
            f"The reward model for {base_model} uses renderer {renderer_name!r}. That renderer "
            f"trains on {first_token!r} first, not on the label 'A'. Use a base model whose "
            "renderer puts the label first, such as role colon."
        )


def cli_main(cli_config: CLIConfig):
    log_path_root = Path(cli_utils.runs_path(f"rlhf-{cli_config.short_name}"))
    sft_log_path = str(log_path_root / "sft")
    rm_log_path = str(log_path_root / "rm")
    rl_log_path = str(log_path_root / "rl")
    if cli_config.run_rm or cli_config.run_rl:
        check_reward_model_renderer(cli_config.base_model)
    # The policy learns the Inkling chat format on Mini-Base; its registry renderer is role colon.
    renderer_name = cli_config.renderer_name or (
        "tml_v0"
        if cli_config.base_model.split(":", 1)[0] == DEFAULT_MODEL_NAME
        else model_info.get_recommended_renderer_name(cli_config.base_model)
    )
    if cli_config.run_sft:
        sft_stage(
            sft_log_path,
            cli_config.base_model,
            cli_config.wandb_project,
            cli_config.wandb_name,
            cli_config.lora_rank,
            cli_config.batch_size,
            cli_config.sft_learning_rate,
            cli_config.max_length,
            cli_config.save_every,
            cli_config.eval_every,
            max_steps=cli_config.max_steps,
            session_name=cli_config.session_name,
            renderer_name=renderer_name,
        )
    if cli_config.run_rm:
        train_rm(
            rm_log_path,
            cli_config.base_model,
            cli_config.wandb_project,
            cli_config.wandb_name,
            cli_config.lora_rank,
            cli_config.batch_size,
            cli_config.rm_learning_rate,
            cli_config.max_length,
            cli_config.save_every,
            cli_config.eval_every,
            max_steps=cli_config.max_steps,
            session_name=cli_config.session_name,
        )
    if cli_config.run_rl:
        asyncio.run(
            train_rl(
                rl_log_path,
                sft_log_path,
                rm_log_path,
                cli_config.base_model,
                cli_config.wandb_project,
                cli_config.wandb_name,
                cli_config.lora_rank,
                cli_config.rl_group_size,
                cli_config.batch_size,
                cli_config.rl_learning_rate,
                cli_config.rl_max_tokens,
                cli_config.save_every,
                cli_config.eval_every,
                cli_config.num_groups_to_log,
                max_steps=cli_config.max_steps,
                session_name=cli_config.session_name,
                renderer_name=renderer_name,
            )
        )


if __name__ == "__main__":
    cli_config = chz.entrypoint(CLIConfig)
    cli_main(cli_config)

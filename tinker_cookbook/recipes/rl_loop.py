"""
Minimal RL training loop using GRPO-style reward centering.

Variable naming convention (see CONTRIBUTING.md):
    _P: Problem dimension (different questions/prompts in a batch)
    _G: Group dimension (multiple rollouts per problem for variance reduction)
    _T: Token/Time dimension (sequence positions)
    _D: Datum dimension (training examples after flattening)

Example: `tokens_G_T` is a list of token sequences, one per group member.
In this script, datums_D has size P*G (one datum per rollout).
"""

import logging
import time
from typing import Literal

import chz
import datasets
import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Parser
from tqdm import tqdm

from tinker_cookbook import checkpoint_utils, cli_utils
from tinker_cookbook.messages import get_text_content
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.parsing import decoded_reply, finished_parts, parse_reply
from tinker_cookbook.recipes.math_rl.math_env import extract_gsm8k_final_answer
from tinker_cookbook.recipes.math_rl.math_grading import extract_boxed, grade_answer
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list
from tinker_cookbook.utils import ml_log
from tinker_cookbook.utils.git_rev import recipe_user_metadata
from tinker_cookbook.utils.session_naming import default_cookbook_session_name

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARN)


@chz.chz
class Config:
    base_url: str | None = None
    log_path: str = cli_utils.runs_path("rl-loop")
    model_name: str = "thinkingmachines/Inkling-2-Mini-Base"
    batch_size: int = 128
    group_size: int = 16
    learning_rate: float = 4e-5
    lora_rank: int = 32
    save_every: int = 20  # 0 = disabled
    max_tokens: int = 256
    loss_fn: Literal["importance_sampling", "cispo", "gspo", "stable_reinforce"] = (
        "stable_reinforce"
    )
    ttl_seconds: int | None = 604800  # 7 days
    max_steps: int | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name when set, otherwise a
    # default name based on the recipe is used.
    session_name: str | None = None


def get_reward(response: str, answer: str) -> float:
    try:
        given_answer = extract_boxed(response)
        ground_truth = extract_gsm8k_final_answer(answer)
        return 1.0 if grade_answer(given_answer, ground_truth) else 0.0
    except ValueError:
        return 0.0


def with_sampled_provenance(
    datum: types.Datum, prompt_length: int, num_sampled: int, sequence_id: str
) -> types.Datum:
    """Name the sampled sequence behind every position, as stable_reinforce requires.

    The model input is the prompt plus all but the last sampled token; the targets are the
    same tokens shifted by one, so they cover the prompt from its second token on.
    """
    return datum.with_provenance(
        model_input=[
            types.PromptProvenanceSpan(sequence_id=sequence_id, length=prompt_length),
            types.SampledProvenanceSpan(sequence_id=sequence_id, length=num_sampled - 1),
        ],
        loss_fn_inputs=[
            types.PromptProvenanceSpan(sequence_id=sequence_id, offset=1, length=prompt_length - 1),
            types.SampledProvenanceSpan(sequence_id=sequence_id, length=num_sampled),
        ],
    )


def main(config: Config):
    # Setup logging
    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        wandb_name=config.wandb_name,
        config=config,
        do_configure_logging_module=True,
    )

    renderer = get_default_renderer(config.model_name)
    logger.info(f"Using renderer: {renderer!r}")

    # Load GSM8K dataset
    logger.info("Loading dataset...")
    dataset = datasets.load_dataset("openai/gsm8k", "main")
    assert isinstance(dataset, datasets.DatasetDict)
    train_dataset = dataset["train"]

    question_suffix = " Provide a numerical answer without units, written inside \\boxed{}."

    convo_prefix = [
        {
            "role": "user",
            "content": "How many r's are in strawberry?" + question_suffix,
        },
        {
            "role": "assistant",
            "content": "Let's spell the word out and number all the letters: 1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. We have r's at positions 3, 8, and 9. \\boxed{3}",
        },
    ]

    n_train_batches = len(train_dataset) // config.batch_size

    # Setup training client
    service_client = tinker.ServiceClient(
        base_url=config.base_url,
        user_metadata=recipe_user_metadata("recipe_rl_loop"),
        display_name=config.session_name
        or default_cookbook_session_name("rl-loop", wandb_name=config.wandb_name),
    )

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

    sampling_params = tinker.types.SamplingParams(
        max_tokens=config.max_tokens,
        stop=renderer.stop(),
    )
    # Optimizer step
    adam_params = types.AdamParams(
        learning_rate=config.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8
    )

    total_steps = (
        n_train_batches if config.max_steps is None else min(n_train_batches, config.max_steps)
    )
    logger.info(f"Training for {total_steps} batches")

    # Main training loop
    for batch_idx in range(start_batch, n_train_batches):
        if config.max_steps is not None and batch_idx >= config.max_steps:
            break

        t_start = time.time()
        metrics: dict[str, float] = {
            "progress/batch": batch_idx,
            "optim/lr": config.learning_rate,
            "progress/done_frac": (batch_idx + 1) / n_train_batches,
        }

        # Save checkpoint
        if config.save_every > 0 and batch_idx % config.save_every == 0 and batch_idx > 0:
            checkpoint_utils.save_checkpoint(
                training_client=training_client,
                name=f"{batch_idx:06d}",
                log_path=config.log_path,
                kind="state",
                loop_state={"batch": batch_idx},
                ttl_seconds=config.ttl_seconds,
            )

        # Get training batch and convert to datums online
        batch_start = batch_idx * config.batch_size
        batch_end = min((batch_idx + 1) * config.batch_size, len(train_dataset))
        batch_rows = train_dataset.select(range(batch_start, batch_end))

        sampling_client = training_client.save_weights_and_get_sampling_client(
            record_stability_info=config.loss_fn == "stable_reinforce"
        ).result()

        datums_D: list[types.Datum] = []
        rewards_P: list[float] = []
        futures_P: list[tinker.APIFuture[types.SampleResponse]] = []
        prompts_P: list[types.ModelInput] = []
        parsers_P: list[Parser] = []
        for question in batch_rows["question"]:
            convo = [
                *convo_prefix,
                {"role": "user", "content": question + question_suffix},
            ]
            spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(convo))
            model_input = tml_tinker.token_spans_to_tinker_model_input(spans)

            # Generate group_size responses in a single call
            future = sampling_client.sample(
                prompt=model_input,
                num_samples=config.group_size,
                sampling_params=sampling_params,
            )
            futures_P.append(future)
            prompts_P.append(model_input)
            parsers_P.append(parser)

        for future, prompt, parser, answer in tqdm(
            zip(futures_P, prompts_P, parsers_P, batch_rows["answer"]),
            total=len(futures_P),
            desc=f"Sampling batch {batch_idx}",
        ):
            sample_result = future.result()
            rewards_G: list[float] = []
            sampled_tokens_G_T: list[list[int]] = []
            logprobs_G_T: list[list[float]] = []
            sequence_ids_G: list[str] = []
            for sequence in sample_result.sequences:
                if not sequence.tokens:
                    raise ValueError("Expected at least one token per completion")
                sampled_tokens = sequence.tokens
                sampled_logprobs = sequence.logprobs
                assert sampled_logprobs is not None

                sampled_tokens_G_T.append(sampled_tokens)
                logprobs_G_T.append(sampled_logprobs)
                sequence_ids_G.append(sequence.sequence_id)

                try:
                    message = parse_reply(parser, sampled_tokens)
                except ValueError as e:
                    message = finished_parts(renderer, sampled_tokens, e) or decoded_reply(
                        renderer, sampled_tokens
                    )
                content = get_text_content(message)
                reward = get_reward(content, answer)
                rewards_G.append(reward)

            mean_reward = sum(rewards_G) / len(rewards_G)
            advantages_G = [reward - mean_reward for reward in rewards_G]
            rewards_P.append(mean_reward)

            # check if all advantages are zero
            if all(advantage == 0.0 for advantage in advantages_G):
                # Skip question because all advantages are the same
                continue

            for sampled_tokens, logprobs, advantage, sequence_id in zip(
                sampled_tokens_G_T, logprobs_G_T, advantages_G, sequence_ids_G
            ):
                ob_len = prompt.length - 1
                # A lone EOS is still a target. The prompt already predicts it,
                # so there's no input chunk to append.
                model_input = prompt
                if len(sampled_tokens) > 1:
                    model_input = prompt.append(types.EncodedTextChunk(tokens=sampled_tokens[:-1]))
                target_tokens = [0] * ob_len + sampled_tokens
                padded_logprobs = [0.0] * ob_len + logprobs
                padded_advantages = [0.0] * ob_len + [advantage] * (model_input.length - ob_len)
                assert (
                    model_input.length
                    == len(target_tokens)
                    == len(padded_logprobs)
                    == len(padded_advantages)
                ), (
                    f"model_input.length: {model_input.length}, len(target_tokens): {len(target_tokens)}, "
                    f"len(padded_logprobs): {len(padded_logprobs)}, len(padded_advantages): {len(padded_advantages)}"
                )
                loss_fn_inputs = {
                    "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                    "logprobs": TensorData.from_torch(torch.tensor(padded_logprobs)),
                    "advantages": TensorData.from_torch(torch.tensor(padded_advantages)),
                }
                if config.loss_fn == "gspo":
                    # Take the sequence ratio over the sampled tokens.
                    ratio_mask = [0.0] * ob_len + [1.0] * len(sampled_tokens)
                    loss_fn_inputs["sequence_ratio_mask"] = TensorData.from_torch(
                        torch.tensor(ratio_mask)
                    )
                datum = types.Datum(model_input=model_input, loss_fn_inputs=loss_fn_inputs)
                if config.loss_fn == "stable_reinforce":
                    datum = with_sampled_provenance(
                        datum, prompt.length, len(sampled_tokens), sequence_id
                    )
                datums_D.append(datum)

        # Training step
        if len(datums_D) == 0:
            logger.warning("Batch %d: all advantages zero, skipping training step", batch_idx)
        else:
            fwd_bwd_future = training_client.forward_backward(datums_D, loss_fn=config.loss_fn)
            optim_step_future = training_client.optim_step(adam_params)
            _fwd_bwd_result = fwd_bwd_future.result()
            optim_result = optim_step_future.result()

            if optim_result.metrics:
                metrics.update(optim_result.metrics)

        # Log metrics
        metrics["time/total"] = time.time() - t_start
        metrics["reward/total"] = sum(rewards_P) / len(rewards_P)
        ml_logger.log_metrics(metrics, step=batch_idx)

        # Save final checkpoint
    checkpoint_utils.save_checkpoint(
        training_client=training_client,
        name="final",
        log_path=config.log_path,
        kind="both",
        loop_state={"batch": n_train_batches},
        ttl_seconds=None,
    )
    ml_logger.close()
    logger.info("Training completed")


if __name__ == "__main__":
    chz.nested_entrypoint(main)

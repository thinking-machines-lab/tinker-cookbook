import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass

import chz
import tinker
from termcolor import colored
from tinker.types import ModelInput
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Parser, Renderer

from tinker_cookbook.completers import MessageCompleter, StopCondition, TinkerMessageCompleter
from tinker_cookbook.messages import get_text_content
from tinker_cookbook.parsing import ParseTermination, decoded_reply, finished_parts, parse_reply
from tinker_cookbook.recipes.rubric.data import (
    Conversation,
    Rubric,
    RubricBasedDatapoint,
    RubricDatapointListBuilder,
)
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
)
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list
from tinker_cookbook.utils import logtree
from tinker_cookbook.utils.logtree_formatters import ConversationFormatter


class RubricGradedEnv(Env):
    def __init__(
        self,
        renderer: Renderer,
        datapoint: RubricBasedDatapoint,
        grader_llm: MessageCompleter,
        debug: bool = False,
        format_coef: float = 0.1,
    ):
        """
        Initialize the RubricGradedEnv. In this environment, the policy model sees the conversation,
        creates a response, and then the grader language model grades the response based on the rubric.
        """
        self.renderer = renderer
        self._parser: Parser | None = None
        self.datapoint = datapoint
        self.grader_llm = grader_llm
        self.debug = debug
        self.format_coef = format_coef

    @property
    def rubric_items(self) -> Sequence[Rubric]:
        return self.datapoint.rubric_items

    @property
    def convo(self) -> Conversation:
        return self.datapoint.convo

    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.stop()

    async def initial_observation(self) -> tuple[ModelInput, StopCondition]:
        spans, self._parser = self.renderer.render_for_completion(
            tinker_messages_to_message_list(self.convo)
        )
        model_input = tml_tinker.token_spans_to_tinker_model_input(spans)
        return model_input, self.stop_condition

    async def _grade_with_rubric(self, convo: Conversation, rubric: Rubric) -> tuple[float, str]:
        # this is the conversation for the grader
        # effectively it's just one user turn
        grader_prompt = rubric.get_grader_prompt(convo)

        # obtain the response from the grader and convert it to a score
        grader_response = await self.grader_llm(grader_prompt)
        grader_response_content = get_text_content(grader_response)
        score = rubric.extract_score(grader_response_content)
        if self.debug:
            print(colored("=" * 80, "yellow"))
            print(colored("DEBUG: First Turn of Grader Prompt", "yellow"))
            print(colored("=" * 80, "yellow"))
            print(colored(grader_prompt[0]["content"], "yellow") + "\n")

            print(colored("=" * 80, "magenta"))
            print(colored("DEBUG: Score", "magenta"))
            print(colored("=" * 80, "magenta"))
            print(colored(f"Grader Response: {grader_response_content}", "magenta") + "\n")
            print(colored(f"Extracted Score: {score}", "magenta") + "\n")
        return score, grader_response_content

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        with logtree.scope_header("Prompt"):
            logtree.log_formatter(ConversationFormatter(messages=self.convo))

        # obtain the policy action message
        assert self._parser is not None, "step() called before initial_observation()"
        try:
            policy_action_message = parse_reply(self._parser, action)
            termination = ParseTermination.STOP_SEQUENCE
        except ValueError as e:
            partial = finished_parts(self.renderer, action, e)
            if partial is not None:
                policy_action_message, termination = partial, ParseTermination.STOP_SEQUENCE
            else:
                policy_action_message = decoded_reply(self.renderer, action)
                termination = ParseTermination.MALFORMED
        format_valid = termination.is_stop_sequence
        format_score = float(format_valid)

        if self.debug:
            print("\n" + colored("=" * 80, "blue"))
            print(colored("DEBUG: Original Conversation (self.convo)", "blue"))
            print(colored("=" * 80, "blue"))
            print(colored(json.dumps(self.convo, indent=2), "blue") + "\n")

            print(colored("=" * 80, "green"))
            print(colored("DEBUG: Policy Action Message", "green"))
            print(colored("=" * 80, "green"))
            print(colored(json.dumps(policy_action_message, indent=2), "green") + "\n")
            print(colored(f"Termination: {termination}", "green") + "\n")

        with logtree.scope_header("Policy Response"):
            logtree.log_formatter(ConversationFormatter(messages=[policy_action_message]))
            logtree.log_text(f"Termination: {termination}")

        convo = self.convo + [policy_action_message]
        results = await asyncio.gather(
            *[self._grade_with_rubric(convo, rubric_item) for rubric_item in self.rubric_items]
        )
        scores = [score for score, _ in results]
        avg_score = sum(scores) / len(scores)

        with logtree.scope_header("Rubric Grades"):
            rows = []
            for idx, (rubric_item, (score, grader_response)) in enumerate(
                zip(self.rubric_items, results, strict=True),
                start=1,
            ):
                rows.append(
                    {
                        "#": idx,
                        "score": f"{score:.3f}",
                        "criterion": rubric_item.rubric_str[:120]
                        + ("..." if len(rubric_item.rubric_str) > 120 else ""),
                    }
                )
                with logtree.scope_header(f"Rubric {idx}: score={score:.3f}"):
                    logtree.log_text(f"Criterion: {rubric_item.rubric_str}")
                    logtree.details(grader_response, summary="Model output", pre=True)
            logtree.table(rows, caption="Per-rubric scores")

        # Apply format penalty similar to ProblemEnv
        format_penalty = self.format_coef * (format_score - 1)
        total_reward = format_penalty + avg_score

        with logtree.scope_header("Reward Terms"):
            logtree.table_from_dict(
                {
                    "rubric_score_mean": f"{avg_score:.3f}",
                    "format_valid": format_valid,
                    "format_penalty": f"{format_penalty:.3f}",
                    "total_reward": f"{total_reward:.3f}",
                },
                caption="Per-step reward breakdown",
            )

        return StepResult(
            reward=total_reward,
            episode_done=True,
            next_observation=tml_tinker.token_spans_to_tinker_model_input(
                self.renderer.render_for_completion(tinker_messages_to_message_list(convo))[0]
            ),
            next_stop_condition=self.stop_condition,
            metrics={
                "format": format_score,
                "rubric_score": avg_score,
            },
            logs={
                "format_valid": int(format_valid),
                "termination": str(termination),
                "num_rubrics": len(self.rubric_items),
            },
        )


@dataclass(frozen=True)
class RubricGradedEnvGroupBuilder(EnvGroupBuilder):
    renderer: Renderer
    datapoint: RubricBasedDatapoint
    grader_llm: MessageCompleter
    group_size: int

    async def make_envs(self) -> Sequence[RubricGradedEnv]:
        return [
            RubricGradedEnv(
                renderer=self.renderer,
                datapoint=self.datapoint,
                grader_llm=self.grader_llm,
            )
            for _ in range(self.group_size)
        ]


@dataclass(frozen=True)
class RubricGradedDataset(RLDataset):
    renderer: Renderer
    batch_size: int
    group_size: int
    datapoints: Sequence[RubricBasedDatapoint]
    grader_llm: MessageCompleter

    def get_batch(self, index: int) -> Sequence[RubricGradedEnvGroupBuilder]:
        batch = [
            RubricGradedEnvGroupBuilder(
                renderer=self.renderer,
                datapoint=self.datapoints[index * self.batch_size + i],
                grader_llm=self.grader_llm,
                group_size=self.group_size,
            )
            for i in range(self.batch_size)
        ]
        return batch

    def __len__(self) -> int:
        return len(self.datapoints) // self.batch_size


@chz.chz
class RubricGradedDatasetBuilder(RLDatasetBuilder):
    renderer: Renderer
    batch_size: int
    train_group_size: int
    test_group_size: int = 1

    train_datapoint_list_builder: RubricDatapointListBuilder
    test_datapoint_list_builder: RubricDatapointListBuilder | None = None

    base_url: str | None = None
    grader_llm_name: str = "Qwen/Qwen3.6-35B-A3B"
    grader_renderer: Renderer

    def get_renderer(self) -> Renderer | None:
        return self.renderer

    def _get_grader_llm(self) -> MessageCompleter:
        service_client = tinker.ServiceClient(base_url=self.base_url)
        sampling_client = service_client.create_sampling_client(
            base_model=self.grader_llm_name
        ).result()
        return TinkerMessageCompleter(
            sampling_client=sampling_client, renderer=self.grader_renderer, max_tokens=2048
        )

    async def __call__(self) -> tuple[RubricGradedDataset, RubricGradedDataset | None]:
        train_datapoints = self.train_datapoint_list_builder()
        test_datapoints = None
        if self.test_datapoint_list_builder is not None:
            test_datapoints = self.test_datapoint_list_builder()

        assert train_datapoints is not None, "Train datapoints are required"
        train_dataset = RubricGradedDataset(
            renderer=self.renderer,
            batch_size=self.batch_size,
            group_size=self.train_group_size,
            datapoints=train_datapoints,
            grader_llm=self._get_grader_llm(),
        )
        if test_datapoints is None:
            return train_dataset, None
        else:
            test_dataset = RubricGradedDataset(
                renderer=self.renderer,
                batch_size=len(test_datapoints),
                group_size=self.test_group_size,
                datapoints=test_datapoints,
                grader_llm=self._get_grader_llm(),
            )
            return train_dataset, test_dataset

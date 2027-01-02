import asyncio
from collections.abc import Callable
from typing import Any

import tinker
from tinker import types
from tml_renderers import renderers
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Parser, Renderer

from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
from tinker_cookbook.messages import Message, get_text_content
from tinker_cookbook.parsing import decoded_reply, finished_parts, parse_reply
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list


def _render_prompt(renderer: Renderer, messages: list[Message]) -> tuple[tinker.ModelInput, Parser]:
    spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(messages))
    return tml_tinker.token_spans_to_tinker_model_input(spans), parser


class CustomEvaluator(SamplingClientEvaluator):
    """
    A toy SamplingClientEvaluator that runs a custom evaluation and returns its metrics.
    """

    def __init__(
        self,
        dataset: Any,
        grader_fn: Callable[[str, str], bool],
        renderer: Renderer,
    ):
        """
        Initialize the CustomEvaluator.
        Args:
            config: Configuration object containing all evaluation parameters
        """
        self.dataset = dataset
        self.grader_fn = grader_fn
        self.renderer = renderer

    async def __call__(self, sampling_client: tinker.SamplingClient) -> dict[str, float]:
        """
        Run custom evaluation on the given sampling client and return metrics.
        Args:
            sampling_client: The sampling client to evaluate
        Returns:
            Dictionary of metrics from inspect evaluation
        """

        metrics = {}

        num_examples = len(self.dataset)
        num_correct = 0

        sampling_params = types.SamplingParams(
            max_tokens=100,
            temperature=0.7,
            top_p=1.0,
            stop=self.renderer.stop(),
        )

        for datum in self.dataset:
            model_input, parser = _render_prompt(
                self.renderer, [Message(role="user", content=datum["input"])]
            )
            # Generate response
            r: types.SampleResponse = await sampling_client.sample(
                prompt=model_input, num_samples=1, sampling_params=sampling_params
            )
            tokens: list[int] = r.sequences[0].tokens
            try:
                response = parse_reply(parser, tokens)
            except ValueError as e:
                response = finished_parts(self.renderer, tokens, e) or decoded_reply(
                    self.renderer, tokens
                )
            content = get_text_content(response)
            if self.grader_fn(content, datum["output"]):
                num_correct += 1

        metrics["accuracy"] = num_correct / num_examples if num_examples > 0 else 0.0
        return metrics


QA_DATASET = [
    {"input": "What is the capital of France?", "output": "Paris"},
    {"input": "What is the capital of Germany?", "output": "Berlin"},
    {"input": "What is the capital of Italy?", "output": "Rome"},
]


def grader_fn(response: str, target: str) -> bool:
    return target.lower() in response.lower()


async def main():
    evaluator = CustomEvaluator(
        dataset=QA_DATASET,
        grader_fn=grader_fn,
        renderer=renderers.Qwen35.disable_thinking(),
    )
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model="Qwen/Qwen3.5-9B").result()
    result = await evaluator(sampling_client)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())

"""
Implementations that correspond to a model or policy that can be sampled from, but with different amounts of additional structure.

The TokenCompleter operates on tokens. This is the version used by RL algorithms, because RL algorithms work on Tokens. The MessageCompleter operates on messages, so it needs to be used with a renderer.

Evals and other code should use the appropriate interface.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self, TypeAlias

import tinker
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Renderer

from tinker_cookbook.messages import Message
from tinker_cookbook.parsing import decoded_reply, finished_parts, parse_reply, with_end_token
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

# Interfaces

# What tinker.SamplingParams.stop accepts, so a renderer's stop() passes through as is.
StopCondition: TypeAlias = str | Sequence[str] | Sequence[int] | None


@dataclass
class TokensWithLogprobs:
    """A sequence of token IDs with optional log-probabilities and a stop reason."""

    tokens: list[int]
    maybe_logprobs: list[float] | None
    stop_reason: tinker.StopReason = "stop"
    # Tinker's id for the sampled sequence, used for provenance; None if the completer has none.
    # https://tinker-docs.thinkingmachines.ai/tinker/datum/#provenance
    sequence_id: str | None = None
    # Prompt tokens billed as prefix-cache hits for this sample (SampleResponse.prompt_cache_hit_tokens).
    prompt_cache_hit_tokens: int = 0

    @property
    def logprobs(self) -> list[float]:
        if self.maybe_logprobs is None:
            raise ValueError("Logprobs are not available")
        return self.maybe_logprobs

    @classmethod
    def from_sample_response(cls, sample_result: tinker.SampleResponse) -> Self:
        """Convert a single-sequence ``tinker.SampleResponse`` into ``TokensWithLogprobs``.

        Copies tokens, logprobs, stop reason, ``sequence_id`` (for datum
        provenance), and ``prompt_cache_hit_tokens`` (for prefix-cache and
        cost accounting).
        """
        if len(sample_result.sequences) != 1:
            raise ValueError(
                f"Expected a single sampled sequence, got {len(sample_result.sequences)}"
            )
        sampled_seq = sample_result.sequences[0]
        if sampled_seq.logprobs is None:
            raise ValueError("Sampled sequence has no logprobs")

        return cls(
            tokens=sampled_seq.tokens,
            maybe_logprobs=sampled_seq.logprobs,
            stop_reason=sampled_seq.stop_reason,
            sequence_id=sampled_seq.sequence_id,
            prompt_cache_hit_tokens=sample_result.prompt_cache_hit_tokens,
        )


class TokenCompleter:
    """Abstract interface for generating tokens from a prompt."""

    async def __call__(
        self,
        model_input: tinker.ModelInput,
        stop: StopCondition,
        *,
        max_tokens: int | None = None,
    ) -> TokensWithLogprobs:
        """Generate a token sequence from the given model input.

        Args:
            model_input (tinker.ModelInput): The tokenized prompt to complete from.
            stop (StopCondition): Stop sequences (strings) or stop token IDs
                that terminate generation.
            max_tokens (int | None): Optional per-call cap on the number of
                generated tokens.  When set, implementations should generate at
                most this many tokens (combined with any implementation-level
                limit by taking the minimum).  ``None`` (default) means no
                per-call override.  Rollout runners use this to enforce
                per-turn token budgets.

        Returns:
            TokensWithLogprobs: The generated tokens with their log-probabilities
                and stop reason.
        """
        raise NotImplementedError


class MessageCompleter:
    """Abstract interface for generating message responses."""

    # TODO maybe add n_samples to the interfaces?
    async def __call__(self, messages: list[Message]) -> Message:
        """Generate an assistant message given a conversation history.

        Args:
            messages (list[Message]): The conversation history as a
                list of message dicts with ``role`` and ``content`` keys.

        Returns:
            Message: The generated assistant message, which may include
                ``tool_calls`` if the model produced them.
        """
        raise NotImplementedError


# Implementations


@dataclass
class TinkerTokenCompleter(TokenCompleter):
    """Token completer that uses a tinker.SamplingClient to sample actions.

    Args:
        sampling_client (tinker.SamplingClient): Client used to sample from
            the model.
        max_tokens (int): Maximum number of tokens to generate per call.
        temperature (float): Sampling temperature. Default: 1.0.
        context_window (int | None): Model's total context window size. When
            set, ``max_tokens`` is dynamically capped per request so that
            ``prompt_tokens + max_tokens <= context_window``. This prevents
            "prompt + max_tokens exceeds context window" API errors.

    Example::

        completer = TinkerTokenCompleter(sampling_client, max_tokens=512)
        result = await completer(model_input, stop=["<|endoftext|>"])
        print(result.tokens, result.logprobs)
    """

    sampling_client: tinker.SamplingClient
    max_tokens: int
    temperature: float = 1.0
    context_window: int | None = None

    async def __call__(
        self,
        model_input: tinker.ModelInput,
        stop: StopCondition,
        *,
        max_tokens: int | None = None,
    ) -> TokensWithLogprobs:
        """Sample an action from the policy given an observation.

        A per-call ``max_tokens`` override is combined with the completer's own
        ``max_tokens`` by taking the minimum, and the ``context_window`` cap
        (when configured) still applies on top.
        """
        if max_tokens is not None:
            max_tokens = min(self.max_tokens, max_tokens)
        else:
            max_tokens = self.max_tokens
        if self.context_window is not None:
            max_tokens = min(max_tokens, self.context_window - model_input.length)
            if max_tokens <= 0:
                raise ValueError(
                    f"Prompt length ({model_input.length}) exceeds context window "
                    f"({self.context_window}). No room for generation."
                )

        # Sample from the model
        sample_result = await self.sampling_client.sample(
            prompt=model_input,
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                stop=stop,
                max_tokens=max_tokens,
                temperature=self.temperature,
            ),
        )

        return TokensWithLogprobs.from_sample_response(sample_result)


class TinkerMessageCompleter(MessageCompleter):
    """Message completer that uses a tinker.SamplingClient to generate responses.

    Args:
        sampling_client (tinker.SamplingClient): Client used to sample from
            the model.
        renderer (Renderer): Renderer that converts between messages
            and token sequences.
        max_tokens (int): Maximum number of tokens to generate per call.
        stop_condition (StopCondition | None): Custom stop condition. If ``None``,
            uses the renderer's default stop sequences. A reply that ends on a custom
            stop is parsed as finished. This raises ``ValueError`` when the renderer's
            ``stop()`` is not a string or a list of token IDs.
        temperature (float): Sampling temperature. Default: 1.0.

    A reply that is cut off, or that ``finished_parts`` cannot read, comes back as an
    assistant message with the decoded tokens as its content.

    Example::

        completer = TinkerMessageCompleter(sampling_client, renderer, max_tokens=512)
        response = await completer([
            {"role": "user", "content": "What is 2+2?"}
        ])
        print(response["content"])
    """

    def __init__(
        self,
        sampling_client: tinker.SamplingClient,
        renderer: Renderer,
        max_tokens: int,
        stop_condition: StopCondition | None = None,
        temperature: float = 1.0,
    ):
        self.sampling_client = sampling_client
        self.renderer = renderer
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.stop_condition = renderer.stop() if stop_condition is None else stop_condition
        self._caller_stop = stop_condition is not None

    async def __call__(self, messages: list[Message]) -> Message:
        spans, parser = self.renderer.render_for_completion(
            tinker_messages_to_message_list(messages)
        )
        model_input = tml_tinker.token_spans_to_tinker_model_input(spans)

        # Sample from the model
        response = await self.sampling_client.sample(
            model_input,
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stop=self.stop_condition,
            ),
        )

        sequence = response.sequences[0]
        tokens = list(sequence.tokens)
        if self._caller_stop and sequence.stop_reason == "stop":
            tokens = with_end_token(self.renderer, tokens)
        try:
            return parse_reply(parser, tokens)
        except ValueError as e:
            return finished_parts(self.renderer, tokens, e) or decoded_reply(self.renderer, tokens)

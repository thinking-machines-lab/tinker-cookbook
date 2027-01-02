"""Tests for ``TinkerTokenCompleter``: the per-call ``max_tokens`` override and
the fields it copies from the SDK's ``SampleResponse``."""

import asyncio
import inspect
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, cast

import pytest
import tinker
import torch
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
from tinker.types import (
    PromptProvenanceSpan,
    SampledProvenanceSpan,
    SampledSequence,
    SampleResponse,
)
from tml_renderers import renderers

from tinker_cookbook.completers import (
    TinkerMessageCompleter,
    TinkerTokenCompleter,
    TokenCompleter,
    TokensWithLogprobs,
)
from tinker_cookbook.messages import Message, get_text_content
from tinker_cookbook.rl.data_processing import assemble_training_data
from tinker_cookbook.rl.metric_util import compute_trajectory_metrics
from tinker_cookbook.rl.train import rollout_usage
from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup, Transition
from tinker_cookbook.utils.cost_estimation import CostTracker, TokenCostRates, TokenUsage


@dataclass
class _FakeSequence:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str = "stop"
    sequence_id: str = "seq-0"


@dataclass
class _FakeSampleResult:
    sequences: list[_FakeSequence]
    prompt_cache_hit_tokens: int = 0


class _RecordingSamplingClient:
    """Stub sampling client that records the sampling params of each request."""

    def __init__(self) -> None:
        self.requests: list[tinker.SamplingParams] = []

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> AwaitableConcurrentFuture[_FakeSampleResult]:
        self.requests.append(sampling_params)
        future: Future[_FakeSampleResult] = Future()
        future.set_result(
            _FakeSampleResult(sequences=[_FakeSequence(tokens=[1, 2], logprobs=[-0.1, -0.2])])
        )
        return AwaitableConcurrentFuture(future)


def _make_completer(**kwargs: Any) -> tuple[TinkerTokenCompleter, _RecordingSamplingClient]:
    client = _RecordingSamplingClient()
    completer = TinkerTokenCompleter(sampling_client=client, **kwargs)  # type: ignore[arg-type]
    return completer, client


def _prompt(n_tokens: int) -> tinker.ModelInput:
    return tinker.ModelInput.from_ints(list(range(n_tokens)))


class TestTinkerTokenCompleterMaxTokensOverride:
    def test_default_uses_completer_max_tokens(self):
        completer, client = _make_completer(max_tokens=128)
        asyncio.run(completer(_prompt(4), stop=["<stop>"]))
        assert client.requests[0].max_tokens == 128

    def test_override_smaller_wins(self):
        completer, client = _make_completer(max_tokens=128)
        asyncio.run(completer(_prompt(4), stop=["<stop>"], max_tokens=16))
        assert client.requests[0].max_tokens == 16

    def test_override_larger_is_clamped_to_completer_limit(self):
        completer, client = _make_completer(max_tokens=128)
        asyncio.run(completer(_prompt(4), stop=["<stop>"], max_tokens=1024))
        assert client.requests[0].max_tokens == 128

    def test_context_window_still_caps_override(self):
        completer, client = _make_completer(max_tokens=128, context_window=20)
        asyncio.run(completer(_prompt(10), stop=["<stop>"], max_tokens=64))
        assert client.requests[0].max_tokens == 10  # context_window - prompt length

    def test_context_window_overflow_still_raises(self):
        completer, _ = _make_completer(max_tokens=128, context_window=8)
        with pytest.raises(ValueError, match="exceeds context window"):
            asyncio.run(completer(_prompt(10), stop=["<stop>"], max_tokens=4))


class TestTokenCompleterInterface:
    def test_base_call_accepts_max_tokens_kwarg(self):
        with pytest.raises(NotImplementedError):
            asyncio.run(TokenCompleter()(_prompt(1), stop=["<stop>"], max_tokens=4))

    def test_implementations_accept_max_tokens_keyword_only(self):
        from tinker_cookbook.rl.play_w_env import ManualPolicy

        for impl in [TokenCompleter, TinkerTokenCompleter, ManualPolicy]:
            params = inspect.signature(impl.__call__).parameters
            assert "max_tokens" in params, impl
            param = params["max_tokens"]
            assert param.kind is inspect.Parameter.KEYWORD_ONLY, impl
            assert param.default is None, impl


class _FixedResponseSamplingClient:
    """Stub sampling client that returns one real ``SampleResponse`` for every request."""

    def __init__(self, response: SampleResponse) -> None:
        self.response = response

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> AwaitableConcurrentFuture[SampleResponse]:
        future: Future[SampleResponse] = Future()
        future.set_result(self.response)
        return AwaitableConcurrentFuture(future)


class TestTinkerTokenCompleterSampleResponseFields:
    @pytest.mark.parametrize("cache_hits", [0, 7])
    def test_prompt_cache_hit_tokens_are_copied_from_the_response(self, cache_hits: int):
        sequence = SampledSequence(
            stop_reason="stop",
            sequence_id="seq-0",
            _tokens_list=[1, 2],
            _logprobs_list=[-0.1, -0.2],
        )
        response = SampleResponse(sequences=[sequence], prompt_cache_hit_tokens=cache_hits)
        completer = TinkerTokenCompleter(
            sampling_client=_FixedResponseSamplingClient(response),  # type: ignore[arg-type]
            max_tokens=16,
        )

        result = asyncio.run(completer(_prompt(4), stop=["<stop>"]))

        assert result.prompt_cache_hit_tokens == cache_hits
        assert result.sequence_id == "seq-0"
        assert result.tokens == [1, 2]


class TestTokensWithLogprobsFromSampleResponse:
    @pytest.mark.parametrize("stop_reason", ["stop", "length"])
    @pytest.mark.parametrize("cache_hits", [0, 12])
    def test_copies_all_fields_from_sample_response(
        self, stop_reason: tinker.StopReason, cache_hits: int
    ):
        sequence = SampledSequence(
            stop_reason=stop_reason,
            sequence_id="seq-42",
            _tokens_list=[10, 20, 30],
            _logprobs_list=[-0.1, -0.2, -0.3],
        )
        response = SampleResponse(sequences=[sequence], prompt_cache_hit_tokens=cache_hits)

        result = TokensWithLogprobs.from_sample_response(response)

        assert result.tokens == [10, 20, 30]
        assert result.maybe_logprobs == [-0.1, -0.2, -0.3]
        assert result.logprobs == [-0.1, -0.2, -0.3]
        assert result.stop_reason == stop_reason
        assert result.sequence_id == "seq-42"
        assert result.prompt_cache_hit_tokens == cache_hits

    def test_empty_completion_with_empty_logprobs_is_accepted(self):
        sequence = SampledSequence(
            stop_reason="stop",
            sequence_id="seq-empty",
            _tokens_list=[],
            _logprobs_list=[],
        )
        response = SampleResponse(sequences=[sequence], prompt_cache_hit_tokens=4)

        result = TokensWithLogprobs.from_sample_response(response)

        assert result.tokens == []
        assert result.logprobs == []
        assert result.sequence_id == "seq-empty"
        assert result.prompt_cache_hit_tokens == 4

    def test_missing_sequence_raises(self):
        response = SampleResponse(sequences=[])
        with pytest.raises(ValueError, match="Expected a single sampled sequence, got 0"):
            TokensWithLogprobs.from_sample_response(response)

    def test_multiple_sequences_raises(self):
        seq = SampledSequence(
            stop_reason="stop",
            sequence_id="seq-0",
            _tokens_list=[1],
            _logprobs_list=[-0.1],
        )
        response = SampleResponse(sequences=[seq, seq])
        with pytest.raises(ValueError, match="Expected a single sampled sequence, got 2"):
            TokensWithLogprobs.from_sample_response(response)

    def test_missing_logprobs_raises(self):
        sequence = SampledSequence(
            stop_reason="stop",
            sequence_id="seq-no-lp",
            _tokens_list=[1, 2],
            _logprobs_list=None,
        )
        response = SampleResponse(sequences=[sequence])
        with pytest.raises(ValueError, match="logprobs"):
            TokensWithLogprobs.from_sample_response(response)

    def test_from_sample_response_flows_into_metrics_cost_and_provenance(self):
        turn1_resp = SampleResponse(
            sequences=[
                SampledSequence(
                    stop_reason="stop",
                    sequence_id="seq-turn-1",
                    _tokens_list=[10, 11],
                    _logprobs_list=[-0.1, -0.2],
                )
            ],
            prompt_cache_hit_tokens=0,
        )
        turn2_resp = SampleResponse(
            sequences=[
                SampledSequence(
                    stop_reason="stop",
                    sequence_id="seq-turn-2",
                    _tokens_list=[12, 13, 14],
                    _logprobs_list=[-0.3, -0.4, -0.5],
                )
            ],
            prompt_cache_hit_tokens=6,
        )
        transitions = [
            Transition(
                ob=tinker.ModelInput.from_ints([1, 2, 3, 4]),
                ac=TokensWithLogprobs.from_sample_response(turn1_resp),
                reward=0.0,
                episode_done=False,
            ),
            Transition(
                ob=tinker.ModelInput.from_ints([1, 2, 3, 4, 10, 11, 5, 6]),
                ac=TokensWithLogprobs.from_sample_response(turn2_resp),
                reward=1.0,
                episode_done=True,
            ),
        ]
        traj = Trajectory(transitions=transitions, final_ob=tinker.ModelInput.empty())
        group = TrajectoryGroup(trajectories_G=[traj], final_rewards_G=[0.0], metrics_G=[{}])

        traj_metrics = compute_trajectory_metrics([group], [[]])
        assert traj_metrics["env/all/total_ob_tokens"] == 12
        assert traj_metrics["env/all/total_cached_ob_tokens"] == 6
        assert traj_metrics["env/all/total_ac_tokens"] == 5

        usage = rollout_usage([group])
        assert usage == TokenUsage(sampled=5, prefill_cached=6, prefill_uncached=6)

        rates = TokenCostRates(
            prefill_usd_per_million=1.0,
            cached_prefill_usd_per_million=0.2,
            sample_usd_per_million=2.0,
            train_usd_per_million=3.0,
        )
        step_metrics = CostTracker(rates).record_step(usage)
        assert step_metrics["tokens/sampled"] == 5
        assert step_metrics["tokens/prefill_cached"] == 6
        assert step_metrics["tokens/prefill_uncached"] == 6
        assert step_metrics["cost/step_usd"] == pytest.approx((6 * 1.0 + 6 * 0.2 + 5 * 2.0) / 1e6)

        data_D, _ = assemble_training_data([group], [torch.tensor([1.0])])
        assert len(data_D) == 1
        datum = data_D[0]
        assert datum.model_input_spans == [
            PromptProvenanceSpan(sequence_id="seq-turn-1", offset=0, length=4),
            SampledProvenanceSpan(sequence_id="seq-turn-1", offset=0, length=2),
            PromptProvenanceSpan(sequence_id="seq-turn-2", offset=6, length=2),
            SampledProvenanceSpan(sequence_id="seq-turn-2", offset=0, length=2),
        ]
        assert datum.loss_fn_input_spans == [
            PromptProvenanceSpan(sequence_id="seq-turn-1", offset=1, length=3),
            SampledProvenanceSpan(sequence_id="seq-turn-1", offset=0, length=2),
            PromptProvenanceSpan(sequence_id="seq-turn-2", offset=6, length=2),
            SampledProvenanceSpan(sequence_id="seq-turn-2", offset=0, length=3),
        ]


class _ReplyClient:
    """Stub sampling client that returns one fixed reply."""

    def __init__(self, tokens: list[int], stop_reason: str) -> None:
        self.reply = _FakeSequence(
            tokens=tokens, logprobs=[0.0] * len(tokens), stop_reason=stop_reason
        )

    def sample(
        self, prompt: tinker.ModelInput, num_samples: int, sampling_params: tinker.SamplingParams
    ) -> AwaitableConcurrentFuture[_FakeSampleResult]:
        future: Future[_FakeSampleResult] = Future()
        future.set_result(_FakeSampleResult(sequences=[self.reply]))
        return AwaitableConcurrentFuture(future)


# A finished reply parses into its text part; a cut-off reply is the decoded tokens.
@pytest.mark.parametrize(
    ("stop_reason", "content"), [("stop", "[4"), ("length", "ok\n</think>\n\n[4")]
)
def test_message_completer_reads_a_reply_ended_by_its_own_stop(stop_reason: str, content: str):
    renderer = renderers.Qwen35()
    user: Message = {"role": "user", "content": "Your move?"}
    # The caller's stop ends the reply before the renderer's end token.
    tokenizer = renderer.tokenizer
    reply = [
        *tokenizer.encode_ordinary("ok\n"),
        tokenizer.encode_special("</think>"),
        *tokenizer.encode_ordinary("\n\n[4"),
    ]
    completer = TinkerMessageCompleter(
        cast(tinker.SamplingClient, _ReplyClient(reply, stop_reason)),
        renderer,
        max_tokens=8,
        stop_condition=["]"],
    )

    message = asyncio.run(completer([user]))

    assert get_text_content(message) == content

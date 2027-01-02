"""Tests for relay sessions and the pool that shares them between rollout groups."""

import asyncio
import sys
import types
from contextlib import AsyncExitStack
from dataclasses import replace
from typing import cast
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
import tinker
from aiohttp.test_utils import TestClient, TestServer
from tml_renderers import renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook.capture import capture
from tinker_cookbook.capture.proxy import app as app_mod
from tinker_cookbook.capture.proxy.app import ProxyDeps, make_app
from tinker_cookbook.messages import Message, ToolSpec
from tinker_cookbook.parsing import ParseTermination
from tinker_cookbook.recipes.harbor_rl import relay as harbor_relay
from tinker_cookbook.recipes.harbor_rl.hub import HARBOR_HUB_URL
from tinker_cookbook.recipes.harbor_rl.relay import (
    RelayError,
    RelayKey,
    RelayPool,
    RelaySession,
    relay_pool,
)
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.metric_util import compute_trajectory_metrics
from tinker_cookbook.rl.train import _check_provenance, rollout_usage, training_usage
from tinker_cookbook.rl.types import TrajectoryGroup
from tinker_cookbook.testing_utils import patch_fake_parsing
from tinker_cookbook.utils.cost_estimation import CostTracker, TokenCostRates, TokenUsage

PromptSpan = tinker.PromptProvenanceSpan
SampledSpan = tinker.SampledProvenanceSpan

HARBOR_URL = "http://127.0.0.1:8390"


def _key(
    sampling_client: tinker.SamplingClient,
    max_tokens: int = 8,
    temperature: float = 1.0,
    harbor_server_url: str = HARBOR_URL,
) -> RelayKey:
    return RelayKey(
        sampling_client=sampling_client,
        max_tokens=max_tokens,
        temperature=temperature,
        harbor_server_url=harbor_server_url,
        model_name="Qwen/Qwen3.5-4B",
        renderer=renderers.Qwen35(),
    )


def _finish_group(session: RelaySession, rollouts: list[Mock]) -> TrajectoryGroup:
    finished = [session.finish_rollout(rollout) for rollout in rollouts]
    return TrajectoryGroup(
        [trajectory for trajectory, _ in finished],
        final_rewards_G=[reward for _, reward in finished],
        metrics_G=[{} for _ in finished],
    )


@pytest.mark.asyncio
async def test_out_of_order_rewards_reach_their_sampled_tokens() -> None:
    sampler = Mock(sample=AsyncMock())
    session = RelaySession(_key(sampler, max_tokens=8))
    success = Mock(id=uuid4(), rewards={"reward": 1}, error_type=None)
    failure = Mock(id=uuid4(), rewards={"reward": 0}, error_type="NonZeroAgentExitCodeError")

    for rollout, token in [(success, 101), (failure, 202)]:
        sampler.sample.return_value = tinker.SampleResponse(
            sequences=[
                tinker.SampledSequence(
                    sequence_id=str(token),
                    stop_reason="stop",
                    _tokens_list=[token],
                    _logprobs_list=[-0.5],
                )
            ]
        )
        with capture(rollout_id=str(rollout.id)):
            await session.sample(tinker.ModelInput.from_ints([1]), 1, tinker.SamplingParams())

    group = _finish_group(session, [failure, success])
    assert group.final_rewards_G == group.get_total_rewards() == [0.0, 1.0]
    assert all(t.reward == 0 for trajectory in group.trajectories_G for t in trajectory.transitions)
    (advantages,) = compute_advantages([group])
    assert [
        (trajectory.transitions[-1].ac.tokens, advantage)
        for trajectory, advantage in zip(group.trajectories_G, advantages.tolist(), strict=True)
    ] == [([202], -0.5), ([101], 0.5)]


@pytest.mark.parametrize(
    ("error_type", "reward", "turn_count"),
    [("SandboxStartupError", None, 0), (None, None, 1), (None, 0, 0)],
)
def test_incomplete_rollout_reports_available_evidence(
    error_type: str | None, reward: int | None, turn_count: int
) -> None:
    session = RelaySession(_key(Mock()))
    rollout = Mock(id=uuid4(), error_type=error_type, rewards={"reward": reward})
    session.turns[str(rollout.id)] = [Mock() for _ in range(turn_count)]
    with pytest.raises(ValueError) as exc:
        session.finish_rollout(rollout)
    assert str(exc.value) == (
        f"Incomplete Harbor rollout {rollout.id}: error_type={error_type}, "
        f"reward_present={reward is not None}, captured_turns={turn_count}"
    )


def _sample_response(
    tokens: list[int],
    sequence_id: str,
    logprobs: list[float] | None = None,
    prompt_cache_hit_tokens: int = 0,
) -> tinker.SampleResponse:
    return tinker.SampleResponse(
        sequences=[
            tinker.SampledSequence(
                sequence_id=sequence_id,
                stop_reason="stop",
                _tokens_list=tokens,
                _logprobs_list=logprobs if logprobs is not None else [-0.5] * len(tokens),
            )
        ],
        prompt_cache_hit_tokens=prompt_cache_hit_tokens,
    )


@pytest.mark.asyncio
async def test_relay_session_assembles_stable_reinforce_provenance_single_and_multi_turn() -> None:
    sampler = Mock(sample=AsyncMock())
    session = RelaySession(_key(sampler, max_tokens=8))

    single = Mock(id=uuid4(), rewards={"reward": 1}, error_type=None)
    merged = Mock(id=uuid4(), rewards={"reward": 1}, error_type=None)
    split = Mock(id=uuid4(), rewards={"reward": 0}, error_type=None)

    calls = [
        # Single-turn rollout.
        (single, [1, 2, 3], [4, 5], "seq-single"),
        # Prefix-extending two-turn rollout (merges into one Datum).
        (merged, [10, 11, 12], [13, 14], "seq-m1"),
        (merged, [10, 11, 12, 13, 14, 15, 16], [17, 18], "seq-m2"),
        # Non-prefix two-turn rollout (splits into two Datums).
        (split, [20, 21], [22], "seq-s1"),
        (split, [20, 99, 23], [24, 25], "seq-s2"),
    ]
    for rollout, prompt_tokens, action_tokens, seq_id in calls:
        sampler.sample.return_value = _sample_response(action_tokens, seq_id)
        with capture(rollout_id=str(rollout.id)):
            await session.sample(
                tinker.ModelInput.from_ints(prompt_tokens), 1, tinker.SamplingParams()
            )

    group = _finish_group(session, [single, merged, split])
    assert group.final_rewards_G == [1.0, 1.0, 0.0]
    advantages = compute_advantages([group])
    data_D, metadata_D = assemble_training_data([group], advantages)

    _check_provenance(data_D, "stable_reinforce")
    assert [m["traj_idx"] for m in metadata_D] == [0, 1, 2, 2]

    single_datum, merged_datum, split_turn1, split_turn2 = data_D
    assert single_datum.model_input_spans == [
        PromptSpan(sequence_id="seq-single", offset=0, length=3),
        SampledSpan(sequence_id="seq-single", offset=0, length=1),
    ]
    assert single_datum.loss_fn_input_spans == [
        PromptSpan(sequence_id="seq-single", offset=1, length=2),
        SampledSpan(sequence_id="seq-single", offset=0, length=2),
    ]

    assert merged_datum.model_input_spans == [
        PromptSpan(sequence_id="seq-m1", offset=0, length=3),
        SampledSpan(sequence_id="seq-m1", offset=0, length=2),
        PromptSpan(sequence_id="seq-m2", offset=5, length=2),
        SampledSpan(sequence_id="seq-m2", offset=0, length=1),
    ]
    assert merged_datum.loss_fn_input_spans == [
        PromptSpan(sequence_id="seq-m1", offset=1, length=2),
        SampledSpan(sequence_id="seq-m1", offset=0, length=2),
        PromptSpan(sequence_id="seq-m2", offset=5, length=2),
        SampledSpan(sequence_id="seq-m2", offset=0, length=2),
    ]

    assert split_turn1.model_input_spans == [
        PromptSpan(sequence_id="seq-s1", offset=0, length=2),
    ]
    assert split_turn1.loss_fn_input_spans == [
        PromptSpan(sequence_id="seq-s1", offset=1, length=1),
        SampledSpan(sequence_id="seq-s1", offset=0, length=1),
    ]
    assert split_turn2.model_input_spans == [
        PromptSpan(sequence_id="seq-s2", offset=0, length=3),
        SampledSpan(sequence_id="seq-s2", offset=0, length=1),
    ]
    assert split_turn2.loss_fn_input_spans == [
        PromptSpan(sequence_id="seq-s2", offset=1, length=2),
        SampledSpan(sequence_id="seq-s2", offset=0, length=2),
    ]


class _ByteRenderer:
    """Minimal byte-level renderer for offline capture-proxy round-trip tests."""

    _ROLE_TAG = {"system": 1, "user": 2, "assistant": 3, "tool": 4}
    _TURN_END = 10

    def stop(self) -> list[int]:
        return [self._TURN_END]

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        raise NotImplementedError

    def build_generation_prompt(self, messages: list[Message]) -> tinker.ModelInput:
        tokens: list[int] = []
        for message in messages:
            tokens.append(self._ROLE_TAG[message["role"]])
            tokens.extend(ord(ch) for ch in str(message["content"]))
            tokens.append(self._TURN_END)
        tokens.append(self._ROLE_TAG["assistant"])
        return tinker.ModelInput.from_ints(tokens)

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        clean = bool(response) and response[-1] == self._TURN_END
        body = response[:-1] if clean else response
        text = "".join(chr(tok) for tok in body)
        return (
            Message(role="assistant", content=text),
            ParseTermination.STOP_SEQUENCE if clean else ParseTermination.MALFORMED,
        )


@pytest.mark.asyncio
async def test_capture_proxy_to_relay_session_multi_turn_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fake is its own parser, as in capture/proxy/proxy_test.py.
    monkeypatch.setattr(
        app_mod,
        "_render_prompt",
        lambda renderer, messages: (renderer.build_generation_prompt(messages), renderer),
    )
    patch_fake_parsing(monkeypatch, app_mod)
    responses = iter(
        [
            _sample_response([ord("o"), ord("k"), 10], "seq-a1", [-0.1, -0.2, -0.3]),
            _sample_response(
                [ord("y"), ord("e"), ord("s"), 10], "seq-a2", [-0.1, -0.2, -0.3, -0.4]
            ),
            _sample_response([ord("a"), ord("b"), 10], "seq-b1", [-0.2, -0.3, -0.4]),
            _sample_response([ord("c"), 10], "seq-b2", [-0.5, -0.6]),
        ]
    )
    recorded_params: list[tinker.SamplingParams] = []

    async def fake_sample(
        prompt: tinker.ModelInput, num_samples: int, sampling_params: tinker.SamplingParams
    ) -> tinker.SampleResponse:
        del prompt, num_samples
        recorded_params.append(sampling_params)
        return next(responses)

    sampler = Mock(sample=AsyncMock(side_effect=fake_sample))
    session = RelaySession(_key(sampler, max_tokens=16, temperature=0.7))
    app = make_app(ProxyDeps(cast(Renderer, _ByteRenderer()), session, "test-model"))

    rollout_prefix = Mock(id=uuid4(), rewards={"reward": 1}, error_type=None)
    rollout_rerendered = Mock(id=uuid4(), rewards={"reward": 0}, error_type=None)

    async with TestClient(TestServer(app)) as client:
        # Rollout A (Anthropic API): Turn 2 echoes exact Turn 1 text -> prefix-extending.
        r1 = await client.post(
            f"/r/rollout_id/{rollout_prefix.id}/request_id/req-a1/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 128,
                "temperature": 0.1,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r1.status == 200
        body1 = await r1.json()
        assert body1["content"] == [{"type": "text", "text": "ok"}]

        r2 = await client.post(
            f"/r/rollout_id/{rollout_prefix.id}/request_id/req-a2/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 8,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "go"},
                ],
            },
        )
        assert r2.status == 200

        # Rollout B (OpenAI API): Turn 2 alters Turn 1's assistant text -> non-prefix split.
        r3 = await client.post(
            f"/r/rollout_id/{rollout_rerendered.id}/request_id/req-b1/v1/chat/completions",
            json={
                "model": "test-model",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "q1"}],
            },
        )
        assert r3.status == 200
        r4 = await client.post(
            f"/r/rollout_id/{rollout_rerendered.id}/request_id/req-b2/v1/chat/completions",
            json={
                "model": "test-model",
                "max_tokens": 12,
                "messages": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "ab!"},
                    {"role": "user", "content": "q2"},
                ],
            },
        )
        assert r4.status == 200

    # RelaySession caps max_tokens to the key's max_tokens and applies its temperature.
    assert [p.max_tokens for p in recorded_params] == [16, 8, 16, 12]
    assert [p.temperature for p in recorded_params] == [0.7, 0.7, 0.7, 0.7]

    group = _finish_group(session, [rollout_prefix, rollout_rerendered])
    advantages = compute_advantages([group])
    data_D, metadata_D = assemble_training_data([group], advantages)

    _check_provenance(data_D, "stable_reinforce")
    assert [m["traj_idx"] for m in metadata_D] == [0, 1, 1]

    merged_datum, split_turn1, split_turn2 = data_D
    # Rollout A Turn 1: prompt [2, ord('h'), ord('i'), 10, 3] (len 5), action [ord('o'), ord('k'), 10] (len 3)
    # Rollout A Turn 2: delta prompt [2, ord('g'), ord('o'), 10, 3] (len 5 at offset 8), action (len 4)
    assert merged_datum.loss_fn_input_spans == [
        PromptSpan(sequence_id="seq-a1", offset=1, length=4),
        SampledSpan(sequence_id="seq-a1", offset=0, length=3),
        PromptSpan(sequence_id="seq-a2", offset=8, length=5),
        SampledSpan(sequence_id="seq-a2", offset=0, length=4),
    ]
    assert split_turn1.loss_fn_input_spans == [
        PromptSpan(sequence_id="seq-b1", offset=1, length=4),
        SampledSpan(sequence_id="seq-b1", offset=0, length=3),
    ]
    assert split_turn2.loss_fn_input_spans == [
        PromptSpan(sequence_id="seq-b2", offset=1, length=13),
        SampledSpan(sequence_id="seq-b2", offset=0, length=2),
    ]


@pytest.mark.asyncio
async def test_relay_session_forwards_prompt_cache_hits_to_cost_estimation() -> None:
    sampler = Mock(sample=AsyncMock())
    session = RelaySession(_key(sampler, max_tokens=16))

    r_good = Mock(id=uuid4(), rewards={"reward": 1}, error_type=None)
    r_bad = Mock(id=uuid4(), rewards={"reward": 0}, error_type=None)

    # Turn 1: 10 prompt tokens (0 cached), 2 sampled tokens.
    # Turn 2 (prefix-extending): 15 prompt tokens (12 cached), 3 sampled tokens.
    # Second rollout: 8 prompt tokens (4 cached), 2 sampled tokens.
    calls = [
        (r_good, list(range(10)), [100, 101], "seq-g1", 0),
        (r_good, list(range(10)) + [100, 101, 20, 21, 22], [102, 103, 104], "seq-g2", 12),
        (r_bad, list(range(8)), [200, 201], "seq-b1", 4),
    ]
    for rollout, prompt_tokens, action_tokens, seq_id, cache_hits in calls:
        sampler.sample.return_value = _sample_response(
            action_tokens, seq_id, prompt_cache_hit_tokens=cache_hits
        )
        with capture(rollout_id=str(rollout.id)):
            await session.sample(
                tinker.ModelInput.from_ints(prompt_tokens), 1, tinker.SamplingParams()
            )

    group = _finish_group(session, [r_good, r_bad])
    good, bad = group.trajectories_G
    assert [t.ac.prompt_cache_hit_tokens for t in good.transitions] == [0, 12]
    assert [t.ac.prompt_cache_hit_tokens for t in bad.transitions] == [4]

    traj_metrics = compute_trajectory_metrics([group], [["harbor"]])
    assert traj_metrics["env/all/total_ob_tokens"] == 33
    assert traj_metrics["env/all/total_cached_ob_tokens"] == 16
    assert traj_metrics["env/all/total_ac_tokens"] == 7

    usage = rollout_usage([group])
    assert usage == TokenUsage(sampled=7, prefill_cached=16, prefill_uncached=17)

    data_D, _ = assemble_training_data([group], compute_advantages([group]))
    train_u = training_usage(data_D)
    # r_good merges to 18 tokens -> model_input len 17; r_bad is 10 tokens -> model_input len 9.
    assert train_u == TokenUsage(trained=26)

    rates = TokenCostRates(
        prefill_usd_per_million=1.0,
        cached_prefill_usd_per_million=0.2,
        sample_usd_per_million=2.0,
        train_usd_per_million=3.0,
    )
    tracker = CostTracker(rates)
    cost_metrics = tracker.record_step(usage + train_u)
    expected_usd = (17 * 1.0 + 16 * 0.2 + 7 * 2.0 + 26 * 3.0) / 1_000_000
    assert cost_metrics["tokens/prefill_cached"] == 16
    assert cost_metrics["tokens/prefill_uncached"] == 17
    assert cost_metrics["tokens/sampled"] == 7
    assert cost_metrics["tokens/trained"] == 26
    assert cost_metrics["cost/step_usd"] == pytest.approx(expected_usd)
    assert cost_metrics["cost/cumulative_usd"] == pytest.approx(expected_usd)


@pytest.mark.asyncio
async def test_sample_outside_a_rollout_scope_reports_the_missing_rollout_id() -> None:
    sampler = Mock(sample=AsyncMock())
    session = RelaySession(_key(sampler, max_tokens=8))

    with pytest.raises(ValueError, match="Inference request is missing its Harbor rollout ID"):
        await session.sample(tinker.ModelInput.from_ints([1]), 1, tinker.SamplingParams())

    sampler.sample.assert_not_awaited()
    assert session.turns == {}


class _FakeConnector:
    """A relay connection that stays up from the moment it is accepted until a test fails it."""

    def __init__(self, relay: "_FakeRelay", relay_url: str, proxy_url: str) -> None:
        self.relay = relay
        self.relay_url = relay_url
        self.proxy_url = proxy_url
        self.ready = asyncio.Event()
        self.failure: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.running = False

    async def run(self) -> None:
        self.running = True
        try:
            self.relay.connecting.set()
            if self.relay.connect_error is not None:
                raise self.relay.connect_error
            await self.relay.accepting.wait()
            self.ready.set()
            await self.failure
        finally:
            self.running = False

    def fail(self, error: Exception) -> None:
        self.failure.set_exception(error)


class _FakeRelay:
    """Stands in for a Harbor server's relay, recording the sessions that connect to it."""

    def __init__(self) -> None:
        self.sessions: dict[str, RelaySession] = {}
        self.connectors: dict[str, _FakeConnector] = {}
        self.connecting = asyncio.Event()
        self.accepting = asyncio.Event()
        self.accepting.set()
        self.connect_error: Exception | None = None

    def connect(
        self,
        relay_url: str,
        proxy_url: str,
        *,
        session_id: str,
        api_key: str | None,
        api_version: str,
    ) -> _FakeConnector:
        del api_key, api_version
        connector = self.connectors[session_id] = _FakeConnector(self, relay_url, proxy_url)
        return connector


def _stub_harbor_install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a session build its proxy without the harbor package."""
    constants = types.ModuleType("harbor.constants")
    monkeypatch.setattr(constants, "HARBOR_API_VERSION", "2099-01-01", raising=False)
    monkeypatch.setitem(sys.modules, "harbor.constants", constants)


def _install_fake_relay(monkeypatch: pytest.MonkeyPatch) -> _FakeRelay:
    """Connect every relay session to a fake relay instead of a Harbor server."""
    relay = _FakeRelay()
    _stub_harbor_install(monkeypatch)
    # Replaces the whole module because the real one needs the harbor extra to import.
    connector_module = types.ModuleType("tinker_cookbook.recipes.harbor_rl.connector")
    monkeypatch.setattr(connector_module, "Connector", relay.connect, raising=False)
    monkeypatch.setitem(sys.modules, connector_module.__name__, connector_module)
    start = RelaySession.start

    async def recorded_start(session: RelaySession) -> None:
        relay.sessions[session.session_id] = session
        await start(session)

    monkeypatch.setattr(RelaySession, "start", recorded_start)
    return relay


@pytest.fixture
def fake_relay(monkeypatch: pytest.MonkeyPatch) -> _FakeRelay:
    return _install_fake_relay(monkeypatch)


async def _accepts_connections(proxy_url: str) -> bool:
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", urlsplit(proxy_url).port)
    except ConnectionRefusedError:
        return False
    writer.close()
    await writer.wait_closed()
    return True


async def _hold(pool: RelayPool, key: RelayKey, release: asyncio.Event) -> RelaySession:
    """Use the pool's session for ``key`` the way a rollout group does, until released."""
    async with pool.acquire(key) as session:
        await release.wait()
        return session


@pytest.mark.asyncio
async def test_session_serves_from_start_to_close_and_close_is_idempotent(
    fake_relay: _FakeRelay,
) -> None:
    session = RelaySession(_key(Mock()))
    await session.close()

    await session.start()
    connector = fake_relay.connectors[session.session_id]
    assert connector.relay_url == HARBOR_URL
    assert connector.running
    assert await _accepts_connections(connector.proxy_url)
    await session.wait(0.01)
    assert not session.disconnected

    await session.close()
    await session.close()
    assert not connector.running
    assert not await _accepts_connections(connector.proxy_url)


@pytest.mark.asyncio
async def test_concurrent_groups_share_a_session_that_closes_when_the_last_one_leaves(
    fake_relay: _FakeRelay,
) -> None:
    pool, key = RelayPool(), _key(Mock())

    async with AsyncExitStack() as first_group, AsyncExitStack() as second_group:
        session = await first_group.enter_async_context(pool.acquire(key))
        assert await second_group.enter_async_context(pool.acquire(key)) is session
        (connector,) = fake_relay.connectors.values()

        await first_group.aclose()
        assert connector.running
        assert await _accepts_connections(connector.proxy_url)

        await second_group.aclose()
        assert not connector.running
        assert not await _accepts_connections(connector.proxy_url)

    async with pool.acquire(key) as later_session:
        assert later_session is not session
        assert fake_relay.connectors[later_session.session_id].running


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"sampling_client": Mock()},
        {"max_tokens": 16},
        {"temperature": 0.5},
        {"harbor_server_url": "http://127.0.0.1:8391"},
        {"model_name": "Qwen/Qwen3.5-27B"},
        {"renderer": renderers.Qwen35.disable_thinking()},
    ],
    ids=lambda change: next(iter(change)),
)
async def test_groups_whose_keys_differ_in_any_field_get_separate_sessions(
    fake_relay: _FakeRelay, change: dict[str, object]
) -> None:
    pool, key = RelayPool(), _key(Mock())
    other_key = replace(key, **change)

    async with pool.acquire(key) as session, pool.acquire(other_key) as other_session:
        assert other_session is not session
        assert (session.key, other_session.key) == (key, other_key)
        connector = fake_relay.connectors[session.session_id]
        other_connector = fake_relay.connectors[other_session.session_id]
        assert connector.running and other_connector.running
        assert other_connector.relay_url == other_key.harbor_server_url


@pytest.mark.asyncio
async def test_connector_failure_during_startup_fails_every_waiting_group(
    fake_relay: _FakeRelay,
) -> None:
    rejected = ValueError("server rejected WebSocket connection: HTTP 401")
    fake_relay.connect_error = rejected
    pool, key, release = RelayPool(), _key(Mock()), asyncio.Event()

    errors = await asyncio.gather(
        _hold(pool, key, release), _hold(pool, key, release), return_exceptions=True
    )

    for error in errors:
        assert isinstance(error, RelayError)
        assert str(error) == (
            f"Harbor relay connector for {HARBOR_URL} failed to connect: {rejected!r}"
        )
        assert error.__cause__ is rejected
    (connector,) = fake_relay.connectors.values()
    assert not await _accepts_connections(connector.proxy_url)

    fake_relay.connect_error = None
    release.set()
    session = await _hold(pool, key, release)
    assert fake_relay.connectors[session.session_id] is not connector


@pytest.mark.asyncio
async def test_group_retrying_after_a_failed_startup_does_not_rejoin_the_failed_session(
    monkeypatch: pytest.MonkeyPatch, fake_relay: _FakeRelay
) -> None:
    monkeypatch.setattr(harbor_relay, "CONNECT_TIMEOUT", 0.01)
    fake_relay.accepting.clear()
    pool, key = RelayPool(), _key(Mock())

    async def group() -> RelaySession:
        with pytest.raises(RelayError):
            async with pool.acquire(key):
                pass
        fake_relay.accepting.set()
        async with pool.acquire(key) as session:
            return session

    # Whichever group sees the failure first retries while the other still holds the
    # failed session.
    sessions = await asyncio.gather(group(), group())

    (failed_session_id, *_) = fake_relay.sessions
    assert failed_session_id not in {session.session_id for session in sessions}


@pytest.mark.asyncio
async def test_startup_times_out_when_the_relay_never_accepts_the_connection(
    monkeypatch: pytest.MonkeyPatch, fake_relay: _FakeRelay
) -> None:
    monkeypatch.setattr(harbor_relay, "CONNECT_TIMEOUT", 0.01)
    fake_relay.accepting.clear()

    with pytest.raises(RelayError) as exc:
        async with RelayPool().acquire(_key(Mock())):
            pass

    assert str(exc.value) == (
        f"Harbor relay connector for {HARBOR_URL} did not connect within 0.01s"
    )
    (connector,) = fake_relay.connectors.values()
    assert not connector.running
    assert not await _accepts_connections(connector.proxy_url)


@pytest.mark.asyncio
async def test_unreachable_harbor_server_fails_startup_with_its_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("websockets")
    _stub_harbor_install(monkeypatch)
    monkeypatch.setattr(harbor_relay, "CONNECT_TIMEOUT", 0.2)
    # Nothing listens on port 1, so every connection attempt is refused.
    unreachable_url = "http://127.0.0.1:1"

    with pytest.raises(RelayError) as exc:
        async with RelayPool().acquire(_key(Mock(), harbor_server_url=unreachable_url)):
            pass

    assert str(exc.value) == (
        f"Harbor relay connector for {unreachable_url} did not connect within 0.2s"
    )


@pytest.mark.asyncio
async def test_cancelling_a_group_during_startup_leaves_it_running_for_the_other_group(
    fake_relay: _FakeRelay,
) -> None:
    fake_relay.accepting.clear()
    pool, key, release = RelayPool(), _key(Mock()), asyncio.Event()
    cancelled_group = asyncio.create_task(_hold(pool, key, release))
    waiting_group = asyncio.create_task(_hold(pool, key, release))
    await fake_relay.connecting.wait()

    cancelled_group.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_group
    fake_relay.accepting.set()
    release.set()
    session = await waiting_group

    (connector,) = fake_relay.connectors.values()
    assert fake_relay.connectors[session.session_id] is connector
    assert connector.ready.is_set()
    assert not connector.running


@pytest.mark.asyncio
async def test_cancelling_the_only_group_during_startup_closes_the_session(
    fake_relay: _FakeRelay,
) -> None:
    fake_relay.accepting.clear()
    group = asyncio.create_task(_hold(RelayPool(), _key(Mock()), asyncio.Event()))
    await fake_relay.connecting.wait()
    (connector,) = fake_relay.connectors.values()
    assert connector.running

    group.cancel()
    async with asyncio.timeout(5):
        with pytest.raises(asyncio.CancelledError):
            await group

    assert not connector.running
    assert not await _accepts_connections(connector.proxy_url)


@pytest.mark.asyncio
async def test_stopped_connector_wakes_waiting_jobs_and_the_next_group_gets_a_new_session(
    fake_relay: _FakeRelay,
) -> None:
    pool, key = RelayPool(), _key(Mock())
    protocol_error = ValueError("Relay closed the connection due to a protocol error.")

    async with pool.acquire(key) as session:
        connector = fake_relay.connectors[session.session_id]
        polling_job = asyncio.create_task(session.wait(60))
        connector.fail(protocol_error)

        async with asyncio.timeout(5):
            with pytest.raises(RelayError) as exc:
                await polling_job
            assert str(exc.value) == (
                f"Harbor relay connector for {HARBOR_URL} stopped while jobs were running: "
                f"{protocol_error!r}"
            )
            assert exc.value.__cause__ is protocol_error
            with pytest.raises(RelayError, match="stopped while jobs were running"):
                await session.wait(60)

        # The stopped session is still in use here, and the next group must not join it.
        async with pool.acquire(key) as new_session:
            assert new_session is not session
            assert fake_relay.connectors[new_session.session_id].running
            await new_session.wait(0.01)
        assert await _accepts_connections(connector.proxy_url)

    assert not await _accepts_connections(connector.proxy_url)


def test_each_event_loop_gets_its_own_lazily_created_pool() -> None:
    async def pools() -> tuple[RelayPool, RelayPool]:
        return relay_pool(), relay_pool()

    pool, same_pool = asyncio.run(pools())
    other_loop_pool, _ = asyncio.run(pools())

    assert same_pool is pool
    assert other_loop_pool is not pool


@pytest.mark.asyncio
async def test_relay_connection_sends_the_installed_harbor_api_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("websockets")
    from websockets.asyncio.server import ServerConnection, serve

    _stub_harbor_install(monkeypatch)
    api_versions: list[str | None] = []

    async def relay(connection: ServerConnection) -> None:
        assert connection.request is not None
        api_versions.append(connection.request.headers.get("Harbor-API-Version"))
        await connection.wait_closed()

    async with serve(relay, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        session = RelaySession(_key(Mock(), harbor_server_url=f"http://127.0.0.1:{port}"))
        await session.start()
        await session.close()

    assert api_versions == ["2099-01-01"]


@pytest.mark.asyncio
async def test_hub_session_connects_to_the_address_harbor_hub_registers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("websockets")
    from websockets.asyncio.server import ServerConnection, serve

    _stub_harbor_install(monkeypatch)
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    handshakes: list[tuple[str, str | None, str | None]] = []
    registered: list[tuple[str, str]] = []

    async def relay(connection: ServerConnection) -> None:
        assert connection.request is not None
        headers = connection.request.headers
        handshakes.append(
            (
                connection.request.path,
                headers.get("Authorization"),
                headers.get("Harbor-API-Version"),
            )
        )
        await connection.wait_closed()

    async with serve(relay, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]

        class _FakeHarborHub:
            def __init__(self, base_url: str) -> None:
                self.base_url = base_url
                self.sessions = self

            async def __aenter__(self) -> "_FakeHarborHub":
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def create(self, session_id: str) -> types.SimpleNamespace:
                registered.append((self.base_url, session_id))
                return types.SimpleNamespace(relay_url=f"http://127.0.0.1:{port}/s/abc")

        monkeypatch.setattr(harbor_relay, "HarborHub", _FakeHarborHub)
        key = replace(_key(Mock(), harbor_server_url=HARBOR_HUB_URL), harbor_hub=True)
        session = RelaySession(key)
        await session.start()
        await session.close()

    assert registered == [(HARBOR_HUB_URL, session.session_id)]
    assert handshakes == [
        (f"/s/abc/connect?session_id={session.session_id}", "Bearer sk-harbor-test", None)
    ]

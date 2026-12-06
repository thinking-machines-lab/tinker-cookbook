import asyncio
import pickle
import sys
import types
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import chz
import pytest
import tinker
from aiohttp.test_utils import TestClient, TestServer

from tinker_cookbook.capture import capture
from tinker_cookbook.capture.proxy.app import ProxyDeps, make_app
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.recipes.harbor_rl import train as harbor_train
from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    HarborDatasetBuilder,
    HarborTask,
    default_sandbox_factory,
)
from tinker_cookbook.recipes.harbor_rl.train import (
    CLIConfig,
    HarborRelayDatasetBuilder,
    HarborRelayGroupBuilder,
    RelaySession,
    _relay_sessions,
    cli_main,
)
from tinker_cookbook.renderers import Message, ParseTermination, ToolSpec
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.metric_util import compute_trajectory_metrics
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.rl.train import Config, _check_provenance, rollout_usage, training_usage
from tinker_cookbook.rl.types import TrajectoryGroup
from tinker_cookbook.utils.cost_estimation import CostTracker, TokenCostRates, TokenUsage

PromptSpan = tinker.PromptProvenanceSpan
SampledSpan = tinker.SampledProvenanceSpan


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
    session = RelaySession(TinkerTokenCompleter(sampler, max_tokens=8))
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
    session = RelaySession(Mock())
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
async def test_cli_main_async_config_enables_stable_reinforce_and_inflight_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured_configs: list[Config] = []

    async def fake_main(config: Config) -> None:
        captured_configs.append(config)

    monkeypatch.setattr(harbor_train, "main", fake_main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)

    await cli_main(
        CLIConfig(
            model_name="Qwen/Qwen3.5-4B",
            renderer_name="qwen3_5",
            harbor_server_url="http://127.0.0.1:8390",
            group_size=2,
            groups_per_batch=2,
            sampling_steps_ahead=1,
            max_steps=2,
            eval_every=0,
            save_every=0,
            log_path=str(tmp_path / "async_run"),
            behavior_if_log_dir_exists="delete",
        ),
        tasks=[task],
    )
    await cli_main(
        CLIConfig(
            model_name="Qwen/Qwen3.5-4B",
            renderer_name="qwen3_5",
            harbor_server_url="http://127.0.0.1:8390",
            group_size=2,
            groups_per_batch=2,
            eval_every=0,
            save_every=0,
            log_path=str(tmp_path / "sync_run"),
            behavior_if_log_dir_exists="delete",
        ),
        tasks=[task],
    )

    async_cfg, sync_cfg = captured_configs
    assert async_cfg.async_config is not None
    assert async_cfg.async_config.sampling_steps_ahead == 1
    assert async_cfg.async_config.groups_per_batch == 2
    assert async_cfg.training_loss_fn() == "stable_reinforce"
    assert async_cfg.records_stability_info() is True
    assert async_cfg.sampling_client_kind() == "inflight"
    assert isinstance(async_cfg.dataset_builder, HarborRelayDatasetBuilder)
    train_dataset, eval_dataset = await async_cfg.dataset_builder()
    assert eval_dataset is not None
    (group_builder,) = train_dataset.get_batch(0)
    (eval_group_builder,) = eval_dataset.get_batch(0)
    assert group_builder == HarborRelayGroupBuilder(
        task=task,
        model_name="Qwen/Qwen3.5-4B",
        renderer_name="qwen3_5",
        max_turns=10,
        group_size=2,
        harbor_server_url="http://127.0.0.1:8390",
    )
    assert isinstance(eval_group_builder, HarborRelayGroupBuilder)
    assert eval_group_builder.group_size == 1
    # Rollout loops are pickled for cross-process rollout dispatch.
    assert pickle.loads(pickle.dumps(group_builder)) == group_builder

    assert sync_cfg.async_config is None
    assert sync_cfg.training_loss_fn() == "importance_sampling"
    assert sync_cfg.records_stability_info() is False
    assert sync_cfg.sampling_client_kind() == "snapshot"


@pytest.mark.asyncio
async def test_relay_session_assembles_stable_reinforce_provenance_single_and_multi_turn() -> None:
    sampler = Mock(sample=AsyncMock())
    session = RelaySession(TinkerTokenCompleter(sampler, max_tokens=8))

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

    def get_stop_sequences(self) -> list[int]:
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
async def test_capture_proxy_to_relay_session_multi_turn_round_trip() -> None:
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
    session = RelaySession(TinkerTokenCompleter(sampler, max_tokens=16, temperature=0.7))
    app = make_app(ProxyDeps(_ByteRenderer(), session, "test-model"))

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

    # RelaySession caps max_tokens to policy.max_tokens and applies policy.temperature.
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
async def test_harbor_relay_group_builder_async_session_sharing_concurrency_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    served_sessions: list[RelaySession] = []

    async def fake_serve_session(session: RelaySession, group: HarborRelayGroupBuilder) -> None:
        del group
        served_sessions.append(session)
        session.ready.set()
        await session.finished.wait()

    monkeypatch.setattr(harbor_train, "_serve_session", fake_serve_session)

    job2_submitted = asyncio.Event()
    release_job2 = asyncio.Event()
    job3_started = asyncio.Event()
    job4_submitted = asyncio.Event()
    cancelled_jobs: list[str] = []
    submitted: list[tuple[str, str]] = []
    jobs: dict[str, dict[str, Any]] = {}

    class _FakeJobs:
        async def submit(
            self, payload: dict[str, Any], *, relay_inference: bool = False, session_id: str
        ) -> types.SimpleNamespace:
            assert relay_inference is True
            job_id = f"job-{len(submitted) + 1}"
            submitted.append((job_id, session_id))
            rollout_ids = [str(uuid4()) for _ in range(int(payload["n_attempts"]))]
            jobs[job_id] = {
                "state": "running",
                "session_id": session_id,
                "rollout_ids": rollout_ids,
            }
            if job_id == "job-2":
                job2_submitted.set()
            if job_id == "job-3":
                job3_started.set()
            if job_id == "job-4":
                job4_submitted.set()
            return types.SimpleNamespace(job_id=job_id)

        async def get(self, job_id: str) -> types.SimpleNamespace:
            job = jobs[job_id]
            if job_id == "job-2" and not release_job2.is_set():
                return types.SimpleNamespace(state="running")
            if job_id == "job-4":
                return types.SimpleNamespace(state="running")
            session = next(s for s in served_sessions if s.session_id == job["session_id"])
            for idx, rid in enumerate(job["rollout_ids"]):
                if not session.turns[rid]:
                    with capture(rollout_id=rid):
                        await session.sample(
                            tinker.ModelInput.from_ints([1, idx + 2]), 1, tinker.SamplingParams()
                        )
            job["state"] = "finished"
            return types.SimpleNamespace(state="finished")

        async def cancel(self, job_id: str) -> None:
            cancelled_jobs.append(job_id)
            jobs[job_id]["state"] = "cancelled"

    class _FakeRollouts:
        async def list(self, *, job_ids: list[str], page_token: str = "") -> types.SimpleNamespace:
            del page_token
            job = jobs[job_ids[0]]
            items = [
                Mock(id=rid, rewards={"reward": float(i)}, error_type=None)
                for i, rid in enumerate(job["rollout_ids"])
            ]
            return types.SimpleNamespace(items=items, next_page_token="")

    class _FakeAsyncHarbor:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url
            self.jobs = _FakeJobs()
            self.rollouts = _FakeRollouts()

        async def __aenter__(self) -> "_FakeAsyncHarbor":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    fake_harbor_mod = types.ModuleType("harbor")
    monkeypatch.setattr(fake_harbor_mod, "AsyncHarbor", _FakeAsyncHarbor, raising=False)
    monkeypatch.setitem(sys.modules, "harbor", fake_harbor_mod)
    orig_sleep = asyncio.sleep

    async def _fast_sleep(_delay: float) -> None:
        await orig_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

    def _make_sampler(prefix: str) -> Mock:
        counter = 0

        async def _sample(
            prompt: tinker.ModelInput, num_samples: int, params: tinker.SamplingParams
        ) -> tinker.SampleResponse:
            nonlocal counter
            del prompt, num_samples, params
            counter += 1
            return _sample_response([100 + counter], f"{prefix}-{counter}")

        return Mock(sample=AsyncMock(side_effect=_sample))

    client_v0 = _make_sampler("v0")
    client_v1 = _make_sampler("v1")
    group = HarborRelayGroupBuilder(
        task=HarborTask(task_name="t", instruction="do it", task_dir=tmp_path),
        model_name="Qwen/Qwen3.5-4B",
        renderer_name="qwen3_5",
        max_turns=2,
        group_size=2,
        harbor_server_url="http://127.0.0.1:8390",
    )

    async with _relay_sessions():
        # Job 1 and Job 2 share client_v0 -> must reuse one RelaySession.
        t1 = asyncio.create_task(
            do_group_rollout(group, TinkerTokenCompleter(client_v0, max_tokens=8))
        )
        t2 = asyncio.create_task(
            do_group_rollout(group, TinkerTokenCompleter(client_v0, max_tokens=8))
        )
        res1 = await t1
        await job2_submitted.wait()
        assert len(res1.trajectories_G) == 2
        assert len(served_sessions) == 1
        session_v0 = served_sessions[0]
        # Job 2 is still running, so session_v0 stays open.
        assert not session_v0.finished.is_set()
        assert session_v0.jobs == 1

        # Job 3 starts on updated client_v1 while Job 2 is still active -> second concurrent RelaySession.
        t3 = asyncio.create_task(
            do_group_rollout(group, TinkerTokenCompleter(client_v1, max_tokens=8))
        )
        await job3_started.wait()
        assert len(served_sessions) == 2
        session_v1 = served_sessions[1]
        assert session_v0.session_id != session_v1.session_id
        assert not session_v0.finished.is_set()

        # Let Job 2 and Job 3 finish; both sessions should close cleanly.
        release_job2.set()
        res2, res3 = await asyncio.gather(t2, t3)
        assert len(res2.trajectories_G) == 2
        assert len(res3.trajectories_G) == 2
        assert session_v0.finished.is_set()
        assert session_v1.finished.is_set()

        # Verify provenance on all collected trajectories passes stable_reinforce checks.
        for tg in (res1, res2, res3):
            assert tg.final_rewards_G == tg.get_total_rewards() == [0.0, 1.0]
            assert all(t.reward == 0 for traj in tg.trajectories_G for t in traj.transitions)
            data_D, _ = assemble_training_data([tg], compute_advantages([tg]))
            _check_provenance(data_D, "stable_reinforce")

        # Job 4 cancelled mid-flight (like async training reaching max_steps) cancels Harbor job & closes session.
        t4 = asyncio.create_task(
            do_group_rollout(group, TinkerTokenCompleter(client_v1, max_tokens=8))
        )
        await job4_submitted.wait()
        t4.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t4
        assert cancelled_jobs == ["job-4"]
        assert served_sessions[2].finished.is_set()

    # Job 1 and Job 2 shared session_v0; Job 3 used session_v1.
    session_by_job = dict(submitted)
    assert session_by_job["job-1"] == session_by_job["job-2"]
    assert session_by_job["job-3"] != session_by_job["job-1"]
    assert all(s.finished.is_set() for s in served_sessions)


@pytest.mark.asyncio
async def test_relay_session_forwards_prompt_cache_hits_to_cost_estimation() -> None:
    sampler = Mock(sample=AsyncMock())
    session = RelaySession(TinkerTokenCompleter(sampler, max_tokens=16))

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
async def test_cli_main_renderer_name_reaches_rl_config_through_dataset_builder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured_configs: list[Config] = []

    async def fake_main(config: Config) -> None:
        captured_configs.append(config)

    monkeypatch.setattr(harbor_train, "main", fake_main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)

    # (renderer_name, harbor_server_url): explicit and model-default renderers in relay
    # mode, then an explicit renderer in direct sandbox mode.
    for i, (renderer_name, harbor_server_url) in enumerate(
        [
            ("qwen3_5_disable_thinking", "http://127.0.0.1:8390"),
            (None, "http://127.0.0.1:8390"),
            ("qwen3_5_disable_thinking", None),
        ]
    ):
        await cli_main(
            CLIConfig(
                model_name="Qwen/Qwen3.5-4B",
                renderer_name=renderer_name,
                harbor_server_url=harbor_server_url,
                log_path=str(tmp_path / f"run_{i}"),
                behavior_if_log_dir_exists="delete",
            ),
            tasks=[task],
        )

    relay_explicit_cfg, relay_default_cfg, direct_cfg = captured_configs
    assert isinstance(relay_explicit_cfg.dataset_builder, HarborRelayDatasetBuilder)
    assert isinstance(direct_cfg.dataset_builder, HarborDatasetBuilder)
    # cli_main leaves Config.renderer_name unset; the dataset builder is the single source.
    assert [cfg.renderer_name for cfg in captured_configs] == [None, None, None]
    assert relay_explicit_cfg.effective_renderer_name() == "qwen3_5_disable_thinking"
    assert relay_default_cfg.effective_renderer_name() == "qwen3_5"
    assert direct_cfg.effective_renderer_name() == "qwen3_5_disable_thinking"


@pytest.mark.asyncio
async def test_sample_outside_a_rollout_scope_reports_the_missing_rollout_id() -> None:
    sampler = Mock(sample=AsyncMock())
    session = RelaySession(TinkerTokenCompleter(sampler, max_tokens=8))

    with pytest.raises(ValueError, match="Inference request is missing its Harbor rollout ID"):
        await session.sample(tinker.ModelInput.from_ints([1]), 1, tinker.SamplingParams())

    sampler.sample.assert_not_awaited()
    assert session.turns == {}


class _FakeHarborJob:
    """Fake Harbor client for one job whose rollouts each sample a turn on the first poll."""

    def __init__(
        self,
        summaries: list[Mock],
        poll: Callable[[], Awaitable[str]],
        cancel_error: Exception | None = None,
    ) -> None:
        self.summaries = summaries
        self.poll = poll
        self.cancel_error = cancel_error
        self.submitted: list[dict[str, Any]] = []
        self.cancelled: list[str] = []
        self.sessions: list[RelaySession] = []
        self.jobs = self.rollouts = self

    async def __aenter__(self) -> "_FakeHarborJob":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def submit(
        self, payload: dict[str, Any], *, relay_inference: bool, session_id: str
    ) -> types.SimpleNamespace:
        del relay_inference, session_id
        self.submitted.append(payload)
        return types.SimpleNamespace(job_id="job-1")

    async def get(self, job_id: str) -> types.SimpleNamespace:
        del job_id
        (session,) = self.sessions
        for summary in self.summaries:
            if str(summary.id) not in session.turns:
                with capture(rollout_id=str(summary.id)):
                    await session.sample(
                        tinker.ModelInput.from_ints([1]), 1, tinker.SamplingParams()
                    )
        return types.SimpleNamespace(state=await self.poll())

    async def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)
        if self.cancel_error is not None:
            raise self.cancel_error

    async def list(self, *, job_ids: list[str], page_token: str) -> types.SimpleNamespace:
        del job_ids
        # One summary per page, so every caller has to follow next_page_token.
        index = int(page_token or 0)
        next_token = str(index + 1) if index + 1 < len(self.summaries) else ""
        return types.SimpleNamespace(items=[self.summaries[index]], next_page_token=next_token)


def _install_fake_harbor(
    monkeypatch: pytest.MonkeyPatch, harbor: _FakeHarborJob
) -> TinkerTokenCompleter:
    """Send relay groups to ``harbor`` and return a policy their rollouts can sample from."""

    async def fake_serve_session(session: RelaySession, group: HarborRelayGroupBuilder) -> None:
        del group
        harbor.sessions.append(session)
        session.ready.set()
        await session.finished.wait()

    monkeypatch.setattr(harbor_train, "_serve_session", fake_serve_session)
    harbor_mod = types.ModuleType("harbor")
    monkeypatch.setattr(harbor_mod, "AsyncHarbor", lambda base_url: harbor, raising=False)
    monkeypatch.setitem(sys.modules, "harbor", harbor_mod)
    orig_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _delay: orig_sleep(0))
    sampler = Mock(sample=AsyncMock(return_value=_sample_response([7], "seq")))
    return TinkerTokenCompleter(sampler, max_tokens=8)


@pytest.mark.asyncio
async def test_relay_connection_sends_the_installed_harbor_api_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("websockets")
    from websockets.asyncio.server import ServerConnection, serve

    constants = types.ModuleType("harbor.constants")
    monkeypatch.setattr(constants, "HARBOR_API_VERSION", "2099-01-01", raising=False)
    monkeypatch.setitem(sys.modules, "harbor.constants", constants)
    monkeypatch.setattr(harbor_train, "get_tokenizer", Mock())
    monkeypatch.setattr(harbor_train, "get_renderer", Mock())
    api_versions: list[str | None] = []

    async def relay(connection: ServerConnection) -> None:
        assert connection.request is not None
        api_versions.append(connection.request.headers.get("Harbor-API-Version"))
        await connection.wait_closed()

    session = RelaySession(TinkerTokenCompleter(Mock(), max_tokens=8))
    async with serve(relay, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        group = replace(_relay_group(tmp_path), harbor_server_url=f"http://127.0.0.1:{port}")
        serving = asyncio.create_task(harbor_train._serve_session(session, group))
        await asyncio.wait_for(session.ready.wait(), 5)
        session.finished.set()
        await serving

    assert api_versions == ["2099-01-01"]


def _relay_group(tmp_path: Path) -> HarborRelayGroupBuilder:
    return HarborRelayGroupBuilder(
        task=HarborTask(task_name="t", instruction="do it", task_dir=tmp_path),
        model_name="Qwen/Qwen3.5-4B",
        renderer_name="qwen3_5",
        max_turns=2,
        group_size=2,
        harbor_server_url="http://127.0.0.1:8390",
    )


def _summaries(rewards: list[float | None]) -> list[Mock]:
    return [Mock(id=uuid4(), rewards={"reward": reward}, error_type=None) for reward in rewards]


@pytest.mark.asyncio
async def test_incomplete_rollout_discards_the_whole_groups_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def poll() -> str:
        return "finished"

    # The rollout without a reward is listed first, so the complete one is never finished.
    harbor = _FakeHarborJob(_summaries([None, 1.0]), poll)
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = _relay_group(tmp_path)

    async with _relay_sessions():
        with pytest.raises(ValueError, match="Incomplete Harbor rollout"):
            await group.run(policy)

    (session,) = harbor.sessions
    assert session.turns == {}
    assert harbor.cancelled == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_error", [None, RuntimeError("cancel failed")])
async def test_poll_failure_cancels_the_job_and_propagates_the_poll_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    cancel_error: Exception | None,
) -> None:
    async def poll() -> str:
        raise ConnectionError("harbor unavailable")

    harbor = _FakeHarborJob(_summaries([1.0, 0.0]), poll, cancel_error)
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = _relay_group(tmp_path)

    async with _relay_sessions():
        with pytest.raises(ConnectionError, match="harbor unavailable"):
            await group.run(policy)

    assert harbor.cancelled == ["job-1"]
    (session,) = harbor.sessions
    cancel_failures = [r for r in caplog.records if "Failed to cancel Harbor job" in r.message]
    if cancel_error is None:
        assert session.turns == {}
        assert cancel_failures == []
    else:
        (record,) = cancel_failures
        assert "job-1" in record.message
        assert record.exc_info is not None and record.exc_info[1] is cancel_error


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_error", [None, RuntimeError("cancel failed")])
async def test_cancelled_group_cancels_the_job_and_stays_cancelled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cancel_error: Exception | None
) -> None:
    polled = asyncio.Event()

    async def poll() -> str:
        polled.set()
        return "running"

    harbor = _FakeHarborJob(_summaries([1.0, 0.0]), poll, cancel_error)
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = _relay_group(tmp_path)

    async with _relay_sessions():
        run = asyncio.create_task(group.run(policy))
        await polled.wait()
        (session,) = harbor.sessions
        assert len(session.turns) == 2
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    assert harbor.cancelled == ["job-1"]
    if cancel_error is None:
        assert session.turns == {}


_DIRECT_MODE_OVERRIDES: dict[str, int | float] = {
    "sandbox_timeout": 600,
    "command_timeout": 30,
    "grader_timeout": 120,
    "max_trajectory_tokens": 64 * 1024,
    "max_generation_tokens": 1024,
    "context_overflow_reward": 0.0,
}


def _relay_cli_config(tmp_path: Path) -> CLIConfig:
    return CLIConfig(
        model_name="Qwen/Qwen3.5-4B",
        renderer_name="qwen3_5",
        harbor_server_url="http://127.0.0.1:8390",
        log_path=str(tmp_path / "run"),
        behavior_if_log_dir_exists="delete",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("option", "value"), list(_DIRECT_MODE_OVERRIDES.items()))
async def test_relay_mode_rejects_each_direct_mode_option(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, option: str, value: int | float
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)

    with pytest.raises(
        ValueError, match=f"^{option} cannot be set together with harbor_server_url"
    ):
        await cli_main(chz.replace(_relay_cli_config(tmp_path), **{option: value}), tasks=[task])

    main.assert_not_awaited()


@pytest.mark.asyncio
async def test_relay_mode_names_every_direct_mode_option_that_was_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)

    with pytest.raises(ValueError) as exc:
        await cli_main(
            chz.replace(_relay_cli_config(tmp_path), **_DIRECT_MODE_OVERRIDES),
            tasks=[task],
            sandbox_factory=default_sandbox_factory,
        )

    assert str(exc.value).startswith(
        "sandbox_timeout, command_timeout, grader_timeout, max_trajectory_tokens, "
        "max_generation_tokens, context_overflow_reward, sandbox_factory cannot be set "
        "together with harbor_server_url"
    )
    main.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_mode_options_apply_without_a_harbor_server_and_relay_defaults_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)
    relay_config = _relay_cli_config(tmp_path)

    await cli_main(
        chz.replace(relay_config, harbor_server_url=None, **_DIRECT_MODE_OVERRIDES),
        tasks=[task],
        sandbox_factory=default_sandbox_factory,
    )
    await cli_main(relay_config, tasks=[task])

    (direct_call, relay_call) = main.await_args_list
    direct_builder = direct_call.args[0].dataset_builder
    assert isinstance(direct_builder, HarborDatasetBuilder)
    assert {
        name: getattr(direct_builder, name) for name in _DIRECT_MODE_OVERRIDES
    } == _DIRECT_MODE_OVERRIDES
    assert direct_builder.sandbox_factory is default_sandbox_factory
    assert isinstance(relay_call.args[0].dataset_builder, HarborRelayDatasetBuilder)


async def _submitted_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cli_overrides: dict[str, str]
) -> list[dict[str, Any]]:
    """Run one training group and one eval group through cli_main and return their jobs."""
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)

    await cli_main(
        chz.replace(_relay_cli_config(tmp_path), group_size=2, **cli_overrides), tasks=[task]
    )
    (call,) = main.await_args_list
    train_dataset, eval_dataset = await call.args[0].dataset_builder()
    assert eval_dataset is not None

    async def poll() -> str:
        return "finished"

    payloads = []
    for dataset, group_size in [(train_dataset, 2), (eval_dataset, 1)]:
        harbor = _FakeHarborJob(_summaries([1.0] * group_size), poll)
        policy = _install_fake_harbor(monkeypatch, harbor)
        (group,) = dataset.get_batch(0)
        async with _relay_sessions():
            await group.run(policy)
        (payload,) = harbor.submitted
        assert payload["n_attempts"] == group_size
        payloads.append(payload)
    return payloads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_overrides", "environment"),
    [({}, "modal"), ({"harbor_environment": "daytona"}, "daytona")],
)
async def test_harbor_environment_reaches_the_submitted_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_overrides: dict[str, str],
    environment: str,
) -> None:
    for payload in await _submitted_jobs(monkeypatch, tmp_path, cli_overrides):
        assert payload["environment"] == {"type": environment, "delete": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_overrides", "agent"),
    [({}, "pi"), ({"harbor_agent": "claude-code"}, "claude-code")],
)
async def test_harbor_agent_reaches_the_submitted_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_overrides: dict[str, str],
    agent: str,
) -> None:
    config = _relay_cli_config(tmp_path)

    for payload in await _submitted_jobs(monkeypatch, tmp_path, cli_overrides):
        assert payload["agents"] == [
            {
                "name": agent,
                "model_name": config.model_name,
                "model_api_format": "anthropic_messages",
                "skip_model_parsing": True,
                "kwargs": {"max_turns": config.max_turns},
            }
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option", "value"), [("harbor_environment", "daytona"), ("harbor_agent", "claude-code")]
)
async def test_harbor_job_options_require_a_harbor_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, option: str, value: str
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)
    direct_config = chz.replace(
        _relay_cli_config(tmp_path), harbor_server_url=None, **{option: value}
    )

    with pytest.raises(
        ValueError, match=rf"^{option} only applies together with harbor_server_url"
    ):
        await cli_main(direct_config, tasks=[task])

    main.assert_not_awaited()

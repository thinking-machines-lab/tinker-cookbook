import asyncio
import json
import logging
import pickle
import runpy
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
import httpx
import pytest
import tinker

from tinker_cookbook.capture import capture
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.recipes.harbor_rl import harbor_env
from tinker_cookbook.recipes.harbor_rl import relay as harbor_relay
from tinker_cookbook.recipes.harbor_rl import train as harbor_train
from tinker_cookbook.recipes.harbor_rl.harbor_env import (
    HarborDatasetBuilder,
    HarborTask,
    default_sandbox_factory,
    hold_out_eval_tasks,
    load_harbor_tasks,
)
from tinker_cookbook.recipes.harbor_rl.harbor_env_test import (
    FakeDatasetClient,
    install_fake_harbor_datasets,
    write_dataset,
)
from tinker_cookbook.recipes.harbor_rl.hub import HARBOR_HUB_URL, HarborHub
from tinker_cookbook.recipes.harbor_rl.relay import RelayError, RelayKey
from tinker_cookbook.recipes.harbor_rl.relay_test import (
    _FakeRelay,
    _install_fake_relay,
    _sample_response,
)
from tinker_cookbook.recipes.harbor_rl.train import (
    CLIConfig,
    DatasetCLIConfig,
    HarborRelayDatasetBuilder,
    HarborRelayGroupBuilder,
    cli_main,
)
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.rl.train import Config, _check_provenance
from tinker_cookbook.utils.ml_log import dump_config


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
    eval_task = HarborTask(task_name="eval-task-0", instruction="Check it", task_dir=tmp_path)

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
        eval_tasks=[eval_task],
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
    expected_group_builder = HarborRelayGroupBuilder(
        task=task,
        model_name="Qwen/Qwen3.5-4B",
        renderer_name="qwen3_5",
        max_turns=10,
        group_size=2,
        harbor_server_url="http://127.0.0.1:8390",
    )
    assert group_builder == expected_group_builder
    assert eval_group_builder == replace(expected_group_builder, task=eval_task, group_size=1)
    # Rollout loops are pickled for cross-process rollout dispatch.
    assert pickle.loads(pickle.dumps(group_builder)) == group_builder

    assert sync_cfg.async_config is None
    assert sync_cfg.training_loss_fn() == "importance_sampling"
    assert sync_cfg.records_stability_info() is False
    assert sync_cfg.sampling_client_kind() == "snapshot"


@pytest.mark.asyncio
async def test_harbor_relay_group_builder_async_session_sharing_concurrency_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_relay = _install_fake_relay(monkeypatch)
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
            if job_id == "job-2":
                await release_job2.wait()
            if job_id == "job-4":
                return types.SimpleNamespace(state="running")
            session = fake_relay.sessions[job["session_id"]]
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

    # Job 1 and Job 2 share client_v0 -> must reuse one RelaySession.
    t1 = asyncio.create_task(do_group_rollout(group, TinkerTokenCompleter(client_v0, max_tokens=8)))
    t2 = asyncio.create_task(do_group_rollout(group, TinkerTokenCompleter(client_v0, max_tokens=8)))
    res1 = await t1
    await job2_submitted.wait()
    assert len(res1.trajectories_G) == 2
    (connector_v0,) = fake_relay.connectors.values()
    # Job 2 is still running, so its session stays open.
    assert connector_v0.running

    # Job 3 starts on updated client_v1 while Job 2 is still active -> second concurrent RelaySession.
    t3 = asyncio.create_task(do_group_rollout(group, TinkerTokenCompleter(client_v1, max_tokens=8)))
    await job3_started.wait()
    _, connector_v1 = fake_relay.connectors.values()
    assert connector_v0.running and connector_v1.running

    # Let Job 2 and Job 3 finish; both sessions should close cleanly.
    release_job2.set()
    res2, res3 = await asyncio.gather(t2, t3)
    assert len(res2.trajectories_G) == 2
    assert len(res3.trajectories_G) == 2
    assert not connector_v0.running and not connector_v1.running

    # Verify provenance on all collected trajectories passes stable_reinforce checks.
    for tg in (res1, res2, res3):
        assert tg.final_rewards_G == tg.get_total_rewards() == [0.0, 1.0]
        assert all(t.reward == 0 for traj in tg.trajectories_G for t in traj.transitions)
        data_D, _ = assemble_training_data([tg], compute_advantages([tg]))
        _check_provenance(data_D, "stable_reinforce")

    # Job 4 cancelled mid-flight (like async training reaching max_steps) cancels Harbor job & closes session.
    t4 = asyncio.create_task(do_group_rollout(group, TinkerTokenCompleter(client_v1, max_tokens=8)))
    await job4_submitted.wait()
    t4.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t4
    assert cancelled_jobs == ["job-4"]

    # Job 1 and Job 2 shared session_v0; Job 3 used session_v1; Job 4 started a third.
    session_by_job = dict(submitted)
    assert session_by_job["job-1"] == session_by_job["job-2"]
    assert len(set(session_by_job.values())) == 3
    assert not any(connector.running for connector in fake_relay.connectors.values())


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


class _FakeHarborJob:
    """Fake Harbor client for one job whose rollouts each sample a turn on the first poll."""

    relay: _FakeRelay  # Set by _install_fake_harbor.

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
        self.session_ids: list[str] = []
        # IDs of rollouts that end before their agent reaches the model.
        self.never_sampled: set[Any] = set()
        self.jobs = self.rollouts = self

    async def __aenter__(self) -> "_FakeHarborJob":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def submit(
        self, payload: dict[str, Any], *, relay_inference: bool, session_id: str
    ) -> types.SimpleNamespace:
        del relay_inference
        self.submitted.append(payload)
        self.session_ids.append(session_id)
        return types.SimpleNamespace(job_id="job-1")

    async def get(self, job_id: str) -> types.SimpleNamespace:
        del job_id
        session = self.relay.sessions[self.session_ids[-1]]
        for summary in self.summaries:
            if summary.id not in self.never_sampled and str(summary.id) not in session.turns:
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


class _FakeHarborJobs(_FakeHarborJob):
    """Fake Harbor client whose successive jobs return the listed rollouts."""

    def __init__(self, jobs: list[list[Mock]]) -> None:
        async def poll() -> str:
            return "finished"

        super().__init__([], poll)
        self.remaining = iter(jobs)

    async def submit(
        self, payload: dict[str, Any], *, relay_inference: bool, session_id: str
    ) -> types.SimpleNamespace:
        self.summaries = next(self.remaining)
        return await super().submit(payload, relay_inference=relay_inference, session_id=session_id)


def _install_fake_harbor(
    monkeypatch: pytest.MonkeyPatch, harbor: _FakeHarborJob
) -> TinkerTokenCompleter:
    """Send relay groups to ``harbor`` and return a policy their rollouts can sample from."""
    harbor.relay = _install_fake_relay(monkeypatch)
    harbor_mod = types.ModuleType("harbor")
    monkeypatch.setattr(harbor_mod, "AsyncHarbor", lambda base_url: harbor, raising=False)
    monkeypatch.setitem(sys.modules, "harbor", harbor_mod)
    sampler = Mock(sample=AsyncMock(return_value=_sample_response([7], "seq")))
    return TinkerTokenCompleter(sampler, max_tokens=8)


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
async def test_group_below_the_floor_is_dropped_with_all_of_its_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def poll() -> str:
        return "finished"

    harbor = _FakeHarborJob(_summaries([None, 1.0, None, 0.0]), poll)
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = replace(_relay_group(tmp_path), group_size=4)

    with pytest.raises(AllTrajectoriesFailedError, match=r"Only 2/4 rollouts of task t finished"):
        await group.run(policy)

    (session,) = harbor.relay.sessions.values()
    assert session.turns == {}
    assert harbor.cancelled == []


@pytest.mark.asyncio
async def test_group_keeps_its_finished_rollouts_when_one_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def poll() -> str:
        return "finished"

    summaries = _summaries([1.0, None, 0.0, 1.0])
    summaries[1].error_type = "AgentTimeoutError"
    harbor = _FakeHarborJob(summaries, poll)
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = replace(_relay_group(tmp_path), group_size=4)

    with caplog.at_level(logging.WARNING, logger=harbor_train.__name__):
        trajectories = await group.run(policy)

    assert trajectories.final_rewards_G == [1.0, 0.0, 1.0]
    assert len(trajectories.trajectories_G) == 3
    assert len(harbor.submitted) == 1
    (warning,) = caplog.messages
    assert f"skipping Incomplete Harbor rollout {summaries[1].id}" in warning
    assert "error_type=AgentTimeoutError" in warning
    (session,) = harbor.relay.sessions.values()
    assert session.turns == {}


@pytest.mark.asyncio
async def test_rollouts_that_end_before_a_model_turn_are_run_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(harbor_train, "_RERUN_DELAYS", (0, 0))
    first, second = _summaries([1.0, None, 0.0]), _summaries([1.0])
    first[1].error_type = "NonZeroAgentExitCodeError"
    harbor = _FakeHarborJobs([first, second])
    harbor.never_sampled = {first[1].id}
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = replace(_relay_group(tmp_path), group_size=3)

    with caplog.at_level(logging.WARNING, logger=harbor_train.__name__):
        trajectories = await group.run(policy)

    assert trajectories.final_rewards_G == [1.0, 0.0, 1.0]
    assert [(job["n_attempts"], job["n_concurrent_trials"]) for job in harbor.submitted] == [
        (3, 3),
        (1, 1),
    ]
    assert caplog.messages[-1] == (
        "Task t: 1 rollouts ended before their first model turn; running them again in 0 seconds"
    )
    (session,) = harbor.relay.sessions.values()
    assert session.turns == {}


@pytest.mark.asyncio
async def test_rollouts_that_never_reach_the_model_are_given_up_after_the_last_rerun(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(harbor_train, "_RERUN_DELAYS", (0, 0))
    jobs = [_summaries([None, None]) for _ in range(3)]
    harbor = _FakeHarborJobs(jobs)
    harbor.never_sampled = {summary.id for job in jobs for summary in job}
    policy = _install_fake_harbor(monkeypatch, harbor)

    with pytest.raises(AllTrajectoriesFailedError, match=r"Only 0/2 rollouts of task t"):
        await _relay_group(tmp_path).run(policy)

    assert [job["n_attempts"] for job in harbor.submitted] == [2, 2, 2]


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

    with pytest.raises(ConnectionError, match="harbor unavailable"):
        await group.run(policy)

    assert harbor.cancelled == ["job-1"]
    (session,) = harbor.relay.sessions.values()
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

    run = asyncio.create_task(group.run(policy))
    await polled.wait()
    (session,) = harbor.relay.sessions.values()
    assert len(session.turns) == 2
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert harbor.cancelled == ["job-1"]
    if cancel_error is None:
        assert session.turns == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("renderer_name", "relay_renderer_name"),
    [("qwen3_5_disable_thinking", "qwen3_5_disable_thinking"), (None, "qwen3_5")],
)
async def test_group_runs_without_cli_main_and_closes_the_relay_session_it_opened(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    renderer_name: str | None,
    relay_renderer_name: str,
) -> None:
    async def poll() -> str:
        return "finished"

    harbor = _FakeHarborJob(_summaries([1.0, 0.0]), poll)
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = replace(_relay_group(tmp_path), renderer_name=renderer_name)

    trajectory_group = await group.run(policy)

    assert trajectory_group.final_rewards_G == [1.0, 0.0]
    (session,) = harbor.relay.sessions.values()
    assert session.key == RelayKey(
        sampling_client=policy.sampling_client,
        max_tokens=8,
        temperature=1.0,
        harbor_server_url="http://127.0.0.1:8390",
        model_name="Qwen/Qwen3.5-4B",
        renderer_name=relay_renderer_name,
    )
    (connector,) = harbor.relay.connectors.values()
    assert connector.ready.is_set()
    assert not connector.running


@pytest.mark.asyncio
async def test_connector_failure_fails_the_running_group_and_the_next_group_reconnects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    polled = asyncio.Event()
    job_state = "running"

    async def poll() -> str:
        polled.set()
        return job_state

    harbor = _FakeHarborJob(_summaries([1.0, 0.0]), poll)
    policy = _install_fake_harbor(monkeypatch, harbor)
    group = _relay_group(tmp_path)
    protocol_error = ValueError("Relay closed the connection due to a protocol error.")

    run = asyncio.create_task(group.run(policy))
    await polled.wait()
    (session,) = harbor.relay.sessions.values()
    harbor.relay.connectors[session.session_id].fail(protocol_error)
    async with asyncio.timeout(5):
        with pytest.raises(RelayError, match="stopped while jobs were running") as exc:
            await run

    assert exc.value.__cause__ is protocol_error
    assert harbor.cancelled == ["job-1"]
    assert session.turns == {}

    job_state = "finished"
    trajectory_group = await group.run(policy)

    assert trajectory_group.final_rewards_G == [1.0, 0.0]
    first_session_id, second_session_id = harbor.session_ids
    assert first_session_id == session.session_id != second_session_id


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


@pytest.mark.asyncio
async def test_sandbox_backend_picks_the_factory_without_a_harbor_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)
    direct_config = chz.replace(_relay_cli_config(tmp_path), harbor_server_url=None)

    sail_config = chz.replace(direct_config, sandbox_backend="sail")

    async def custom_factory(env_dir: Path, timeout: int) -> Any:
        raise NotImplementedError

    await cli_main(direct_config, tasks=[task])
    await cli_main(sail_config, tasks=[task])
    await cli_main(sail_config, tasks=[task], sandbox_factory=custom_factory)

    (modal_call, sail_call, custom_call) = main.await_args_list
    assert modal_call.args[0].dataset_builder.sandbox_factory is default_sandbox_factory
    assert sail_call.args[0].dataset_builder.sandbox_factory is harbor_env.sail_sandbox_factory
    assert custom_call.args[0].dataset_builder.sandbox_factory is custom_factory


def test_sandbox_factory_for_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unknown sandbox_backend 'daytona'"):
        harbor_env.sandbox_factory_for("daytona")  # pyright: ignore[reportArgumentType]


@pytest.mark.asyncio
async def test_relay_mode_rejects_sandbox_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)

    with pytest.raises(
        ValueError, match=r"^sandbox_backend cannot be set together with harbor_server_url"
    ):
        await cli_main(
            chz.replace(_relay_cli_config(tmp_path), sandbox_backend="sail"), tasks=[task]
        )

    main.assert_not_awaited()


async def _submitted_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cli_overrides: dict[str, str]
) -> list[dict[str, Any]]:
    """Run one training group and one eval group through cli_main and return their jobs."""
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    task = HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path / "train")
    eval_task = HarborTask(
        task_name="eval-task-0", instruction="Check it", task_dir=tmp_path / "eval"
    )

    await cli_main(
        chz.replace(_relay_cli_config(tmp_path), group_size=2, **cli_overrides),
        tasks=[task],
        eval_tasks=[eval_task],
    )
    (call,) = main.await_args_list
    train_dataset, eval_dataset = await call.args[0].dataset_builder()
    assert eval_dataset is not None

    async def poll() -> str:
        return "finished"

    payloads = []
    for dataset, job_task, group_size in [(train_dataset, task, 2), (eval_dataset, eval_task, 1)]:
        harbor = _FakeHarborJob(_summaries([1.0] * group_size), poll)
        policy = _install_fake_harbor(monkeypatch, harbor)
        (group,) = dataset.get_batch(0)
        await group.run(policy)
        (payload,) = harbor.submitted
        assert payload["tasks"] == [{"path": str(job_task.task_dir.resolve())}]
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("harbor_server_url", "builder_type"),
    [("http://127.0.0.1:8390", HarborRelayDatasetBuilder), (None, HarborDatasetBuilder)],
    ids=["relay", "direct"],
)
async def test_cli_main_passes_seed_and_eval_tasks_to_the_dataset_builder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    harbor_server_url: str | None,
    builder_type: type[HarborRelayDatasetBuilder] | type[HarborDatasetBuilder],
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    tasks = [
        HarborTask(task_name=f"task-{i}", instruction="Solve it", task_dir=tmp_path)
        for i in range(3)
    ]
    eval_tasks = [
        HarborTask(task_name=f"eval-task-{i}", instruction="Check it", task_dir=tmp_path)
        for i in range(2)
    ]
    cli_config = chz.replace(_relay_cli_config(tmp_path), harbor_server_url=harbor_server_url)

    await cli_main(cli_config, tasks=tasks)
    await cli_main(chz.replace(cli_config, seed=7), tasks=tasks, eval_tasks=eval_tasks)

    default_config, config = [call.args[0] for call in main.await_args_list]
    default_builder, builder = default_config.dataset_builder, config.dataset_builder
    assert isinstance(default_builder, builder_type)
    assert isinstance(builder, builder_type)
    assert (default_builder.tasks, default_builder.eval_tasks, default_builder.seed) == (
        tasks,
        None,
        0,
    )
    assert (builder.tasks, builder.eval_tasks, builder.seed) == (tasks, eval_tasks, 7)
    # Periodic eval stays on by default, with nothing to evaluate unless eval_tasks is given.
    assert default_config.eval_every == 5
    assert (await default_builder())[1] is None
    assert (await builder())[1] is not None


@pytest.mark.parametrize("relay", [True, False], ids=["relay", "direct"])
def test_logged_config_records_each_task_by_name_and_folder(tmp_path: Path, relay: bool) -> None:
    task = HarborTask(
        task_name="task-0",
        instruction="Solve it. " * 1000,
        task_dir=tmp_path / "task-0",
        config={"task": {"name": "my-org/task-0"}, "verifier": {"timeout_sec": 900}},
    )
    builder: HarborRelayDatasetBuilder | HarborDatasetBuilder
    if relay:
        builder = HarborRelayDatasetBuilder(
            tasks=[task],
            eval_tasks=[task],
            batch_size=1,
            group_size=1,
            model_name="Qwen/Qwen3.5-4B",
            harbor_server_url="http://127.0.0.1:8390",
        )
    else:
        builder = HarborDatasetBuilder(
            tasks=[task],
            eval_tasks=[task],
            batch_size=1,
            group_size=1,
            model_name="Qwen/Qwen3.5-4B",
        )

    logged = dump_config(builder)

    record = {"task_name": "task-0", "task_dir": str(tmp_path / "task-0")}
    assert logged["tasks"] == logged["eval_tasks"] == [record]


def _run_train_module(monkeypatch: pytest.MonkeyPatch, *args: str) -> AsyncMock:
    """Run ``python -m tinker_cookbook.recipes.harbor_rl.train <args>`` up to the training loop.

    Returns the mock that stands in for the training loop.
    """
    main = AsyncMock()
    monkeypatch.setattr("tinker_cookbook.rl.train.main", main)
    assert harbor_train.__file__ is not None
    monkeypatch.setattr(sys, "argv", [harbor_train.__file__, *args])
    runpy.run_path(harbor_train.__file__, run_name="__main__")
    return main


@pytest.mark.parametrize(("args", "num_eval_tasks"), [([], 0), (["num_eval_tasks=3"], 3)])
def test_train_module_trains_on_the_dataset_folder_and_holds_out_num_eval_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str], num_eval_tasks: int
) -> None:
    dataset = str(tmp_path / "my-dataset")
    write_dataset(tmp_path / "my-dataset", [f"task-{i}" for i in range(10)])

    main = _run_train_module(
        monkeypatch,
        f"dataset={dataset}",
        "seed=7",
        f"log_path={tmp_path / 'run'}",
        "behavior_if_log_dir_exists=delete",
        *args,
    )

    (call,) = main.await_args_list
    (config,) = call.args
    builder = config.dataset_builder
    assert isinstance(builder, HarborDatasetBuilder)
    assert builder.seed == 7
    train_tasks, eval_tasks = hold_out_eval_tasks(load_harbor_tasks(dataset), num_eval_tasks)
    assert (len(train_tasks), len(eval_tasks)) == (10 - num_eval_tasks, num_eval_tasks)
    assert (builder.tasks, builder.eval_tasks) == (train_tasks, eval_tasks)


def test_train_module_evaluates_on_eval_dataset_and_trains_on_all_of_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_dataset(tmp_path / "train-dataset", [f"train-{i}" for i in range(10)])
    write_dataset(tmp_path / "eval-dataset", [f"eval-{i}" for i in range(3)])

    main = _run_train_module(
        monkeypatch,
        f"dataset={tmp_path / 'train-dataset'}",
        f"eval_dataset={tmp_path / 'eval-dataset'}",
        "eval_every=5",
        f"log_path={tmp_path / 'run'}",
        "behavior_if_log_dir_exists=delete",
    )

    (call,) = main.await_args_list
    (config,) = call.args
    builder = config.dataset_builder
    assert config.eval_every == 5
    assert [task.task_name for task in builder.tasks] == [f"train-{i}" for i in range(10)]
    assert [task.task_name for task in builder.eval_tasks] == ["eval-0", "eval-1", "eval-2"]
    assert builder.tasks == load_harbor_tasks(str(tmp_path / "train-dataset"))
    assert builder.eval_tasks == load_harbor_tasks(str(tmp_path / "eval-dataset"))


def test_train_module_downloads_datasets_named_as_on_harbor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(harbor_env, "HARBOR_CACHE_DIR", tmp_path / "cache")
    hub = FakeDatasetClient()
    train_tasks = hub.add_hub_dataset(tmp_path / "cache", "my-org/train", ["task-a", "task-b"])
    eval_tasks = hub.add_hub_dataset(tmp_path / "cache", "my-org/eval", ["task-c"])
    install_fake_harbor_datasets(monkeypatch, hub, FakeDatasetClient())

    main = _run_train_module(
        monkeypatch,
        "dataset=my-org/train",
        "eval_dataset=my-org/eval",
        f"log_path={tmp_path / 'run'}",
        "behavior_if_log_dir_exists=delete",
    )

    (call,) = main.await_args_list
    (config,) = call.args
    builder = config.dataset_builder
    assert (builder.tasks, builder.eval_tasks) == (train_tasks, eval_tasks)
    assert hub.downloaded == ["my-org/train", "my-org/eval"]


def test_train_module_rejects_eval_dataset_together_with_num_eval_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolve_harbor_tasks = AsyncMock()
    monkeypatch.setattr(harbor_env, "resolve_harbor_tasks", resolve_harbor_tasks)

    with pytest.raises(
        ValueError,
        match=r"^eval_dataset and num_eval_tasks both choose the tasks to evaluate on; set "
        r"only one of them\. Got eval_dataset='my-org/eval' and num_eval_tasks=3\.$",
    ):
        _run_train_module(
            monkeypatch, "dataset=my-org/train", "eval_dataset=my-org/eval", "num_eval_tasks=3"
        )

    resolve_harbor_tasks.assert_not_called()


def test_train_module_requires_a_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    resolve_harbor_tasks = AsyncMock()
    monkeypatch.setattr(harbor_env, "resolve_harbor_tasks", resolve_harbor_tasks)

    with pytest.raises(
        chz.blueprint.MissingBlueprintArg,
        match=r"^Missing required arguments for parameter\(s\): dataset$",
    ):
        _run_train_module(monkeypatch, "seed=7")

    resolve_harbor_tasks.assert_not_called()


def test_train_module_help_explains_the_dataset_options() -> None:
    help_text = chz.Blueprint(DatasetCLIConfig).get_help(color=False)

    assert (
        "Tasks to train on. A folder of Harbor tasks (a path, or a folder name under "
        "~/.cache/harbor/tasks/), or the name of a Harbor dataset to download, such as "
        "terminal-bench/terminal-bench-2." in help_text
    )
    assert (
        "Tasks evaluated every eval_every steps, named like dataset. Cannot be set together "
        "with num_eval_tasks." in help_text
    )
    assert (
        "Tasks of dataset held out of training and evaluated every eval_every steps." in help_text
    )


def _hub_cli_config(tmp_path: Path) -> CLIConfig:
    return chz.replace(_relay_cli_config(tmp_path), harbor_server_url=None, harbor_hub=True)


def _hub_task(tmp_path: Path, name: str) -> HarborTask:
    """A task downloaded into a dataset folder that is not its Harbor Hub organization."""
    return HarborTask(
        task_name=name,
        instruction="Solve it",
        task_dir=tmp_path / "dataset-name" / name,
        config={"task": {"name": f"my-org/{name}"}},
    )


class _FakeHubSessions:
    """Stands in for the Harbor Hub client that registers relay sessions."""

    registered: list[tuple[str, str]] = []

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.sessions = self

    async def __aenter__(self) -> "_FakeHubSessions":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def create(self, session_id: str) -> types.SimpleNamespace:
        self.registered.append((self.base_url, session_id))
        return types.SimpleNamespace(relay_url="https://relay.example/s/abc")


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch, harbor: _FakeHarborJob
) -> tuple[TinkerTokenCompleter, list[tuple[str, str | None]]]:
    """Send Harbor Hub groups to ``harbor``.

    Return a policy and the URL and organization each job client was made with.
    """
    policy = _install_fake_harbor(monkeypatch, harbor)
    job_clients: list[tuple[str, str | None]] = []

    def hub_job_client(base_url: str, organization_id: str | None = None) -> _FakeHarborJob:
        job_clients.append((base_url, organization_id))
        return harbor

    monkeypatch.setattr(_FakeHubSessions, "registered", [])
    monkeypatch.setattr(harbor_relay, "HarborHub", _FakeHubSessions)
    monkeypatch.setattr(harbor_train, "HarborHub", hub_job_client)
    return policy, job_clients


def _install_hub_api(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    """Answer the Harbor Hub calls cli_main makes before training with ``handler``."""
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    monkeypatch.setattr(
        harbor_train,
        "HarborHub",
        lambda base_url, **kwargs: HarborHub(
            base_url, transport=httpx.MockTransport(handler), **kwargs
        ),
    )


def _no_missing_secrets(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"ok": True, "task_requirements": []})


@pytest.mark.asyncio
async def test_harbor_hub_runs_train_and_eval_groups_as_registry_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_hub_api(monkeypatch, _no_missing_secrets)
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    task, eval_task = _hub_task(tmp_path, "task-0"), _hub_task(tmp_path, "eval-task-0")

    await cli_main(
        chz.replace(_hub_cli_config(tmp_path), group_size=2), tasks=[task], eval_tasks=[eval_task]
    )

    (call,) = main.await_args_list
    builder = call.args[0].dataset_builder
    assert isinstance(builder, HarborRelayDatasetBuilder)
    train_dataset, eval_dataset = await builder()
    assert eval_dataset is not None

    async def poll() -> str:
        return "finished"

    for dataset, job_task, group_size in [(train_dataset, task, 2), (eval_dataset, eval_task, 1)]:
        (group,) = dataset.get_batch(0)
        assert isinstance(group, HarborRelayGroupBuilder)
        assert (group.harbor_hub, group.harbor_server_url) == (True, HARBOR_HUB_URL)
        harbor = _FakeHarborJob(_summaries([1.0] * group_size), poll)
        policy, job_clients = _install_fake_hub(monkeypatch, harbor)
        await group.run(policy)
        assert job_clients == [(HARBOR_HUB_URL, None)]
        (payload,) = harbor.submitted
        assert payload["tasks"] == [{"name": f"my-org/{job_task.task_name}"}]
        assert "environment" not in payload
        assert payload["n_attempts"] == group_size


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"harbor_environment": "daytona"},
            "^harbor_environment cannot be set together with harbor_hub",
        ),
        (
            {"sandbox_timeout": 7200},
            "^sandbox_timeout cannot be set together with harbor_server_url or harbor_hub",
        ),
    ],
)
async def test_hub_mode_rejects_options_harbor_decides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overrides: dict[str, Any], message: str
) -> None:
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)

    with pytest.raises(ValueError, match=message):
        await cli_main(
            chz.replace(_hub_cli_config(tmp_path), **overrides),
            tasks=[_hub_task(tmp_path, "task-0")],
        )

    main.assert_not_awaited()


@pytest.mark.asyncio
async def test_hub_mode_needs_a_harbor_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("HARBOR_API_KEY", raising=False)
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)

    with pytest.raises(ValueError, match="HARBOR_API_KEY"):
        await cli_main(_hub_cli_config(tmp_path), tasks=[_hub_task(tmp_path, "task-0")])

    main.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("unnamed", ["tasks", "eval_tasks"])
async def test_hub_mode_rejects_a_task_without_a_registry_name_before_training(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, unnamed: str
) -> None:
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    named = _hub_task(tmp_path, "task-0")
    task_lists = {"tasks": [named], "eval_tasks": [named]}
    task_lists[unnamed] = [replace(named, task_name="legacy-task", config={"metadata": {}})]

    with pytest.raises(ValueError, match=r"registry name of task 'legacy-task'.*task\.toml"):
        await cli_main(
            _hub_cli_config(tmp_path),
            tasks=task_lists["tasks"],
            eval_tasks=task_lists["eval_tasks"],
        )

    main.assert_not_awaited()


@pytest.mark.asyncio
async def test_hub_group_registers_its_session_and_connects_to_the_returned_address(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def poll() -> str:
        return "finished"

    harbor = _FakeHarborJob(_summaries([1.0, 0.0]), poll)
    policy, _ = _install_fake_hub(monkeypatch, harbor)
    group = replace(
        _relay_group(tmp_path),
        task=_hub_task(tmp_path, "task-0"),
        harbor_server_url=HARBOR_HUB_URL,
        harbor_hub=True,
    )

    trajectories = await group.run(policy)

    (session_id,) = harbor.session_ids
    assert _FakeHubSessions.registered == [(HARBOR_HUB_URL, session_id)]
    assert harbor.relay.connectors[session_id].relay_url == "https://relay.example/s/abc"
    assert trajectories.final_rewards_G == [1.0, 0.0]


@pytest.mark.asyncio
async def test_harbor_organization_is_looked_up_by_name_and_owns_each_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    requests: list[httpx.Request] = []

    def hub_api(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"id": "org-1", "viewer_role": "member"})
        return _no_missing_secrets(request)

    _install_hub_api(monkeypatch, hub_api)

    await cli_main(
        chz.replace(_hub_cli_config(tmp_path), harbor_organization="my-team"),
        tasks=[_hub_task(tmp_path, "task-0")],
    )

    lookup, preflight = requests
    assert str(lookup.url) == f"{HARBOR_HUB_URL}/v1/organizations/by-name/my-team"
    assert json.loads(preflight.content)["organization_id"] == "org-1"
    (call,) = main.await_args_list
    train_dataset, _ = await call.args[0].dataset_builder()
    (group,) = train_dataset.get_batch(0)

    async def poll() -> str:
        return "finished"

    harbor = _FakeHarborJob(_summaries([1.0] * group.group_size), poll)
    policy, job_clients = _install_fake_hub(monkeypatch, harbor)
    await group.run(policy)

    assert job_clients == [(HARBOR_HUB_URL, "org-1")]


@pytest.mark.asyncio
async def test_harbor_organization_must_be_one_the_caller_belongs_to(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    _install_hub_api(
        monkeypatch, lambda request: httpx.Response(200, json={"id": "org-1", "viewer_role": None})
    )

    with pytest.raises(ValueError, match="not a member of 'my-team'"):
        await cli_main(
            chz.replace(_hub_cli_config(tmp_path), harbor_organization="my-team"),
            tasks=[_hub_task(tmp_path, "task-0")],
        )

    main.assert_not_awaited()


@pytest.mark.asyncio
async def test_harbor_organization_needs_harbor_hub(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)

    with pytest.raises(ValueError, match=r"^harbor_organization only applies together with"):
        await cli_main(
            chz.replace(_relay_cli_config(tmp_path), harbor_organization="my-team"),
            tasks=[HarborTask(task_name="task-0", instruction="Solve it", task_dir=tmp_path)],
        )

    main.assert_not_awaited()


def _secret_requirement(env_var: str, phase: str, configured: bool) -> dict[str, Any]:
    return {
        "env_var": env_var,
        "phase": phase,
        "task_count": 1,
        "sample_tasks": ["my-org/task-0"],
        "configured": configured,
        "supplyable": True,
        "detail": "configure this secret",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("organization", "add_secret"),
    [
        (None, "harbor hub secrets add <NAME>"),
        ("my-team", "harbor hub secrets add <NAME> --org my-team"),
    ],
    ids=["personal workspace", "organization"],
)
async def test_hub_mode_stops_before_training_when_a_task_secret_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, organization: str | None, add_secret: str
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    requirements = [
        _secret_requirement("OPENAI_API_KEY", "environment", configured=False),
        _secret_requirement("OPENAI_API_KEY", "verifier", configured=False),
        _secret_requirement("OPENAI_BASE_URL", "verifier", configured=False),
        _secret_requirement("HF_TOKEN", "environment", configured=True),
    ]

    def hub_api(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"id": "org-1", "viewer_role": "member"})
        return httpx.Response(200, json={"ok": False, "task_requirements": requirements})

    _install_hub_api(monkeypatch, hub_api)

    with pytest.raises(ValueError) as raised:
        await cli_main(
            chz.replace(_hub_cli_config(tmp_path), harbor_organization=organization),
            tasks=[_hub_task(tmp_path, "task-0")],
        )

    assert str(raised.value) == (
        "Harbor Hub has no secret for OPENAI_API_KEY (needed by my-org/task-0), "
        f"OPENAI_BASE_URL (needed by my-org/task-0). Add each one with `{add_secret}`, "
        "then start the run again."
    )
    main.assert_not_awaited()


@pytest.mark.asyncio
async def test_secrets_check_names_a_secret_without_a_sample_task_and_a_reserved_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = AsyncMock()
    monkeypatch.setattr(harbor_train, "main", main)
    requirements = [
        {"env_var": "HF_TOKEN", "configured": False},
        {"env_var": "WANDB_API_KEY", "configured": False, "sample_tasks": []},
        {**_secret_requirement("HARBOR_API_KEY", "environment", False), "supplyable": False},
    ]
    _install_hub_api(
        monkeypatch,
        lambda request: httpx.Response(200, json={"ok": False, "task_requirements": requirements}),
    )

    with pytest.raises(ValueError) as raised:
        await cli_main(_hub_cli_config(tmp_path), tasks=[_hub_task(tmp_path, "task-0")])

    assert str(raised.value) == (
        "Harbor Hub has no secret for HF_TOKEN, WANDB_API_KEY. Add each one with "
        "`harbor hub secrets add <NAME>`, then start the run again. Harbor Hub cannot give "
        "tasks HARBOR_API_KEY (needed by my-org/task-0): the name is reserved."
    )
    main.assert_not_awaited()


@pytest.mark.asyncio
async def test_secrets_preflight_sends_the_job_config_for_every_train_and_eval_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(harbor_train, "main", AsyncMock())
    monkeypatch.setattr(
        "tinker_cookbook.capture.store.capture_to_store", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(harbor_train, "_PREFLIGHT_TASKS", 2)
    configs: list[dict[str, Any]] = []

    def hub_api(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/secrets/preflight")
        configs.append(json.loads(request.content)["config"])
        return _no_missing_secrets(request)

    _install_hub_api(monkeypatch, hub_api)
    cli_config = _hub_cli_config(tmp_path)

    await cli_main(
        cli_config,
        tasks=[_hub_task(tmp_path, f"task-{i}") for i in range(2)],
        eval_tasks=[_hub_task(tmp_path, "eval-task-0")],
    )

    assert [config["tasks"] for config in configs] == [
        [{"name": "my-org/task-0"}, {"name": "my-org/task-1"}],
        [{"name": "my-org/eval-task-0"}],
    ]
    for config in configs:
        (agent,) = config["agents"]
        assert (agent["name"], agent["model_name"]) == ("pi", cli_config.model_name)
        assert "environment" not in config

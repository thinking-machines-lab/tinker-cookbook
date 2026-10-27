"""Harbor evaluation through a Harbor server, Harbor Hub and sandboxes of its own."""

import json
import runpy
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import chz
import httpx
import pytest
import tinker

from tinker_cookbook import tokenizer_utils
from tinker_cookbook.capture import capture
from tinker_cookbook.completers import TinkerTokenCompleter, TokensWithLogprobs
from tinker_cookbook.recipes.harbor_rl import eval as harbor_eval
from tinker_cookbook.recipes.harbor_rl import harbor_env
from tinker_cookbook.recipes.harbor_rl import relay as harbor_relay
from tinker_cookbook.recipes.harbor_rl import train as harbor_train
from tinker_cookbook.recipes.harbor_rl.eval import EvalConfig, TaskResult, run_eval
from tinker_cookbook.recipes.harbor_rl.harbor_env import HarborTask, load_harbor_tasks
from tinker_cookbook.recipes.harbor_rl.harbor_env_test import (
    FakeDatasetClient,
    install_fake_harbor_datasets,
    write_dataset,
)
from tinker_cookbook.recipes.harbor_rl.hub import HARBOR_HUB_URL, HarborHub
from tinker_cookbook.recipes.harbor_rl.relay_test import (
    _FakeRelay,
    _install_fake_relay,
    _sample_response,
)
from tinker_cookbook.recipes.harbor_rl.train_test import _FakeHarborJob, _install_fake_harbor
from tinker_cookbook.rl.types import Trajectory, Transition

MODEL_NAME = "Qwen/Qwen3.5-4B"


@pytest.fixture
def service_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stand in for Tinker: one sampling client, and a tokenizer without a download."""
    sampler = Mock(sample=AsyncMock(return_value=_sample_response([7], "seq")))
    client = Mock(create_sampling_client=AsyncMock(return_value=sampler))
    monkeypatch.setattr(tinker, "ServiceClient", Mock(return_value=client))
    tokenizer = Mock(decode=lambda tokens: " ".join(str(token) for token in tokens))
    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", Mock(return_value=tokenizer))
    return client


def _task(tmp_path: Path, name: str) -> HarborTask:
    return HarborTask(
        task_name=name,
        instruction="Solve it",
        task_dir=tmp_path / "dataset" / name,
        config={"task": {"name": f"my-org/{name}"}},
    )


def _results_dir(output_path: Path) -> Path:
    (results_dir,) = output_path.iterdir()
    return results_dir


class _FakeHarborServer(_FakeHarborJob):
    """Fake Harbor client whose jobs each run one rollout that gets its task's reward.

    A rollout samples one model turn through the relay when its job is polled.
    """

    def __init__(self, rewards: dict[str, float | None]) -> None:
        async def poll() -> str:
            return "finished"

        super().__init__([], poll)
        self.rewards = rewards
        self.job_rollouts: dict[str, Mock] = {}

    async def submit(
        self, payload: dict[str, Any], *, relay_inference: bool, session_id: str
    ) -> types.SimpleNamespace:
        (task,) = payload["tasks"]
        reward = self.rewards[Path(task["path"]).name]
        job = await super().submit(payload, relay_inference=relay_inference, session_id=session_id)
        job.job_id = f"job-{len(self.submitted)}"
        self.job_rollouts[job.job_id] = Mock(
            id=uuid4(), rewards={"reward": reward}, error_type=None
        )
        return job

    async def get(self, job_id: str) -> types.SimpleNamespace:
        self.summaries = [self.job_rollouts[job_id]]
        return await super().get(job_id)

    async def list(self, *, job_ids: list[str], page_token: str) -> types.SimpleNamespace:
        (job_id,) = job_ids
        self.summaries = [self.job_rollouts[job_id]]
        return await super().list(job_ids=job_ids, page_token=page_token)


@pytest.mark.asyncio
async def test_run_eval_through_a_harbor_server_runs_each_task_as_a_one_rollout_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service_client: Mock
) -> None:
    harbor = _FakeHarborServer({"passes": 1.0, "fails": 0.0, "ungraded": None})
    _install_fake_harbor(monkeypatch, harbor)
    tasks = [_task(tmp_path, name) for name in ("passes", "fails", "ungraded")]

    results = await run_eval(
        EvalConfig(
            model_name=MODEL_NAME,
            checkpoint_url="tinker://run/sampler_weights/final",
            harbor_server_url="http://127.0.0.1:8390",
            harbor_environment="daytona",
            harbor_agent="claude-code",
            max_turns=7,
            max_tokens=64,
            temperature=0.5,
            output_path=str(tmp_path / "results"),
        ),
        tasks,
    )

    assert [(r.task_name, r.reward, r.turns_used) for r in results] == [
        ("passes", 1.0, 1),
        ("fails", 0.0, 1),
        ("ungraded", 0.0, 0),
    ]
    assert [r.error for r in results[:2]] == [None, None]
    assert results[2].error is not None
    assert results[2].error.startswith("Only 0/1 rollouts of task ungraded finished")

    # Each task ran as its own one-rollout job with the configured agent and environment.
    assert sorted(payload["tasks"][0]["path"] for payload in harbor.submitted) == sorted(
        str(task.task_dir.resolve()) for task in tasks
    )
    for payload in harbor.submitted:
        assert payload["n_attempts"] == 1
        assert payload["environment"]["type"] == "daytona"
        (agent,) = payload["agents"]
        assert (agent["name"], agent["model_name"]) == ("claude-code", MODEL_NAME)
        assert agent["kwargs"] == {"max_turns": 7}

    # The jobs sampled the checkpoint through one relay session with the eval's settings.
    service_client.create_sampling_client.assert_awaited_once_with(
        model_path="tinker://run/sampler_weights/final", base_model=MODEL_NAME
    )
    (session,) = harbor.relay.sessions.values()
    assert session.key.sampling_client is service_client.create_sampling_client.return_value
    assert (session.key.max_tokens, session.key.temperature) == (64, 0.5)
    assert set(harbor.session_ids) == {session.session_id}

    results_dir = _results_dir(tmp_path / "results")
    summary = {
        line.split()[0]: line.split()[-1]
        for line in (results_dir / "asummary.txt").read_text().splitlines()
    }
    assert summary == {"passes": "PASS", "fails": "FAIL", "ungraded": "ERROR"}
    assert "Task: ungraded" in (results_dir / "aerr.txt").read_text()
    assert "Action:" in (results_dir / "passes.txt").read_text()
    assert not (results_dir / "ungraded.txt").exists()
    logged = json.loads((results_dir / "config.json").read_text())
    assert logged["harbor_server_url"] == "http://127.0.0.1:8390"


class _FakeHubApi:
    """Answers the Harbor Hub HTTP calls of an eval; every job's rollout gets reward 1."""

    def __init__(self, relay: _FakeRelay, task_requirements: list[dict[str, Any]]) -> None:
        self.relay = relay
        self.task_requirements = task_requirements
        self.preflights: list[dict[str, Any]] = []
        self.submitted: list[dict[str, Any]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/functions/v1/api/v1/")
        if path == "organizations/by-name/my-team":
            return httpx.Response(200, json={"id": "org-1", "viewer_role": "member"})
        if path == "secrets/preflight":
            self.preflights.append(json.loads(request.content))
            return httpx.Response(200, json={"task_requirements": self.task_requirements})
        if path == "sessions":
            session_id = request.url.params["session_id"]
            relay_url = f"https://relay.example/s/{session_id}"
            return httpx.Response(200, json={"session_id": session_id, "relay_url": relay_url})
        if path == "jobs/submit":
            self.submitted.append(json.loads(request.content))
            return httpx.Response(200, json={"job_id": f"job-{len(self.submitted)}"})
        if path == "rollouts":
            rollout_id = f"rollout-of-{request.url.params['job_ids']}"
            rollout = {"id": rollout_id, "rewards": {"reward": 1.0}}
            return httpx.Response(200, json={"items": [rollout]})
        # Polling a job: its rollout samples one model turn through the relay first.
        job_id = path.removeprefix("jobs/")
        session = self.relay.sessions[
            self.submitted[int(job_id.removeprefix("job-")) - 1]["session_id"]
        ]
        with capture(rollout_id=f"rollout-of-{job_id}"):
            await session.sample(tinker.ModelInput.from_ints([1]), 1, tinker.SamplingParams())
        return httpx.Response(200, json={"job": {"state": "finished"}})


def _install_fake_hub_api(
    monkeypatch: pytest.MonkeyPatch, task_requirements: list[dict[str, Any]]
) -> _FakeHubApi:
    """Send every Harbor Hub call of an eval to a fake API and its relay sessions to a fake relay."""
    hub_api = _FakeHubApi(_install_fake_relay(monkeypatch), task_requirements)
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    for module in (harbor_train, harbor_relay):
        monkeypatch.setattr(
            module,
            "HarborHub",
            lambda base_url, **kwargs: HarborHub(
                base_url, transport=httpx.MockTransport(hub_api), **kwargs
            ),
        )
    return hub_api


@pytest.mark.asyncio
async def test_run_eval_through_harbor_hub_runs_registry_tasks_in_the_organization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service_client: Mock
) -> None:
    hub_api = _install_fake_hub_api(monkeypatch, task_requirements=[])
    tasks = [_task(tmp_path, "task-0"), _task(tmp_path, "task-1")]

    results = await run_eval(
        EvalConfig(
            model_name=MODEL_NAME,
            harbor_hub=True,
            harbor_organization="my-team",
            output_path=str(tmp_path / "results"),
        ),
        tasks,
    )

    assert [(r.task_name, r.reward, r.turns_used, r.error) for r in results] == [
        ("task-0", 1.0, 1, None),
        ("task-1", 1.0, 1, None),
    ]
    service_client.create_sampling_client.assert_awaited_once_with(
        model_path=None, base_model=MODEL_NAME
    )
    names = [{"name": "my-org/task-0"}, {"name": "my-org/task-1"}]
    # One secrets check covers both tasks before any job is submitted.
    (preflight,) = hub_api.preflights
    assert preflight["organization_id"] == "org-1"
    assert preflight["config"]["tasks"] == names
    (session,) = hub_api.relay.sessions.values()
    assert session.key.harbor_server_url == HARBOR_HUB_URL
    assert sorted(job["config"]["tasks"][0]["name"] for job in hub_api.submitted) == [
        "my-org/task-0",
        "my-org/task-1",
    ]
    for job in hub_api.submitted:
        assert job["organization_id"] == "org-1"
        assert job["relay_inference"] is True
        assert job["session_id"] == session.session_id
        assert job["config"]["n_attempts"] == 1
        assert "environment" not in job["config"]


@pytest.mark.asyncio
async def test_hub_eval_stops_before_any_rollout_when_a_task_secret_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service_client: Mock
) -> None:
    hub_api = _install_fake_hub_api(
        monkeypatch, task_requirements=[{"env_var": "OPENAI_API_KEY", "configured": False}]
    )

    with pytest.raises(ValueError, match=r"^Harbor Hub has no secret for OPENAI_API_KEY\."):
        await run_eval(
            EvalConfig(model_name=MODEL_NAME, harbor_hub=True, output_path=str(tmp_path / "out")),
            [_task(tmp_path, "task-0")],
        )

    assert hub_api.submitted == []
    assert not (tmp_path / "out").exists()
    service_client.create_sampling_client.assert_not_called()


async def _unused_sandbox_factory(env_dir: Path, timeout: int) -> Any:
    raise AssertionError(f"no sandbox should be created for {env_dir} ({timeout}s)")


@pytest.mark.asyncio
@pytest.mark.parametrize("option", [*harbor_eval._DIRECT_MODE_OPTIONS, "sandbox_factory"])
@pytest.mark.parametrize("harbor_hub", [False, True], ids=["harbor server", "harbor hub"])
async def test_eval_through_harbor_rejects_each_direct_mode_option(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    service_client: Mock,
    option: str,
    harbor_hub: bool,
) -> None:
    config = EvalConfig(model_name=MODEL_NAME, output_path=str(tmp_path / "out"))
    if harbor_hub:
        _install_fake_hub_api(monkeypatch, task_requirements=[])
        config = chz.replace(config, harbor_hub=True)
    else:
        _install_fake_harbor(monkeypatch, _FakeHarborServer({"task-0": 1.0}))
        config = chz.replace(config, harbor_server_url="http://127.0.0.1:8390")
    sandbox_factory = None
    if option == "sandbox_factory":
        sandbox_factory = _unused_sandbox_factory
    else:
        config = chz.replace(config, **{option: 7})

    with pytest.raises(
        ValueError, match=f"^{option} cannot be set together with harbor_server_url or harbor_hub"
    ):
        await run_eval(config, [_task(tmp_path, "task-0")], sandbox_factory=sandbox_factory)

    assert not (tmp_path / "out").exists()
    service_client.create_sampling_client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option", "value"), [("harbor_environment", "daytona"), ("harbor_agent", "claude-code")]
)
async def test_eval_harbor_job_options_require_a_harbor_server(
    tmp_path: Path, service_client: Mock, option: str, value: str
) -> None:
    config = chz.replace(
        EvalConfig(model_name=MODEL_NAME, output_path=str(tmp_path / "out")), **{option: value}
    )

    with pytest.raises(
        ValueError, match=rf"^{option} only applies together with harbor_server_url"
    ):
        await run_eval(config, [_task(tmp_path, "task-0")], sandbox_factory=_unused_sandbox_factory)

    assert not (tmp_path / "out").exists()
    service_client.create_sampling_client.assert_not_called()


class _FakeSandbox:
    def __init__(self) -> None:
        self.cleanup = AsyncMock()


@pytest.mark.asyncio
async def test_run_eval_without_harbor_runs_each_task_in_its_own_sandbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service_client: Mock
) -> None:
    sandboxes: dict[Path, _FakeSandbox] = {}

    async def sandbox_factory(env_dir: Path, timeout: int) -> Any:
        assert timeout == 900
        if env_dir.parent.name == "no-image":
            raise RuntimeError("image build failed")
        sandbox = sandboxes[env_dir] = _FakeSandbox()
        return sandbox

    async def graded_rollout(policy: TinkerTokenCompleter, env: Mock) -> Trajectory:
        del policy
        if env.task_name == "crashes":
            raise RuntimeError("sandbox died")
        action = TokensWithLogprobs(tokens=[7], maybe_logprobs=[-0.5])
        turn = Transition(tinker.ModelInput.from_ints([1]), action, reward=0.0, episode_done=False)
        graded = Transition(
            tinker.ModelInput.from_ints([1, 7, 2]),
            action,
            reward=1.0,
            episode_done=True,
            metrics={"tests_passed": 1.0},
        )
        return Trajectory([turn, graded], final_ob=tinker.ModelInput.empty())

    monkeypatch.setattr(harbor_eval, "get_default_renderer", Mock())
    monkeypatch.setattr(harbor_eval, "HarborBashTool", Mock())
    monkeypatch.setattr(harbor_eval, "_initial_messages", lambda task, tool: task)
    monkeypatch.setattr(
        harbor_eval,
        "build_agent_tool_env",
        lambda initial_messages, **kwargs: Mock(task_name=initial_messages.task_name),
    )
    monkeypatch.setattr(harbor_eval, "do_single_rollout", graded_rollout)
    tasks = [_task(tmp_path, name) for name in ("passes", "crashes", "no-image")]

    results = await run_eval(
        EvalConfig(
            model_name=MODEL_NAME, sandbox_timeout=900, output_path=str(tmp_path / "results")
        ),
        tasks,
        sandbox_factory=sandbox_factory,
    )

    assert [(r.task_name, r.reward, r.turns_used, r.error) for r in results] == [
        ("passes", 1.0, 2, None),
        ("crashes", 0.0, 0, "sandbox died"),
        ("no-image", 0.0, 0, "image build failed"),
    ]
    assert results[0].reward_details == {"tests_passed": 1.0}
    # Every sandbox that was created is cleaned up, also the one whose rollout crashed.
    assert sorted(sandboxes) == sorted(
        task.task_dir / "environment" for task in tasks if task.task_name != "no-image"
    )
    for sandbox in sandboxes.values():
        sandbox.cleanup.assert_awaited_once_with()
    summary = (_results_dir(tmp_path / "results") / "asummary.txt").read_text().splitlines()
    assert sorted(line.split()[-1] for line in summary) == ["ERROR", "ERROR", "PASS"]


def _run_eval_module(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    """Run ``python -m tinker_cookbook.recipes.harbor_rl.eval <args>``."""
    assert harbor_eval.__file__ is not None
    monkeypatch.setattr(sys, "argv", [harbor_eval.__file__, *args])
    runpy.run_path(harbor_eval.__file__, run_name="__main__")


@pytest.mark.asyncio
async def test_run_eval_without_harbor_uses_the_factory_for_sandbox_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service_client: Mock
) -> None:
    backends: list[str] = []

    async def sandbox_factory(env_dir: Path, timeout: int) -> Any:
        raise RuntimeError("image build failed")

    def sandbox_factory_for(backend: str) -> Any:
        backends.append(backend)
        return sandbox_factory

    monkeypatch.setattr(harbor_eval, "sandbox_factory_for", sandbox_factory_for)
    monkeypatch.setattr(harbor_eval, "get_default_renderer", Mock())

    results = await run_eval(
        EvalConfig(
            model_name=MODEL_NAME, sandbox_backend="sail", output_path=str(tmp_path / "results")
        ),
        [_task(tmp_path, "task-0")],
    )

    assert backends == ["sail"]
    assert [r.error for r in results] == ["image build failed"]


def test_eval_module_evaluates_the_dataset_folder_and_prints_a_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    service_client: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del service_client
    dataset = str(tmp_path / "my-dataset")
    write_dataset(tmp_path / "my-dataset", ["passes", "fails", "ungraded"])
    harbor = _FakeHarborServer({"passes": 1.0, "fails": 0.0, "ungraded": None})
    _install_fake_harbor(monkeypatch, harbor)

    _run_eval_module(
        monkeypatch,
        f"dataset={dataset}",
        f"model_name={MODEL_NAME}",
        "harbor_server_url=http://127.0.0.1:8390",
        "harbor_agent=claude-code",
        "max_turns=7",
        f"output_path={tmp_path / 'results'}",
    )

    assert f"{dataset}: total=3 pass=1 fail=1 error=1 pass_rate=33.3%" in capsys.readouterr().out
    assert sorted(payload["tasks"][0]["path"] for payload in harbor.submitted) == sorted(
        str(task.task_dir.resolve()) for task in load_harbor_tasks(dataset)
    )
    for payload in harbor.submitted:
        (agent,) = payload["agents"]
        assert (agent["name"], agent["kwargs"]) == ("claude-code", {"max_turns": 7})


def test_eval_module_downloads_a_dataset_named_as_on_harbor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    service_client: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del service_client
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(harbor_env, "HARBOR_CACHE_DIR", tmp_path / "cache")
    hub = FakeDatasetClient()
    tasks = hub.add_hub_dataset(tmp_path / "cache", "my-org/my-dataset", ["passes", "fails"])
    install_fake_harbor_datasets(monkeypatch, hub, FakeDatasetClient())
    # The fake server rewards a job by its task folder, which Harbor names after a hash.
    harbor = _FakeHarborServer({"sha-of-passes": 1.0, "sha-of-fails": 0.0})
    _install_fake_harbor(monkeypatch, harbor)

    _run_eval_module(
        monkeypatch,
        "dataset=my-org/my-dataset",
        f"model_name={MODEL_NAME}",
        "harbor_server_url=http://127.0.0.1:8390",
        f"output_path={tmp_path / 'results'}",
    )

    assert "my-org/my-dataset: total=2 pass=1 fail=1 error=0 pass_rate=50.0%" in (
        capsys.readouterr().out
    )
    assert hub.downloaded == ["my-org/my-dataset"]
    assert sorted(payload["tasks"][0]["path"] for payload in harbor.submitted) == sorted(
        str(task.task_dir) for task in tasks
    )


def test_eval_module_requires_a_dataset(
    monkeypatch: pytest.MonkeyPatch, service_client: Mock
) -> None:
    with pytest.raises(
        chz.blueprint.MissingBlueprintArg,
        match=r"^Missing required arguments for parameter\(s\): dataset$",
    ):
        _run_eval_module(monkeypatch, f"model_name={MODEL_NAME}")

    service_client.create_sampling_client.assert_not_called()


def test_max_tasks_evaluates_that_many_of_the_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, service_client: Mock
) -> None:
    del service_client
    names = [f"task-{i}" for i in range(5)]
    dataset = str(tmp_path / "my-dataset")
    write_dataset(tmp_path / "my-dataset", names)
    harbor = _FakeHarborServer(dict.fromkeys(names, 1.0))
    _install_fake_harbor(monkeypatch, harbor)

    _run_eval_module(
        monkeypatch,
        f"dataset={dataset}",
        f"model_name={MODEL_NAME}",
        "harbor_server_url=http://127.0.0.1:8390",
        "max_tasks=2",
        f"output_path={tmp_path / 'results'}",
    )

    assert len(harbor.submitted) == 2


def test_print_summary_counts_passes_failures_and_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    results = [
        TaskResult("a", 1.0, {}, 3, 1.0),
        TaskResult("b", 0.0, {}, 3, 1.0),
        TaskResult("c", 0.0, {}, 0, 1.0, error="boom"),
        TaskResult("d", 1.0, {}, 3, 1.0),
    ]

    harbor_eval.print_summary("my-dataset", results)

    assert capsys.readouterr().out == (
        "my-dataset: total=4 pass=2 fail=1 error=1 pass_rate=50.0%\n"
    )

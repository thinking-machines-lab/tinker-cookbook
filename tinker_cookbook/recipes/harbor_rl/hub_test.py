import json
from collections.abc import Callable

import httpx
import pytest

from tinker_cookbook.recipes.harbor_rl import hub
from tinker_cookbook.recipes.harbor_rl.hub import HARBOR_HUB_URL, HarborHub


@pytest.fixture(autouse=True)
def full_request_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hub, "_budget", hub._RequestBudget())


def _hub(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> HarborHub:
    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    return HarborHub(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_relay_job_calls_reach_the_hub_api(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[httpx.Request] = []
    responses = {
        "POST /v1/sessions": {
            "session_id": "session-1",
            "relay_url": "https://relay.example/s/abc",
            "session_websocket_url": "wss://relay.example/s/abc/connect",
        },
        "POST /v1/jobs/submit": {"job_id": "job-1", "session_id": "session-1"},
        "GET /v1/jobs/job-1": {"job": {"id": "job-1", "state": "running"}},
        "POST /v1/jobs/job-1/cancel": {"job": {"id": "job-1", "state": "cancelling"}},
        "GET /v1/rollouts": {
            "items": [
                {"id": "rollout-1", "rewards": {"reward": 1}, "error_type": None},
                {"id": "rollout-2", "rewards": None, "error_type": "AgentTimeoutError"},
            ],
            "total": 2,
            "next_cursor": None,
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path.removeprefix(httpx.URL(HARBOR_HUB_URL).path)
        return httpx.Response(200, json=responses[f"{request.method} {path}"])

    async with _hub(monkeypatch, handler) as client:
        session = await client.sessions.create("session-1")
        job = await client.jobs.submit(
            {"tasks": [{"name": "org/task"}]}, relay_inference=True, session_id="session-1"
        )
        detail = await client.jobs.get(job.job_id)
        await client.jobs.cancel(job.job_id)
        page = await client.rollouts.list(job_ids=[job.job_id])

    assert session.relay_url == "https://relay.example/s/abc"
    assert detail.state == "running"
    assert [(r.id, r.rewards, r.error_type) for r in page.items] == [
        ("rollout-1", {"reward": 1.0}, None),
        ("rollout-2", None, "AgentTimeoutError"),
    ]
    assert page.next_page_token == ""

    create, submit, _, cancel, rollouts = requests
    assert str(create.url) == f"{HARBOR_HUB_URL}/v1/sessions?session_id=session-1"
    assert json.loads(submit.content) == {
        "config": {"tasks": [{"name": "org/task"}]},
        "relay_inference": True,
        "session_id": "session-1",
    }
    assert json.loads(cancel.content) == {"force": True}
    assert rollouts.url.params["job_ids"] == "job-1"
    assert "cursor" not in rollouts.url.params
    for request in requests:
        assert request.headers["Authorization"] == "Bearer sk-harbor-test"
        assert request.headers["Harbor-API-Version"].startswith("2026-")
        assert ("Idempotency-Key" in request.headers) == (request.method == "POST")
    assert submit.headers["Idempotency-Key"] != cancel.headers["Idempotency-Key"]


@pytest.mark.asyncio
async def test_jobs_go_to_the_organization_the_client_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []
    responses = {
        "GET": {"id": "org-1", "name": "my-team", "kind": "team", "viewer_role": "member"},
        "POST": {"job_id": "job-1"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=responses[request.method])

    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    transport = httpx.MockTransport(handler)
    async with HarborHub(transport=transport) as client:
        organization = await client.organizations.get("my-team")
    async with HarborHub(organization_id=organization.id, transport=transport) as client:
        await client.jobs.submit({}, relay_inference=True, session_id="session-1")

    lookup, submit = requests
    assert (organization.id, organization.viewer_role) == ("org-1", "member")
    assert str(lookup.url) == f"{HARBOR_HUB_URL}/v1/organizations/by-name/my-team"
    assert json.loads(submit.content)["organization_id"] == "org-1"


@pytest.mark.asyncio
async def test_secrets_preflight_reports_what_the_tasks_of_a_job_config_need(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "ok": False,
                "task_requirements": [
                    {
                        "env_var": "OPENAI_API_KEY",
                        "phase": "verifier",
                        "task_count": 1,
                        "sample_tasks": ["org/task"],
                        "configured": False,
                        "supplyable": True,
                        "detail": "configure this secret",
                    }
                ],
            },
        )

    monkeypatch.setenv("HARBOR_API_KEY", "sk-harbor-test")
    transport = httpx.MockTransport(handler)
    async with HarborHub(organization_id="org-1", transport=transport) as client:
        preflight = await client.secrets.preflight({"tasks": [{"name": "org/task"}]})

    (requirement,) = preflight.task_requirements
    assert (requirement.env_var, requirement.configured, requirement.sample_tasks) == (
        "OPENAI_API_KEY",
        False,
        ["org/task"],
    )
    (request,) = requests
    assert str(request.url) == f"{HARBOR_HUB_URL}/v1/secrets/preflight"
    assert json.loads(request.content) == {
        "config": {"tasks": [{"name": "org/task"}]},
        "organization_id": "org-1",
    }


@pytest.mark.asyncio
async def test_rollout_pages_follow_the_hub_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    cursors: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cursor = request.url.params.get("cursor")
        cursors.append(cursor)
        return httpx.Response(
            200,
            json={
                "items": [{"id": "rollout-2" if cursor else "rollout-1"}],
                "next_cursor": None if cursor else "page-2",
            },
        )

    async with _hub(monkeypatch, handler) as client:
        first = await client.rollouts.list(job_ids=["job-1"], page_token="")
        second = await client.rollouts.list(job_ids=["job-1"], page_token=first.next_page_token)

    assert cursors == [None, "page-2"]
    assert [first.items[0].id, second.items[0].id] == ["rollout-1", "rollout-2"]
    assert second.next_page_token == ""


@pytest.mark.asyncio
async def test_failed_call_reports_the_status_and_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "Unknown task org/task"})

    async with _hub(monkeypatch, handler) as client:
        with pytest.raises(RuntimeError, match=r"POST jobs/submit failed with HTTP 400.*org/task"):
            await client.jobs.submit({}, relay_inference=True, session_id="session-1")


@pytest.fixture
def retry_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []

    async def record(delay: float) -> None:
        waits.append(delay)

    monkeypatch.setattr(hub.asyncio, "sleep", record)
    return waits


@pytest.mark.asyncio
async def test_transient_failures_are_retried_with_the_same_idempotency_key(
    monkeypatch: pytest.MonkeyPatch, retry_waits: list[float]
) -> None:
    requests: list[httpx.Request] = []
    outcomes: list[httpx.Response | Exception] = [
        httpx.Response(503, text="unavailable"),
        httpx.ConnectError("connection reset"),
        httpx.Response(429, text="slow down"),
        httpx.Response(200, json={"job_id": "job-1"}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        outcome = outcomes[len(requests) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async with _hub(monkeypatch, handler) as client:
        job = await client.jobs.submit({}, relay_inference=True, session_id="session-1")

    assert job.job_id == "job-1"
    assert len(requests) == 4
    assert len({request.headers["Idempotency-Key"] for request in requests}) == 1
    assert retry_waits == [1, 2, 4]


@pytest.mark.asyncio
async def test_a_call_that_keeps_failing_raises_after_the_last_retry(
    monkeypatch: pytest.MonkeyPatch, retry_waits: list[float]
) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(503, text="unavailable")

    async with _hub(monkeypatch, handler) as client:
        with pytest.raises(RuntimeError, match=r"GET jobs/job-1 failed with HTTP 503"):
            await client.jobs.get("job-1")

    assert len(attempts) == 5
    assert retry_waits == [1, 2, 4, 8]


@pytest.mark.asyncio
async def test_a_rejected_call_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, retry_waits: list[float]
) -> None:
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(404, json={"detail": "Job not found"})

    async with _hub(monkeypatch, handler) as client:
        with pytest.raises(RuntimeError, match="HTTP 404"):
            await client.jobs.get("job-1")

    assert len(attempts) == 1
    assert retry_waits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("later_statuses", [[200], [401]], ids=["one-off", "invalid key"])
async def test_a_401_is_tried_once_more_before_it_is_reported(
    monkeypatch: pytest.MonkeyPatch, retry_waits: list[float], later_statuses: list[int]
) -> None:
    statuses = iter([401, *later_statuses])
    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        status = next(statuses)
        body = {"job": {"state": "running"}} if status == 200 else {"detail": "Invalid credentials"}
        return httpx.Response(status, json=body)

    async with _hub(monkeypatch, handler) as client:
        if later_statuses == [200]:
            assert (await client.jobs.get("job-1")).state == "running"
        else:
            with pytest.raises(RuntimeError, match=r"HTTP 401.*Invalid credentials"):
                await client.jobs.get("job-1")

    assert len(attempts) == 2
    assert retry_waits == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize(("retry_after", "wait"), [("7", 7), ("600", 60), ("soon", 1)])
async def test_a_429_waits_as_long_as_the_hub_asks(
    monkeypatch: pytest.MonkeyPatch, retry_waits: list[float], retry_after: str, wait: float
) -> None:
    responses = iter(
        [
            httpx.Response(429, headers={"Retry-After": retry_after}, text="slow down"),
            httpx.Response(200, json={"job": {"state": "running"}}),
        ]
    )

    async with _hub(monkeypatch, lambda request: next(responses)) as client:
        assert (await client.jobs.get("job-1")).state == "running"

    assert retry_waits == [wait]


@pytest.mark.asyncio
async def test_every_client_draws_on_one_request_budget(
    monkeypatch: pytest.MonkeyPatch, retry_waits: list[float]
) -> None:
    monkeypatch.setattr(hub, "_BURST_TOKENS", 12)
    monkeypatch.setattr(hub, "_TOKENS_PER_MINUTE", 60)
    monkeypatch.setattr(hub.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(hub, "_budget", hub._RequestBudget())
    responses = {
        "POST": {"job_id": "job-1"},
        "GET": {"job": {"state": "running"}},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses[request.method])

    async with _hub(monkeypatch, handler) as submitting, _hub(monkeypatch, handler) as polling:
        await submitting.jobs.submit({}, relay_inference=True, session_id="session-1")
        await polling.jobs.get("job-1")
        await polling.jobs.get("job-1")
        assert retry_waits == []
        await polling.jobs.get("job-1")
        await submitting.jobs.submit({}, relay_inference=True, session_id="session-1")

    # One token a second: the third poll is a token short, and the submit after it eleven.
    assert retry_waits == [1, 11]


def test_harbor_hub_needs_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HARBOR_API_KEY", raising=False)

    with pytest.raises(ValueError, match="HARBOR_API_KEY"):
        HarborHub()

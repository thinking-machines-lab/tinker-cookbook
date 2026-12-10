"""The Harbor Hub API calls relay training makes, shaped like ``harbor.AsyncHarbor``'s."""

from __future__ import annotations

import asyncio
import os
import time
from urllib.parse import quote
from uuid import uuid4

import httpx
from pydantic import BaseModel

HARBOR_HUB_URL = "https://api.harborframework.com/functions/v1/api"
# Harbor Hub keeps serving each dated API version, so this moves only when these calls do.
_API_VERSION = "2026-12-07.websocket-trial-summary-relay-url"
# Seconds to wait before each retry of a call that failed in transit or with 429 or 5xx.
_RETRY_DELAYS = (1, 2, 4, 8)
# Longest wait a 429's Retry-After can ask for.
_MAX_RETRY_AFTER = 60
# Harbor Hub gives each API key 600 request tokens a minute. Submitting a job takes 10 and
# any other call 1. This process spends below that, with a smaller burst, so that many jobs
# polling at once slow down instead of being refused.
_TOKENS_PER_MINUTE = 540
_BURST_TOKENS = 270
_SUBMIT_TOKENS = 10


class _RequestBudget:
    """The Harbor Hub request tokens every client in this process shares."""

    def __init__(self) -> None:
        self._tokens = float(_BURST_TOKENS)
        self._updated = time.monotonic()

    async def take(self, tokens: int) -> None:
        """Wait until ``tokens`` are available. Callers are served in the order they ask."""
        now = time.monotonic()
        refilled = (now - self._updated) * _TOKENS_PER_MINUTE / 60
        self._tokens = min(_BURST_TOKENS, self._tokens + refilled) - tokens
        self._updated = now
        if self._tokens < 0:
            # The balance is owed to this caller and those before it.
            await asyncio.sleep(-self._tokens * 60 / _TOKENS_PER_MINUTE)


_budget = _RequestBudget()


def _retry_after(response: httpx.Response) -> float:
    try:
        return min(float(response.headers.get("Retry-After", 0)), _MAX_RETRY_AFTER)
    except ValueError:
        return 0


def hub_api_key() -> str:
    api_key = os.getenv("HARBOR_API_KEY")
    if not api_key:
        raise ValueError(
            "harbor_hub needs HARBOR_API_KEY set to a Harbor Hub API key "
            "(https://hub.harborframework.com)."
        )
    return api_key


class HubOrganization(BaseModel):
    id: str
    # The caller's role in the organization; None when the caller is not a member.
    viewer_role: str | None = None


class HubSession(BaseModel):
    session_id: str
    # Session-scoped address the connector attaches to.
    relay_url: str


class HubJob(BaseModel):
    job_id: str


class HubJobDetail(BaseModel):
    state: str


class HubRollout(BaseModel):
    id: str
    rewards: dict[str, float | None] | None = None
    error_type: str | None = None


class HubRolloutPage(BaseModel):
    items: list[HubRollout]
    next_cursor: str | None = None

    @property
    def next_page_token(self) -> str:
        return self.next_cursor or ""


class HubTaskRequirement(BaseModel):
    env_var: str
    # Whether Harbor Hub holds a secret it can give the tasks for this variable.
    configured: bool
    # False for a reserved name that Harbor Hub never passes to a task.
    supplyable: bool = True
    sample_tasks: list[str] = []


class HubSecretPreflight(BaseModel):
    task_requirements: list[HubTaskRequirement] = []


class HarborHub:
    def __init__(
        self,
        base_url: str = HARBOR_HUB_URL,
        *,
        organization_id: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        # The organization that owns submitted jobs; None is the caller's personal workspace.
        self.organization_id = organization_id
        self._http = httpx.AsyncClient(
            base_url=f"{base_url.rstrip('/')}/v1/",
            headers={
                "Authorization": f"Bearer {hub_api_key()}",
                "Harbor-API-Version": _API_VERSION,
            },
            timeout=60,
            transport=transport,
        )
        self.organizations = _Organizations(self)
        self.sessions = _Sessions(self)
        self.jobs = _Jobs(self)
        self.secrets = _Secrets(self)
        self.rollouts = _Rollouts(self)

    async def __aenter__(self) -> HarborHub:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self._http.aclose()

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str | list[str]] | None = None,
        body: dict[str, object] | None = None,
    ) -> dict[str, object]:
        # Harbor Hub requires a key on every write. Retries reuse it, so a write that did
        # land is not repeated.
        headers = {"Idempotency-Key": str(uuid4())} if method == "POST" else None
        tokens = _SUBMIT_TOKENS if path == "jobs/submit" else 1
        delays = iter(_RETRY_DELAYS)
        unauthorized = False
        while True:
            delay = next(delays, None)
            await _budget.take(tokens)
            try:
                response = await self._http.request(
                    method, path, params=params, json=body, headers=headers
                )
            except httpx.TransportError as error:
                if delay is None:
                    raise RuntimeError(f"Harbor Hub {method} {path} failed: {error!r}") from error
            else:
                transient = response.status_code == 429 or response.status_code >= 500
                # Harbor Hub has answered a valid key with a single 401, so the first one
                # is tried again and only the second is reported.
                if response.status_code == 401 and not unauthorized:
                    unauthorized = transient = True
                if delay is None or not transient:
                    if response.is_error:
                        raise RuntimeError(
                            f"Harbor Hub {method} {path} failed with HTTP "
                            f"{response.status_code}: {response.text}"
                        )
                    return response.json()
                delay = max(delay, _retry_after(response))
            await asyncio.sleep(delay)


class _Organizations:
    def __init__(self, client: HarborHub) -> None:
        self._client = client

    async def get(self, name: str) -> HubOrganization:
        return HubOrganization.model_validate(
            await self._client.request("GET", f"organizations/by-name/{quote(name, safe='')}")
        )


class _Sessions:
    def __init__(self, client: HarborHub) -> None:
        self._client = client

    async def create(self, session_id: str) -> HubSession:
        """Register ``session_id``, or return it if this user already has it."""
        return HubSession.model_validate(
            await self._client.request("POST", "sessions", params={"session_id": session_id})
        )


class _Jobs:
    def __init__(self, client: HarborHub) -> None:
        self._client = client

    async def submit(
        self, config: dict[str, object], *, relay_inference: bool, session_id: str
    ) -> HubJob:
        body: dict[str, object] = {
            "config": config,
            "relay_inference": relay_inference,
            "session_id": session_id,
        }
        if self._client.organization_id is not None:
            body["organization_id"] = self._client.organization_id
        return HubJob.model_validate(await self._client.request("POST", "jobs/submit", body=body))

    async def get(self, job_id: str) -> HubJobDetail:
        return HubJobDetail.model_validate(
            (await self._client.request("GET", f"jobs/{job_id}"))["job"]
        )

    async def cancel(self, job_id: str) -> None:
        await self._client.request("POST", f"jobs/{job_id}/cancel", body={"force": True})


class _Secrets:
    def __init__(self, client: HarborHub) -> None:
        self._client = client

    async def preflight(self, config: dict[str, object]) -> HubSecretPreflight:
        """Report the secrets the tasks of a job ``config`` need, without creating a job."""
        body: dict[str, object] = {"config": config}
        if self._client.organization_id is not None:
            body["organization_id"] = self._client.organization_id
        return HubSecretPreflight.model_validate(
            await self._client.request("POST", "secrets/preflight", body=body)
        )


class _Rollouts:
    def __init__(self, client: HarborHub) -> None:
        self._client = client

    async def list(self, *, job_ids: list[str], page_token: str = "") -> HubRolloutPage:
        params: dict[str, str | list[str]] = {"job_ids": job_ids}
        if page_token:
            params["cursor"] = page_token
        return HubRolloutPage.model_validate(
            await self._client.request("GET", "rollouts", params=params)
        )

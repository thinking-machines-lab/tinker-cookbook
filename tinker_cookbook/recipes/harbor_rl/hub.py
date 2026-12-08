"""The Harbor Hub API calls relay training makes, shaped like ``harbor.AsyncHarbor``'s."""

from __future__ import annotations

import os
from uuid import uuid4

import httpx
from pydantic import BaseModel

HARBOR_HUB_URL = "https://api.harborframework.com/functions/v1/api"
# Harbor Hub keeps serving each dated API version, so this moves only when these calls do.
_API_VERSION = "2026-12-07.websocket-trial-summary-relay-url"


def hub_api_key() -> str:
    api_key = os.getenv("HARBOR_API_KEY")
    if not api_key:
        raise ValueError(
            "harbor_hub needs HARBOR_API_KEY set to a Harbor Hub API key "
            "(https://hub.harborframework.com)."
        )
    return api_key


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


class HarborHub:
    def __init__(
        self,
        base_url: str = HARBOR_HUB_URL,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=f"{base_url.rstrip('/')}/v1/",
            headers={
                "Authorization": f"Bearer {hub_api_key()}",
                "Harbor-API-Version": _API_VERSION,
            },
            timeout=60,
            transport=transport,
        )
        self.sessions = _Sessions(self)
        self.jobs = _Jobs(self)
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
        response = await self._http.request(
            method,
            path,
            params=params,
            json=body,
            # Harbor Hub requires a key on every write; each call here is a new operation.
            headers={"Idempotency-Key": str(uuid4())} if method == "POST" else None,
        )
        if response.is_error:
            raise RuntimeError(
                f"Harbor Hub {method} {path} failed with HTTP {response.status_code}: "
                f"{response.text}"
            )
        return response.json()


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
        return HubJob.model_validate(
            await self._client.request(
                "POST",
                "jobs/submit",
                body={
                    "config": config,
                    "relay_inference": relay_inference,
                    "session_id": session_id,
                },
            )
        )

    async def get(self, job_id: str) -> HubJobDetail:
        return HubJobDetail.model_validate(
            (await self._client.request("GET", f"jobs/{job_id}"))["job"]
        )

    async def cancel(self, job_id: str) -> None:
        await self._client.request("POST", f"jobs/{job_id}/cancel", body={"force": True})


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

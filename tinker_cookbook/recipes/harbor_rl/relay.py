"""Relay sessions that let Harbor server jobs sample from the model being trained.

A ``RelaySession`` is one local capture proxy plus one connector to a Harbor server's
relay. ``RelayPool`` shares a session between the rollout groups that sample the same
policy through the same server, and closes it when the last of them finishes.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections import defaultdict
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from uuid import uuid4
from weakref import WeakKeyDictionary

import tinker
from aiohttp import web

from tinker_cookbook.capture import current_scope
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.recipes.harbor_rl.hub import HarborHub
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.rl.types import Trajectory, Transition
from tinker_cookbook.tokenizer_utils import get_tokenizer

if TYPE_CHECKING:
    from harbor.server.models import RolloutSummary  # pyright: ignore[reportMissingImports]

    from tinker_cookbook.capture.proxy.app import SampleResponseLike

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT = 30


class RelayError(RuntimeError):
    """The relay connector could not connect, or stopped while jobs were using it."""


class IncompleteRolloutError(ValueError):
    """Harbor graded a rollout with no reward, or none of its turns reached the relay."""


@dataclass(frozen=True)
class RelayKey:
    """Everything that decides which relay session a rollout group can share.

    The training loop wraps one sampling client in a new completer for each group, so the
    key holds the client and its sampling settings rather than the completer.
    """

    sampling_client: tinker.SamplingClient
    max_tokens: int
    temperature: float
    harbor_server_url: str
    model_name: str
    renderer_name: str
    harbor_hub: bool = False


class RelaySession:
    """One capture proxy and one Harbor connector, sampling one policy for its jobs."""

    def __init__(self, key: RelayKey):
        self.key = key
        self.session_id = str(uuid4())
        self.turns: dict[str, list[Transition]] = defaultdict(list)
        self._runner: web.AppRunner | None = None
        self._connector: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the proxy and connect to the Harbor server's relay.

        Raises ``RelayError`` if the connector fails or does not connect in time. Call
        ``close()`` afterwards either way.
        """
        from tinker_cookbook.capture.proxy.app import ProxyDeps, make_app
        from tinker_cookbook.recipes.harbor_rl.connector import Connector

        key = self.key
        relay_url, api_version = await self._relay_address()
        renderer = get_renderer(
            key.renderer_name, get_tokenizer(key.model_name), model_name=key.model_name
        )
        self._runner = web.AppRunner(make_app(ProxyDeps(renderer, self, key.model_name)))
        await self._runner.setup()
        await web.TCPSite(self._runner, "127.0.0.1", 0).start()
        port = self._runner.addresses[0][1]
        connector = Connector(
            relay_url,
            f"http://127.0.0.1:{port}",
            session_id=self.session_id,
            api_key=os.getenv("HARBOR_API_KEY"),
            api_version=api_version,
        )
        running = self._connector = asyncio.create_task(connector.run())
        connected = asyncio.create_task(connector.ready.wait())
        try:
            await asyncio.wait(
                {connected, running}, timeout=CONNECT_TIMEOUT, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            connected.cancel()
        if running.done():
            raise self._error("failed to connect")
        if not connector.ready.is_set():
            raise self._error(f"did not connect within {CONNECT_TIMEOUT}s")

    async def _relay_address(self) -> tuple[str, str | None]:
        """Return the URL the connector attaches to and the API version it sends."""
        key = self.key
        if key.harbor_hub:
            # Harbor Hub's relay is a separate service that only admits registered sessions
            # and does not read the API version.
            try:
                async with HarborHub(key.harbor_server_url) as client:
                    return (await client.sessions.create(self.session_id)).relay_url, None
            except (RuntimeError, ValueError) as error:
                raise RelayError(
                    f"Harbor Hub at {key.harbor_server_url} did not register the relay "
                    f"session: {error}"
                ) from error
        from harbor.constants import HARBOR_API_VERSION  # pyright: ignore[reportMissingImports]

        # The version AsyncHarbor sends; a Harbor server rejects any other.
        return key.harbor_server_url, HARBOR_API_VERSION

    async def close(self) -> None:
        """Stop the connector, then the proxy. Safe to call again or after a failed start."""
        connector, self._connector = self._connector, None
        runner, self._runner = self._runner, None
        if connector is not None:
            connector.cancel()
            await asyncio.gather(connector, return_exceptions=True)
        if runner is not None:
            await runner.cleanup()

    @property
    def disconnected(self) -> bool:
        """Whether the connector stopped on its own; it does not reconnect after that."""
        return self._connector is not None and self._connector.done()

    async def wait(self, timeout: float) -> None:
        """Wait ``timeout`` seconds, or raise ``RelayError`` as soon as the connector stops."""
        assert self._connector is not None, "wait() needs a started session"
        done, _ = await asyncio.wait({self._connector}, timeout=timeout)
        if done:
            raise self._error("stopped while jobs were running")

    def _error(self, what: str) -> RelayError:
        connector = self._connector
        cause = connector.exception() if connector is not None and connector.done() else None
        error = RelayError(
            f"Harbor relay connector for {self.key.harbor_server_url} {what}"
            + (f": {cause!r}" if cause is not None else "")
        )
        error.__cause__ = cause
        return error

    async def sample(
        self, prompt: tinker.ModelInput, num_samples: int, sampling_params: tinker.SamplingParams
    ) -> SampleResponseLike:
        rollout_id = current_scope().get("rollout_id")
        if not isinstance(rollout_id, str):
            raise ValueError("Inference request is missing its Harbor rollout ID")
        key = self.key
        params = sampling_params.model_copy(
            update={
                "max_tokens": min(sampling_params.max_tokens or key.max_tokens, key.max_tokens),
                "temperature": key.temperature,
            }
        )
        response = await key.sampling_client.sample(prompt, num_samples, params)
        action = TokensWithLogprobs.from_sample_response(response)
        self.turns[rollout_id].append(Transition(prompt, action, reward=0, episode_done=False))
        # Pyright cannot match the SDK's cached tokens property to the proxy protocol.
        return cast("SampleResponseLike", response)

    def finish_rollout(self, rollout: RolloutSummary) -> tuple[Trajectory, float]:
        """Return the rollout's captured trajectory and Harbor's reward for the episode."""
        reward = (rollout.rewards or {}).get("reward")
        turns = self.turns.pop(str(rollout.id), [])
        if reward is None or not turns:
            raise IncompleteRolloutError(
                f"Incomplete Harbor rollout {rollout.id}: error_type={rollout.error_type}, "
                f"reward_present={reward is not None}, captured_turns={len(turns)}"
            )
        turns[-1].episode_done = True
        logger.info("Harbor rollout %s: reward=%s, samples=%d", rollout.id, reward, len(turns))
        return Trajectory(turns, final_ob=tinker.ModelInput.empty()), float(reward)

    def discard_rollouts(self, rollouts: Iterable[RolloutSummary]) -> None:
        """Drop the captured turns of rollouts that will not be trained on."""
        for rollout in rollouts:
            self.turns.pop(str(rollout.id), None)


@dataclass
class _Entry:
    session: RelaySession
    started: asyncio.Task[None]
    users: int = 0

    @property
    def broken(self) -> bool:
        """Whether startup failed or the connector stopped, so no new group should join."""
        failed_to_start = self.started.done() and self.started.exception() is not None
        return failed_to_start or self.session.disconnected


class RelayPool:
    """Hand out one running ``RelaySession`` per ``RelayKey``, closed after its last user."""

    def __init__(self) -> None:
        self._entries: dict[RelayKey, _Entry] = {}

    @asynccontextmanager
    async def acquire(self, key: RelayKey) -> AsyncIterator[RelaySession]:
        """Share the session for ``key``, starting it for the first of its concurrent users.

        A startup failure is raised to every group waiting on that session. A session whose
        connector has stopped is replaced for the next group that asks.
        """
        entry = self._entries.get(key)
        if entry is None or entry.broken:
            session = RelaySession(key)
            entry = self._entries[key] = _Entry(session, asyncio.create_task(session.start()))
        entry.users += 1
        try:
            # Shielded so that cancelling one group leaves startup running for the others.
            await asyncio.shield(entry.started)
            yield entry.session
        finally:
            entry.users -= 1
            if entry.users == 0:
                if self._entries.get(key) is entry:
                    del self._entries[key]
                await _close(entry)


async def _close(entry: _Entry) -> None:
    entry.started.cancel()
    await asyncio.gather(entry.started, return_exceptions=True)
    await entry.session.close()


_pools: WeakKeyDictionary[asyncio.AbstractEventLoop, RelayPool] = WeakKeyDictionary()


def relay_pool() -> RelayPool:
    """Return the running event loop's pool, created the first time a group asks for it."""
    loop = asyncio.get_running_loop()
    pool = _pools.get(loop)
    if pool is None:
        pool = _pools[loop] = RelayPool()
    return pool

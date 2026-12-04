"""Offline separate verification for Harbor tasks with one text artifact."""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from tinker_cookbook.renderers.base import Message
from tinker_cookbook.sandbox.modal_sandbox import ModalSandbox

MAX_ARTIFACT_BYTES = 1024 * 1024
REWARD_ROOT = "/logs/verifier"


class HarborGradingError(RuntimeError):
    """The verifier could not produce a usable reward."""


@dataclass(frozen=True)
class SeparateVerifierConfig:
    agent_image: str
    verifier_image: str
    artifact: PurePosixPath
    timeout: int

    @classmethod
    def from_task_config(cls, config: dict[str, object]) -> SeparateVerifierConfig | None:
        verifier = config.get("verifier")
        if not isinstance(verifier, dict):
            return None
        mode = verifier.get("environment_mode")
        if mode in (None, "shared") and "environment" not in verifier:
            return None
        if mode not in (None, "separate"):
            raise ValueError("Unsupported Harbor verifier environment mode")
        if config.get("steps") or verifier.get("collect"):
            raise ValueError(
                "Separate Harbor verifier supports single-step tasks without collectors"
            )
        if verifier.get("env") or verifier.get("user") is not None:
            raise ValueError(
                "Separate Harbor verifier does not support custom verifier env or user"
            )
        artifacts = config.get("artifacts")
        if (
            not isinstance(artifacts, list)
            or len(artifacts) != 1
            or not isinstance(artifacts[0], str)
        ):
            raise ValueError("Separate Harbor verifier requires one declared artifact path")
        raw_path = artifacts[0]
        artifact = PurePosixPath(raw_path)
        if not raw_path.startswith("/app/") or str(artifact) != raw_path or ".." in artifact.parts:
            raise ValueError(
                "Separate Harbor verifier requires an absolute artifact path under /app"
            )
        agent_environment = config.get("environment")
        verifier_environment = verifier.get("environment", agent_environment)
        timeout = verifier.get("timeout_sec", 600)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Harbor verifier timeout must be positive and finite")
        return cls(
            agent_image=_pinned_image(agent_environment),
            verifier_image=_pinned_image(verifier_environment),
            artifact=artifact,
            timeout=math.ceil(timeout),
        )


def _pinned_image(environment: object) -> str:
    image = environment.get("docker_image") if isinstance(environment, dict) else None
    if not isinstance(image, str) or not re.fullmatch(r"[^\s]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("Separate Harbor verification requires digest-pinned images")
    return image


async def create_agent(config: SeparateVerifierConfig, timeout: int) -> ModalSandbox:
    import modal

    return await ModalSandbox.create(
        image=modal.Image.from_registry(config.agent_image), timeout=timeout, block_network=True
    )


async def create_verifier(image_ref: str, timeout: int) -> ModalSandbox:
    import modal

    return await ModalSandbox.create(
        image=modal.Image.from_registry(image_ref), timeout=timeout + 30, block_network=True
    )


@dataclass
class SeparateHarborReward:
    sandbox: ModalSandbox
    config: SeparateVerifierConfig

    async def __call__(self, history: list[Message]) -> tuple[float, dict[str, float]]:
        path = str(self.config.artifact)
        try:
            async with asyncio.timeout(30):
                submission = await self.sandbox.read_artifact(path, MAX_ARTIFACT_BYTES)
            submission.decode("utf-8")
        finally:
            await self.sandbox.cleanup()

        verifier = await create_verifier(self.config.verifier_image, self.config.timeout)
        try:
            created = await verifier.run_command(f"mkdir -p {REWARD_ROOT}", workdir="/")
            if created.exit_code != 0:
                raise HarborGradingError("could not create Harbor reward directory")
            copied = await verifier.write_file(path, submission)
            if copied.exit_code != 0:
                raise HarborGradingError("could not copy Harbor submission to verifier")
            result = await verifier.run_command(
                "bash /tests/test.sh", workdir="/root", timeout=self.config.timeout
            )
            if result.exit_code < 0:
                raise HarborGradingError("Harbor verifier command failed")
            reward = await _read_reward(verifier)
        finally:
            await verifier.cleanup()
        return reward, {"reward": reward, "test_passed": float(reward > 0)}


async def _read_reward(sandbox: ModalSandbox) -> float:
    text = await sandbox.read_file(f"{REWARD_ROOT}/reward.txt")
    try:
        if text.exit_code == 0:
            reward = float(text.stdout.strip())
        else:
            result = await sandbox.read_file(f"{REWARD_ROOT}/reward.json")
            if result.exit_code != 0:
                raise HarborGradingError("missing reward file from Harbor verifier")
            data = json.loads(result.stdout)
            reward = data.get("reward") if isinstance(data, dict) else None
            if isinstance(reward, bool) or not isinstance(reward, (int, float)):
                raise ValueError("reward must be numeric")
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")
    except (ValueError, OverflowError) as exc:
        raise HarborGradingError("invalid reward from Harbor verifier") from exc
    return float(reward)

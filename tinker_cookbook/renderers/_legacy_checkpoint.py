"""Checkpoint helpers of the deprecated renderer API, which store renderer names.

Use ``tinker_cookbook.checkpoint_utils.resolve_renderer`` instead.
"""

import logging

import tinker

from tinker_cookbook.renderers import _legacy_model_info as model_info

logger = logging.getLogger(__name__)

RENDERER_NAME_METADATA_KEY = "renderer_name"


def add_renderer_name_to_user_metadata(
    user_metadata: dict[str, str], renderer_name: str | None
) -> None:
    """Attach renderer name to training-run metadata when available.

    Args:
        user_metadata (dict[str, str]): Mutable metadata dict to update
            in-place.
        renderer_name (str | None): Renderer name to store, or ``None``
            to skip.
    """
    if renderer_name:
        user_metadata[RENDERER_NAME_METADATA_KEY] = renderer_name


def _handle_checkpoint_renderer_check_result(
    checkpoint_path: str,
    expected_renderer_name: str,
    checkpoint_renderer_name: str | None,
) -> None:
    if checkpoint_renderer_name is None:
        logger.info("Checkpoint %s has no renderer metadata.", checkpoint_path)
    elif checkpoint_renderer_name != expected_renderer_name:
        logger.warning(
            "Renderer mismatch for checkpoint %s: checkpoint=%s current=%s",
            checkpoint_path,
            checkpoint_renderer_name,
            expected_renderer_name,
        )
    else:
        logger.info(
            "Renderer metadata matches for checkpoint %s: %s",
            checkpoint_path,
            expected_renderer_name,
        )
    return None


def get_renderer_name_from_checkpoint(
    service_client: tinker.ServiceClient, checkpoint_path: str
) -> str | None:
    """Read renderer_name metadata from the training run referenced by a checkpoint path.

    Args:
        service_client (tinker.ServiceClient): Tinker service client for
            API access.
        checkpoint_path (str): Tinker checkpoint path
            (e.g. ``"tinker://run-id/sampler_weights/final"``).

    Returns:
        str | None: The renderer name if present in the run metadata,
            otherwise ``None``.
    """
    try:
        rest_client = service_client.create_rest_client()
        training_run = rest_client.get_training_run_by_tinker_path(checkpoint_path).result()
        return (training_run.user_metadata or {}).get(RENDERER_NAME_METADATA_KEY)
    except (tinker.TinkerError, ValueError) as e:
        logger.warning(
            "Could not fetch renderer metadata for checkpoint %s: %s",
            checkpoint_path,
            e,
        )
        return None


async def get_renderer_name_from_checkpoint_async(
    service_client: tinker.ServiceClient, checkpoint_path: str
) -> str | None:
    """Async version of :func:`get_renderer_name_from_checkpoint`.

    Args:
        service_client (tinker.ServiceClient): Tinker service client for
            API access.
        checkpoint_path (str): Tinker checkpoint path.

    Returns:
        str | None: The renderer name if present, otherwise ``None``.
    """
    try:
        rest_client = service_client.create_rest_client()
        training_run = await rest_client.get_training_run_by_tinker_path(checkpoint_path)
        return (training_run.user_metadata or {}).get(RENDERER_NAME_METADATA_KEY)
    except (tinker.TinkerError, ValueError) as e:
        logger.warning(
            "Could not fetch renderer metadata for checkpoint %s: %s",
            checkpoint_path,
            e,
        )
        return None


def resolve_renderer_name_from_checkpoint_or_default(
    *,
    model_name: str,
    explicit_renderer_name: str | None,
    load_checkpoint_path: str | None,
    base_url: str | None = None,
) -> str:
    """Resolve renderer name for training/eval setup.

    Precedence:
        1. ``explicit_renderer_name``, if provided.
        2. Renderer metadata from ``load_checkpoint_path``, if available.
        3. Recommended renderer for ``model_name``.

    Args:
        model_name (str): HuggingFace model identifier.
        explicit_renderer_name (str | None): User-specified renderer, or
            ``None`` to auto-detect.
        load_checkpoint_path (str | None): Tinker checkpoint path to read
            renderer metadata from, or ``None``.
        base_url (str | None): Custom Tinker service URL. Defaults to the
            standard endpoint.

    Returns:
        str: Resolved renderer name.
    """
    if explicit_renderer_name is not None:
        return explicit_renderer_name

    if load_checkpoint_path is not None:
        service_client = tinker.ServiceClient(base_url=base_url)
        renderer_name = get_renderer_name_from_checkpoint(service_client, load_checkpoint_path)
        if renderer_name is not None:
            logger.info(
                "Using renderer from checkpoint metadata for %s: %s",
                load_checkpoint_path,
                renderer_name,
            )
            return renderer_name

    return model_info.get_recommended_renderer_name(model_name)


async def resolve_renderer_name_from_checkpoint_or_default_async(
    *,
    model_name: str,
    explicit_renderer_name: str | None,
    load_checkpoint_path: str | None,
    base_url: str | None = None,
) -> str:
    """Async version of :func:`resolve_renderer_name_from_checkpoint_or_default`.

    Args:
        model_name (str): HuggingFace model identifier.
        explicit_renderer_name (str | None): User-specified renderer, or
            ``None`` to auto-detect.
        load_checkpoint_path (str | None): Tinker checkpoint path to read
            renderer metadata from, or ``None``.
        base_url (str | None): Custom Tinker service URL.

    Returns:
        str: Resolved renderer name.
    """
    if explicit_renderer_name is not None:
        return explicit_renderer_name

    if load_checkpoint_path is not None:
        service_client = tinker.ServiceClient(base_url=base_url)
        renderer_name = await get_renderer_name_from_checkpoint_async(
            service_client, load_checkpoint_path
        )
        if renderer_name is not None:
            logger.info(
                "Using renderer from checkpoint metadata for %s: %s",
                load_checkpoint_path,
                renderer_name,
            )
            return renderer_name

    return model_info.get_recommended_renderer_name(model_name)


def check_renderer_name_for_checkpoint(
    service_client: tinker.ServiceClient,
    checkpoint_path: str,
    expected_renderer_name: str | None,
) -> None:
    """Inspect a checkpoint's training run metadata and compare renderer name.

    Logs info if the renderer matches or metadata is missing, and logs a
    warning on mismatch. No-ops if ``expected_renderer_name`` is ``None``.

    Args:
        service_client (tinker.ServiceClient): Tinker service client.
        checkpoint_path (str): Tinker checkpoint path.
        expected_renderer_name (str | None): Expected renderer name, or
            ``None`` to skip the check.
    """
    if expected_renderer_name is None:
        return None

    checkpoint_renderer_name = get_renderer_name_from_checkpoint(service_client, checkpoint_path)

    _handle_checkpoint_renderer_check_result(
        checkpoint_path, expected_renderer_name, checkpoint_renderer_name
    )
    return None


async def check_renderer_name_for_checkpoint_async(
    service_client: tinker.ServiceClient,
    checkpoint_path: str,
    expected_renderer_name: str | None,
) -> None:
    """Async version of :func:`check_renderer_name_for_checkpoint`.

    Compares an expected renderer with renderer metadata attached to a
    checkpoint's training run.

    - If ``expected_renderer_name`` is ``None``, returns immediately.
    - Logs info if metadata is missing or matches.
    - Logs warning if the checkpoint renderer differs from expected.

    Args:
        service_client (tinker.ServiceClient): Tinker service client.
        checkpoint_path (str): Tinker checkpoint path.
        expected_renderer_name (str | None): Expected renderer name, or
            ``None`` to skip the check.
    """
    if expected_renderer_name is None:
        return None

    checkpoint_renderer_name = await get_renderer_name_from_checkpoint_async(
        service_client, checkpoint_path
    )

    _handle_checkpoint_renderer_check_result(
        checkpoint_path, expected_renderer_name, checkpoint_renderer_name
    )
    return None

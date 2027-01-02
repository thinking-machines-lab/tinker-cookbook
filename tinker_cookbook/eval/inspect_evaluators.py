import asyncio
import logging
import weakref

import chz
import tinker
from inspect_ai import Tasks, eval_async
from inspect_ai.model import GenerateConfig as InspectAIGenerateConfig
from inspect_ai.model import Model as InspectAIModel
from tml_renderers.renderer import Renderer

from tinker_cookbook import cli_utils
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
from tinker_cookbook.eval.inspect_utils import InspectAPIFromTinkerSampling
from tinker_cookbook.exceptions import ConfigurationError

# Set up logger
logger = logging.getLogger(__name__)

# inspect_ai allows one eval_async call at a time per process and raises on a
# second. Evaluations can overlap (async RL runs one per evaluated step), so
# they take turns. Asyncio locks belong to one event loop, hence one per loop.
_eval_async_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


def _eval_async_lock() -> asyncio.Lock:
    return _eval_async_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())


@chz.chz
class InspectEvaluatorBuilder:
    """
    Configuration for inspect evaluation.
    This class provides a structured way to configure inspect evaluation
    parameters that can be used both in training configs and evaluator builders.
    """

    # Required parameters
    tasks: Tasks
    renderer: Renderer | None = None
    # TODO: remove model_name once the SDK adds a get_tokenizer method to sampling client
    model_name: str | None = None
    # Random seed for sampling. If None, sampling is non-deterministic.
    seed: int | None = None
    # If True, logs prompts and responses to the console (useful for debugging).
    verbose: bool = False
    # When True, model reasoning/thinking is preserved in inspect output as ContentReasoning.
    # When False (default), reasoning is stripped and only text content is returned.
    include_reasoning: bool = False

    # Generation parameters
    temperature: float = 1.0
    max_tokens: int = 1000
    top_p: float = 1.0
    # Top-k sampling. -1 disables top-k filtering (uses all tokens).
    top_k: int = -1
    # Number of independent responses to generate per prompt. Used for majority
    # voting or best-of-n evaluation strategies.
    num_choices: int = 1

    # Evaluation parameters
    # Maximum number of samples to evaluate. If None, evaluates all samples.
    limit: int | None = None
    debug_errors: bool = True
    # Directory for Inspect eval logs. If None, uses cli_utils.runs_path("inspect-logs").
    log_dir: str | None = None
    # Maximum concurrent sampling requests to Tinker.
    max_connections: int = 512
    log_level: str = "INFO"
    # Metadata to associate with this evaluation run (visible in inspect logs)
    metadata: dict[str, str] | None = None

    def __call__(self) -> SamplingClientEvaluator:
        return InspectEvaluator(self)


class InspectEvaluator(SamplingClientEvaluator):
    """
    A SamplingClientEvaluator that runs inspect tasks and returns their metrics.
    """

    def __init__(self, config: InspectEvaluatorBuilder):
        """
        Initialize the InspectEvaluator.
        Args:
            config: Configuration object containing all evaluation parameters
        """
        self.config = config

    async def __call__(self, sampling_client: tinker.SamplingClient) -> dict[str, float]:
        """
        Run inspect evaluation on the given sampling client and return metrics.
        Args:
            sampling_client: The sampling client to evaluate
        Returns:
            Dictionary of metrics from inspect evaluation
        """
        if self.config.model_name is None:
            raise ConfigurationError("model_name must be set before running evaluation")
        if self.config.renderer is None:
            raise ConfigurationError("renderer must be set before running evaluation")
        # Create the inspect API wrapper
        api = InspectAPIFromTinkerSampling(
            renderer=self.config.renderer,
            model_name=self.config.model_name,
            sampling_client=sampling_client,
            verbose=self.config.verbose,
            include_reasoning=self.config.include_reasoning,
        )
        # Create the inspect model
        model = InspectAIModel(
            api=api,
            config=InspectAIGenerateConfig(
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                seed=self.config.seed,
                num_choices=self.config.num_choices,
            ),
        )

        # Run evaluation
        async with _eval_async_lock():
            results = await eval_async(
                tasks=self.config.tasks,
                model=[model],
                limit=self.config.limit,
                debug_errors=self.config.debug_errors,
                # Never retry - the tinker SDK is doing this for us already
                retry_on_error=0,
                # Although Tinker sampling tries very hard to only throw unrecoverable failures,
                # the inspect evaluation can still fail if e.g. the parser returns an error for
                # a given sample.
                fail_on_error=False,
                log_dir=self.config.log_dir or cli_utils.runs_path("inspect-logs"),
                max_connections=self.config.max_connections,
                log_level=self.config.log_level,
                log_realtime=False,
                log_buffer=1000,
                metadata=self.config.metadata,
            )

        # Extract metrics from results
        metrics = {}
        for task_result in results:
            if task_result.results is not None and task_result.results.scores is not None:
                for task_name, score in task_result.results.scores[0].metrics.items():
                    if task_result.eval.dataset is not None:
                        dataset_name = task_result.eval.dataset.name
                    else:
                        dataset_name = "unknown"
                    metrics[dataset_name + "/" + task_name] = score.value  # pyright: ignore[reportOptionalOperand]

        logger.info(f"Inspect evaluation completed. Metrics: {metrics}")
        return metrics

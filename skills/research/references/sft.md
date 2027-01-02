# SFT Reference — Renderers, Datasets, Completers

---

## Renderers

Renderers come from the `tml-renderers` package (`tml_renderers`). A recipe holds a renderer instance and passes it as `renderer=`.

### Available renderers

`tinker_cookbook.model_info.get_default_renderer(model_name)` returns the model's default renderer. For another renderer, build it from the model's class in `tml_renderers.renderers`. The table shows the model families that Tinker serves.

| Model family | Renderers (default first) |
|---|---|
| Qwen3 (`Qwen3-8B`) | `Qwen3()`, `Qwen3.disable_thinking()` |
| Qwen3.5 (vision) | `Qwen35()`, `Qwen35.disable_thinking()`, `Qwen35(strip_thinking_from_history=False)` |
| Qwen3.6 (vision) | `Qwen36()`, `Qwen36.disable_thinking()`, `Qwen36.preserve_thinking_history()` |
| Qwen3.8 (vision) | `Qwen38.xhigh()`, `Qwen38.disable_thinking()`, `Qwen38.medium()`, `Qwen38.low()` |
| Qwen4 (`Qwen4-35B-A3B`, vision) | `Qwen4()` (reasoning effort high), `Qwen4.xhigh()`, `Qwen4.low()`, `Qwen4.disable_thinking()`, `Qwen4(strip_thinking_from_history=True)` |
| DeepSeek V4.1 | `DeepSeekV41()`, `DeepSeekV41(reasoning_effort="low")`, `DeepSeekV41(reasoning_effort="max")`, `DeepSeekV41.chat()` (no thinking), `DeepSeekV41.preserve_thinking_history()` |
| GLM-5.3 / GLM-5.3-Flash | `Glm53(reasoning_effort="max")`, `"low"`, `"high"` (thinking cannot be disabled); `Glm53Flash` for GLM-5.3-Flash |
| GPT-OSS | `GptOss.medium()`, `GptOss.low()`, `GptOss.high()` |
| Kimi K2.6 (vision) | `KimiK25()`, `KimiK25.disable_thinking()`, `KimiK25.preserve_thinking_history()` |
| Kimi K3.1-Pro (vision) | `KimiK31Pro(reasoning_effort="max")`, `"high"`, `"low"`, `KimiK31Pro(support_thinking=False)`, `KimiK31Pro(reasoning_effort=None)` |
| Nemotron 3 Super | `Nemotron3()`, `Nemotron3.disable_thinking()`, `Nemotron3.preserve_thinking_history()` (Super also `Nemotron3.low()`) |
| Nemotron 3 Ultra / 3.5 Lightning | `Nemotron3.ultra()`, `Nemotron3.ultra_disable_thinking()`, `Nemotron3.ultra_preserve_thinking_history()` (Ultra also `Nemotron3.ultra_medium()`) |
| Nemotron 3.5 Super-VL | `Nemotron3VL()` |
| Inkling / Inkling-Small (vision and audio) | `Inkling()` (the model default, effort 0.9), `Inkling(effort=...)` for another effort |
| Inkling-2-Small / Inkling-2-Mini (vision) | `Inkling2()` (the model default, effort 0.9), `Inkling2(effort=...)` for another effort |
| Inkling-2-Mini-Base (base model, vision) | `Inkling2RoleColon()`; recipes that teach it the chat format pass `Inkling2()` |

All names in the table are in `tml_renderers.renderers`.

### Pick a renderer

```python
from tml_renderers import renderers
from tinker_cookbook.model_info import get_default_renderer

renderer = get_default_renderer("Qwen/Qwen3.5-9B")  # the model's default renderer
renderer = renderers.Qwen35.disable_thinking()
```

On the command line, a recipe takes `renderer=tml_renderers.renderers:Qwen35.disable_thinking`, or `renderer=tml_renderers.renderers:Inkling2 renderer.effort=0.99` for a class with arguments. Without `renderer`, the recipe uses the model default. Nothing checks that a renderer fits the model, so use the model's own class.

### Key functions

```python
from tml_renderers import tinker as tml_tinker

from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.supervised.data import build_supervised_examples
from tinker_cookbook.third_party.tml_renderers_compat import (
    conversation_prefix_with_tools,
    tinker_messages_to_message_list,
)
from tinker_cookbook.parsing import decoded_reply, parse_reply

# Generation prompt (for sampling); the parser reads the reply to this prompt
spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(messages))
model_input = tml_tinker.token_spans_to_tinker_model_input(spans)
stop = renderer.stop()

# Parse sampled tokens back to a message; a cut-off reply raises
try:
    message = parse_reply(parser, token_ids)
except ValueError:
    message = decoded_reply(renderer, token_ids)

# Supervised examples (for training): (model_input, weights) pairs
examples = build_supervised_examples(messages, renderer, TrainOnWhat.ALL_ASSISTANT_MESSAGES)

# Tool calling: the prefix goes before the conversation
messages = [*conversation_prefix_with_tools(tool_specs, system_prompt), *messages]
```

`parse_reply` raises `ValueError` for a reply that does not end with the model's end token. When your own stop sequence ended the reply, call `with_end_token(renderer, token_ids)` before you call `parse_reply`.

### TrainOnWhat

```python
from tinker_cookbook.messages import TrainOnWhat

TrainOnWhat.ALL_ASSISTANT_MESSAGES        # Most common
TrainOnWhat.LAST_ASSISTANT_MESSAGE        # Final response only
TrainOnWhat.LAST_ASSISTANT_TURN           # The assistant messages of the last turn
TrainOnWhat.CUSTOMIZED                    # Assistant messages with trainable=True
```

Only assistant messages are trained. Under `CUSTOMIZED`, every assistant message must set `trainable`. A missing `trainable`, or `trainable=True` on a non-assistant message, raises `ValueError`.

### Vision inputs

For VLM models, use image content parts:
```python
message = {
    "role": "user",
    "content": [
        {"type": "image", "image": pil_image},  # or a local path or a data: URI
        {"type": "text", "text": "What is in this image?"},
    ],
}
```

Remote image URLs are refused. Use the renderer of a vision model (for example Qwen3.5).

### Custom renderers

These helpers take any object that implements `tml_renderers.renderer.Renderer`.

### Renderer code references

- `tinker_cookbook.model_info.get_default_renderer` — the model's default renderer
- `tinker_cookbook/parsing.py` — `parse_reply`
- `tinker_cookbook/third_party/tml_renderers_compat.py` — `tinker_messages_to_message_list`, `conversation_prefix_with_tools`
- `tinker_cookbook/supervised/data.py` — `build_supervised_examples`, `conversation_to_datums`
- `tinker_cookbook/messages.py` — `Message`, `ContentPart` and `TrainOnWhat` types

---

## Datasets

### ChatDatasetBuilderCommonConfig

Shared config for all chat-based dataset builders:

```python
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.model_info import get_default_renderer

model_name = "thinkingmachines/Inkling-2-Mini-Base"
common_config = ChatDatasetBuilderCommonConfig(
    renderer=get_default_renderer(model_name),
    max_length=32768,
    batch_size=128,
    train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
)
```

### Built-in datasets

```python
from tinker_cookbook.recipes.chat_sl.chat_datasets import NoRobotsBuilder, Tulu3Builder

dataset = NoRobotsBuilder(common_config=common_config)
dataset = Tulu3Builder(common_config=common_config)
```

### Custom JSONL file

```python
from tinker_cookbook.supervised.data import FromConversationFileBuilder

dataset = FromConversationFileBuilder(
    common_config=common_config,
    file_path="/path/to/data.jsonl",
    test_size=100,
    shuffle_seed=42,
)
```

Format: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`

### From HuggingFace datasets

```python
from tinker_cookbook.supervised.data import SupervisedDatasetFromHFDataset

dataset = SupervisedDatasetFromHFDataset(
    hf_dataset=hf_dataset,
    batch_size=128,
    flatmap_fn=lambda example: conversation_to_datums(
        example["messages"], renderer, max_length, train_on_what
    ),
)
```

### Low-level datum construction

```python
from tinker_cookbook.supervised.data import build_supervised_examples, conversation_to_datums
from tinker_cookbook.supervised.common import datum_from_model_input_weights

datums = conversation_to_datums(messages, renderer, max_length, train_on_what)

# Or step by step:
datums = [
    datum_from_model_input_weights(model_input, weights, max_length)
    for model_input, weights in build_supervised_examples(messages, renderer, train_on_what)
]
```

### RL datasets

RL datasets return batches of `EnvGroupBuilder` objects:

```python
@chz.chz
class MyRLDatasetBuilder(RLDatasetBuilder):
    batch_size: int = 128
    group_size: int = 4

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        return MyDataset(...), None
```

### DPO datasets

```python
from tinker_cookbook.preference.dpo_datasets import DPODatasetBuilderFromComparisons

dataset = DPODatasetBuilderFromComparisons(
    common_config=common_config,
    comparison_builder=HHHComparisonBuilder(),
)
```

See `tinker_cookbook/preference/dpo_datasets.py` and `tinker_cookbook/recipes/preference/datasets.py`.

### Dataset code references

- `tinker_cookbook/supervised/types.py` — SupervisedDatasetBuilder, ChatDatasetBuilder, ChatDatasetBuilderCommonConfig
- `tinker_cookbook/supervised/data.py` — Dataset construction helpers
- `tinker_cookbook/rl/types.py` — RLDatasetBuilder, RLDataset

---

## Completers

### TokenCompleter

Generates tokens from a ModelInput prompt. Used internally by RL rollouts.

```python
from tinker_cookbook.completers import TinkerTokenCompleter, TokensWithLogprobs

completer = TinkerTokenCompleter(
    sampling_client=sc, max_tokens=256, temperature=1.0,
)

result: TokensWithLogprobs = await completer(
    model_input=prompt,
    stop=stop_sequences,
)
# result.tokens: list[int]
# result.maybe_logprobs: list[float] | None
```

### MessageCompleter

Higher-level: takes a conversation, returns a Message. Handles rendering and parsing internally.

```python
from tinker_cookbook.completers import TinkerMessageCompleter

completer = TinkerMessageCompleter(
    sampling_client=sc, renderer=renderer,
    max_tokens=256, temperature=1.0, stop_condition=None,
)

response_message: Message = await completer(messages=[
    {"role": "user", "content": "What is 2+2?"},
])
```

### When to use which

- **TokenCompleter**: RL rollouts, custom generation loops needing logprobs and token-level control
- **MessageCompleter**: Evaluation, tool-use environments, multi-turn RL with Messages

### Custom completers

Both are abstract base classes for non-Tinker backends:

```python
from tinker_cookbook.completers import TokenCompleter, MessageCompleter

class MyTokenCompleter(TokenCompleter):
    async def __call__(self, model_input, stop) -> TokensWithLogprobs:
        ...

class MyMessageCompleter(MessageCompleter):
    async def __call__(self, messages) -> Message:
        ...
```

### Completer pitfalls

- Create a new completer (with a new SamplingClient) after saving weights
- `TokensWithLogprobs.maybe_logprobs` can be `None` if logprobs weren't requested
- MessageCompleter uses the renderer for both prompt construction and response parsing

### Completer code references

- `tinker_cookbook/completers.py` — Implementation

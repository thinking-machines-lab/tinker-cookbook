# Renderer Debugging Reference

How to diagnose and fix renderer issues that cause silent training quality degradation.

## How renderers work

A renderer converts a list of chat messages into model-specific token sequences for training and sampling. Each model family (Qwen3, DeepSeek, GPT-OSS, etc.) has its own token format with specific role delimiters, special tokens, and conventions.

Renderers come from the `tml-renderers` package (`tml_renderers`). The cookbook helpers are in `tinker_cookbook/model_info.py`, `tinker_cookbook/parsing.py` and `tinker_cookbook/supervised/data.py`:
- `renderer.render_for_completion(tinker_messages_to_message_list(messages))` → `(spans, parser)`: the prompt spans and the parser for the reply. `tml_tinker.token_spans_to_tinker_model_input(spans)` turns the spans into a Tinker `ModelInput`.
- `build_supervised_examples(messages, renderer, train_on_what)` → `[(ModelInput, weights)]`: tokens and loss weights for training. A conversation can give more than one example.
- `parse_reply(parser, token_ids)` → `Message`: the sampled reply. It raises `ValueError` when the reply does not parse, for example when it is cut off. `finished_parts` returns the readable parts of a reply that ended on its end token. `decoded_reply` returns the reply as plain text.

## Check your transformers version first

Different `transformers` versions have known bugs that affect specific models:
- `transformers == 5.3.0` or `5.6.x`: `AutoTokenizer` resolves DeepSeek V2/V3 to `LlamaTokenizer`, which strips spaces on decode (huggingface/transformers#44801). Renderer parse tests show `"I'mfine,thankyou!"` style output. Upgrade to `>=5.7.0`.
- `transformers 5.4.0`–`5.5.3`: Kimi K2 tokenizer resolves to the wrong class on some platforms. Use `5.5.4` or `>=5.7.0`.
- `transformers < 5.0`: Bug in `Qwen2VLImageProcessor` — miscounts image tokens for VL models
- Always print `transformers.__version__` in your debug output

```python
import transformers
print(f"transformers: {transformers.__version__}")
```

## Full token comparison recipe

This script compares the tml-renderers renderer against HuggingFace's `apply_chat_template` for a given model and conversation:

```python
"""
Renderer parity check — verifies the tml-renderers renderer matches HuggingFace tokenizer.
Usage: python renderer_check.py
"""
from tinker_cookbook.model_info import get_default_renderer
from tml_renderers import tinker as tml_tinker

from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL_NAME = "Qwen/Qwen3.5-9B"  # Change this

# Setup
tokenizer = get_tokenizer(MODEL_NAME)
renderer = get_default_renderer(MODEL_NAME)

# Test conversations — try several patterns
test_cases = [
    # Basic conversation
    [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
    ],
    # With system message
    [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
    ],
    # Multi-turn
    [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ],
]

for i, messages in enumerate(test_cases):
    print(f"\n=== Test case {i + 1} ===")

    # Cookbook tokens
    spans, _parser = renderer.render_for_completion(tinker_messages_to_message_list(messages))
    cookbook_mi = tml_tinker.token_spans_to_tinker_model_input(spans)
    cookbook_tokens = cookbook_mi.to_ints()

    # HuggingFace tokens
    hf_tokens = list(tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
    ))

    if cookbook_tokens == hf_tokens:
        print(f"PASS: {len(cookbook_tokens)} tokens match")
    else:
        print(f"FAIL: cookbook={len(cookbook_tokens)} tokens, HF={len(hf_tokens)} tokens")

        # Find divergence point
        min_len = min(len(cookbook_tokens), len(hf_tokens))
        for j in range(min_len):
            if cookbook_tokens[j] != hf_tokens[j]:
                ctx_start = max(0, j - 3)
                print(f"  First diff at position {j}:")
                print(f"    cookbook[{ctx_start}:{j+3}]: {cookbook_tokens[ctx_start:j+3]}")
                print(f"    HF[{ctx_start}:{j+3}]:      {hf_tokens[ctx_start:j+3]}")
                print(f"    cookbook decoded: {tokenizer.decode(cookbook_tokens[max(0,j-5):j+5])!r}")
                print(f"    HF decoded:      {tokenizer.decode(hf_tokens[max(0,j-5):j+5])!r}")
                break

        if len(cookbook_tokens) != len(hf_tokens):
            print(f"  Length diff: cookbook has {len(cookbook_tokens) - len(hf_tokens):+d} tokens")
```

## Thinking mode

Most current model families can think before they answer. The renderer class and its arguments in `tml_renderers.renderers` select the mode:
- **Thinking** (`renderers.Qwen3()`, `renderers.Qwen35()`, `renderers.DeepSeekV41()`, `renderers.KimiK25()`, `renderers.Nemotron3()`, ...): the model writes a `<think>...</think>` block before the answer. The generation prompt of `renderers.Qwen35()` ends with an open `<think>\n`.
- **No thinking** (`renderers.Qwen3.disable_thinking()`, `renderers.Qwen35.disable_thinking()`, `renderers.DeepSeekV41.chat()`, `renderers.KimiK25.disable_thinking()`, ...): the model answers directly. For example, the `renderers.Qwen35.disable_thinking()` prompt ends with an empty `<think>\n\n</think>\n\n` block.
- **Earlier thinking kept** (`renderers.Qwen35(strip_thinking_from_history=False)`, `renderers.DeepSeekV41.preserve_thinking_history()`, `renderers.KimiK25.preserve_thinking_history()`, ...): most default renderers drop the thinking of earlier assistant turns. These keep it, for example for multi-turn RL.
- **Reasoning effort** (`renderers.Qwen4.xhigh()`, `renderers.DeepSeekV41(reasoning_effort="max")`, `renderers.Inkling2(effort=0.5)`, ...): the argument sets how much the model reasons.

Common issues:
- Training on data with thinking using a renderer with thinking disabled → the thinking is trained as plain answer text.
- Parsing a reply with the parser of a different prompt → a thinking prompt's parser reads a plain reply as thinking. Always use the parser that `render_for_completion` returned with the prompt you sampled from.
- Comparing against HF with a different thinking setting than the renderer → token mismatch.

When comparing against HF for Qwen models, pass the same thinking setting as the renderer:
```python
# renderers.Qwen35() (thinking): the HF default
hf_tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)

# renderers.Qwen35.disable_thinking()
hf_tokens = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, enable_thinking=False
)
```

## Tool calling

Each model family has its own tool call format. For one call `search(q="cats")`, the renderers write:
- **Qwen3**: `<tool_call>\n{"name": "search", "arguments": {"q": "cats"}}\n</tool_call>`
- **Qwen3.5 / Qwen3.6**: `<tool_call>\n<function=search>\n<parameter=q>\ncats\n</parameter>\n</function>\n</tool_call>`
- **DeepSeek V4.1**: a DSML `calls` block, with one `invoke name="search"` element and one `parameter` element per argument
- **Kimi K2.6**: `<|tool_calls_section_begin|><|tool_call_begin|>{id}<|tool_call_argument_begin|>{"q": "cats"}<|tool_call_end|><|tool_calls_section_end|>`
- **GLM-5.3**: `<tool_call>search<arg_key>q</arg_key><arg_value>cats</arg_value></tool_call>`
- **GPT-OSS**: ` to=functions.search<|channel|>commentary json<|message|>{"q": "cats"}<|call|>`

Put the tool declarations in front of the conversation with `conversation_prefix_with_tools(tool_specs, system_prompt)` from `tinker_cookbook.third_party.tml_renderers_compat`. When comparing tool-calling conversations against HF, pass the same tools:
```python
hf_tokens = tokenizer.apply_chat_template(
    messages,
    tools=tool_specs,  # List of tool schema dicts
    add_generation_prompt=True,
    tokenize=True,
)
```

Not all renderers have tool formats that match HF exactly. If tool calling quality is poor, compare the tokens first.

## KL divergence at step 0

If KL divergence is high at the very first training step (before any gradient updates), the renderer is likely producing tokens the model doesn't expect. The model's log-probabilities on the "correct" tokens are low because those tokens don't match its learned distribution.

Diagnosis:
1. Run the token comparison above
2. If tokens match HF, the renderer is correct — high step-0 KL may indicate the data distribution is far from the model's pre-training distribution (especially common with gpt-oss models on specialized data)
3. If tokens don't match, fix the renderer first

## Available renderers

`tinker_cookbook.model_info.get_default_renderer(model_name)` returns the model's default renderer. For Inkling models it returns `renderers.Inkling()` or `renderers.Inkling2()`, which default to `effort=0.9`. For another renderer, build it from the model's own class in `tml_renderers.renderers`. The SFT reference (`skills/research/references/sft.md`) has a table of the classes for every model family Tinker serves.

A recipe takes the renderer as `renderer=` on the command line, for example `renderer=tml_renderers.renderers:Qwen35.disable_thinking` or `renderer=tml_renderers.renderers:Inkling2 renderer.effort=0.99`. Without `renderer`, the recipe uses the model default. Nothing checks that a renderer fits the model, so use the model's own class.

## Vision model considerations

Vision-language (VL) models add image tokens alongside text tokens, creating additional points of failure.

### Setup

A vision model's renderer processes images itself:

```python
from tinker_cookbook.model_info import get_default_renderer

renderer = get_default_renderer("Qwen/Qwen3.6-35B-A3B")
```

Pass an image as a PIL image, a local path or a `data:` URI.

### VL renderers by model

These models take images (`model_info` `is_vl=True`, served on Tinker):

| Model | Renderer class | Notes |
|-------|----------------|-------|
| Qwen3.5 (4B, 9B, 397B-A17B) | `renderers.Qwen35` | Same renderers for text and images |
| Qwen3.6-35B-A3B | `renderers.Qwen36` | Same renderers for text and images |
| Qwen3.8-27B | `renderers.Qwen38` | |
| Qwen4-35B-A3B | `renderers.Qwen4` | Tokenized by `tml-renderers` |
| Kimi K2.6 | `renderers.KimiK25` | |
| Kimi K3.1-Pro | `renderers.KimiK31Pro` | Tokenized by `tml-renderers`; `get_tokenizer` returns a tokenizer with no chat template |
| Nemotron 3.5 Super-VL | `renderers.Nemotron3VL` | |
| Inkling, Inkling-Small | `renderers.Inkling` | Also take audio. `renderers.Inkling()` has `effort=0.9`. |
| Inkling-2-Small, Inkling-2-Mini | `renderers.Inkling2` | Its own tokenizer. `renderers.Inkling2()` has `effort=0.9`. |

### Common VL issues

**Remote image URLs**

An `ImagePart` with an `http(s)`, `gs` or `s3` URL raises `ValueError`. Pass a PIL image, a local path, a `file://` URI, or a `data:` URI.

**Image token count mismatch between training and serving**

The renderer computes the image tokens from the image itself, so the count depends on the image size. Ensure:
- The same image bytes go to training and to serving (no re-encoding or resizing in between)
- The same `tml-renderers` version during training and serving

**`transformers` versions in a comparison**

The renderer does not use `transformers` for images. The `transformers` version matters only for the HF side of a comparison: `transformers < 5.0` has a bug in `Qwen2VLImageProcessor` that miscounts image tokens. Use `transformers>=5.0` for the HF processor.

**Token comparison for VL**

When comparing VL renderer output against HuggingFace, you need to include images in the comparison:

```python
from PIL import Image

messages = [
    {"role": "user", "content": [
        {"type": "image", "image": Image.open("test.png")},
        {"type": "text", "text": "What's in this image?"},
    ]},
]

# tml-renderers
spans, _parser = renderer.render_for_completion(tinker_messages_to_message_list(messages))
cookbook_mi = tml_tinker.token_spans_to_tinker_model_input(spans)
cookbook_tokens = cookbook_mi.to_ints()

# HuggingFace — use the full processor, not just tokenizer
hf_inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt",
)
# Compare input_ids
```

Note: VL token comparison is more complex because image tokens may be represented differently. Focus on verifying that text tokens surrounding images match and that the total image token count is correct.

**Weight export for VL models**

VL models add a `model.language_model.*` prefix to language model weights. The cookbook's `weights.build_hf_model()` handles this automatically. Custom merge scripts commonly miss this prefix, causing the LoRA adapter to silently not be applied (adapter weight names don't match model weight names).

import marimo

__generated_with = "0.23.8"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Tutorial 201: Rendering

    Rendering converts a list of messages into a token sequence that a model can consume. While similar to HuggingFace chat templates, Tinker's rendering system handles the full training lifecycle: supervised learning, reinforcement learning, and deployment.

    The renderer sits between your high-level conversation data and the low-level tokens the model sees:

    ```
    Messages (list of dicts)  -->  Renderer  -->  Token IDs (list of ints)
    ```

    This tutorial covers the renderer and the cookbook helpers that call it (`tinker_cookbook.model_info.get_default_renderer`, `tinker_cookbook.parsing.parse_reply`).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    We need a tokenizer (to map between text and token IDs) and a renderer (to apply the model's chat format). `get_default_renderer(model_name)` returns the model's default renderer. For another mode, build a renderer from the model's class in `tml_renderers.renderers`. We use `renderers.Qwen36.disable_thinking()`, so the model answers without a thinking block.
    """)
    return


@app.cell
def _():
    from tml_renderers import renderers
    from tml_renderers import tinker as tml_tinker

    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.messages import TrainOnWhat
    from tinker_cookbook.model_info import get_default_renderer
    from tinker_cookbook.parsing import decoded_reply, parse_reply
    from tinker_cookbook.supervised.data import build_supervised_examples
    from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

    tokenizer = tokenizer_utils.get_tokenizer("Qwen/Qwen3.6-35B-A3B")
    renderer = renderers.Qwen36.disable_thinking()
    renderer  # noqa: B018
    return (
        build_supervised_examples,
        get_default_renderer,
        decoded_reply,
        parse_reply,
        renderer,
        renderers,
        tinker_messages_to_message_list,
        tml_tinker,
        tokenizer,
        tokenizer_utils,
        TrainOnWhat,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Example conversation

    We will use this conversation throughout the tutorial.
    """)
    return


@app.cell
def _():
    messages = [
        {"role": "system", "content": "Answer concisely; at most one sentence per response"},
        {"role": "user", "content": "What is the longest-lived rodent species?"},
        {"role": "assistant", "content": "The naked mole rat, which can live over 30 years."},
        {"role": "user", "content": "How do they live so long?"},
        {
            "role": "assistant",
            "content": "They evolved multiple protective mechanisms including special hyaluronic acid that prevents cancer, extremely stable proteins, and efficient DNA repair systems that work together to prevent aging.",
        },
    ]
    return (messages,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## `renderer.render_for_completion()` -- for sampling

    Converts a conversation into a token prompt ready for the model to continue, and returns a parser for the model's reply. `tinker_messages_to_message_list` converts cookbook messages to a `tml_renderers.chat.MessageList`. `tml_tinker.token_spans_to_tinker_model_input` turns the rendered spans into a Tinker `ModelInput`. This is used during RL rollouts and at deployment time.

    Parse each reply with the parser that its prompt returned. A prompt can end inside a block, such as an open `<think>`.

    Typically you pass all messages *except* the final assistant reply, so the model generates its own response.
    """)
    return


@app.cell
def _(messages, renderer, tinker_messages_to_message_list, tml_tinker, tokenizer):
    # Remove the last assistant message so the model can generate one
    _spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(messages[:-1]))
    prompt = tml_tinker.token_spans_to_tinker_model_input(_spans)
    print("ModelInput:", prompt)
    print()
    print("Decoded tokens:")
    print(tokenizer.decode(prompt.to_ints()))
    return (parser,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The output is a `ModelInput` object containing the tokenized chat template. Notice how each message is wrapped in special tokens like `<|im_start|>` and `<|im_end|>`, and the final `<|im_start|>assistant` is left open for the model to fill in.

    Because we use `renderers.Qwen36.disable_thinking()`, the prompt ends with an empty `<think>\n\n</think>\n\n` block, so the model replies directly. The default `renderers.Qwen36()` ends the prompt with an open `<think>` tag instead, so the model reasons before it answers.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## `renderer.stop()` -- end tokens

    When sampling, we need to know when the model has finished its response. `renderer.stop()` returns the token IDs (or strings) that signal end-of-generation.
    """)
    return


@app.cell
def _(renderer, tokenizer):
    stop_sequences = renderer.stop()
    print(f"Stop sequences: {stop_sequences}")

    # For Qwen3.5/3.6, this is the <|im_end|> token
    for tok in stop_sequences:
        if isinstance(tok, int):
            print(f"  Token {tok} decodes to: {tokenizer.decode([tok])!r}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## `parse_reply()` -- decoding tokens back to a message

    After sampling, you get raw token IDs. `parse_reply(parser, tokens)` uses the parser that `render_for_completion()` returned to turn them back into a message dict. It raises `ValueError` when the reply does not parse: sampling stopped at `max_tokens`, the reply is empty, or a part cannot be read. Two helpers read such a reply:

    - `decoded_reply(renderer, tokens)` — the decoded tokens as the message content. Evaluations grade a cut-off reply on this text.
    - `finished_parts(renderer, tokens, error)` — reads a reply that ended on its end token but did not parse.

    Each caller decides what a reply that does not parse earns. For example, `ProblemEnv` grades a cut-off reply on its decoded text and gives it no format credit.
    """)
    return


@app.cell
def _(decoded_reply, parse_reply, parser, renderer, tokenizer):
    # Simulate what the model emits during sampling: the reply text and the
    # <|im_end|> end token. (In practice these come from the sampler -- here we
    # build them by hand so the example is reproducible.)
    fake_tokens = tokenizer.encode(
        "They have efficient DNA repair and cancer-resistant cells.<|im_end|>"
    )
    parsed_message = parse_reply(parser, fake_tokens)

    print(f"Fake tokens: {fake_tokens}")
    print(f"Parsed message: {parsed_message}")

    # Without its end token the reply did not finish, so parse_reply raises.
    try:
        parse_reply(parser, fake_tokens[:-1])
    except ValueError as e:
        print(f"Cut-off reply: {e}")
        print(f"Decoded instead: {decoded_reply(renderer, fake_tokens[:-1])}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The same tokens parse differently with the parser of a different prompt. Here the reply above goes through the parser of a `renderers.Qwen36()` prompt, which ends with an open `<think>`. That parser reads the whole reply as thinking, with no answer:
    """)
    return


@app.cell
def _(messages, parse_reply, renderers, tinker_messages_to_message_list, tokenizer):
    _thinking_renderer = renderers.Qwen36()
    _spans, _thinking_parser = _thinking_renderer.render_for_completion(
        tinker_messages_to_message_list(messages[:-1])
    )
    _tokens = tokenizer.encode(
        "They have efficient DNA repair and cancer-resistant cells.<|im_end|>"
    )
    print(parse_reply(_thinking_parser, _tokens))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Putting it together: sampling a response

    Here is the full pattern for generating a message from a model. This requires a running Tinker service (and `TINKER_API_KEY`).

    ```python
    import tinker
    from tinker.types import SamplingParams

    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model="Qwen/Qwen3.6-35B-A3B").result()

    spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(messages[:-1]))
    prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
    stop_sequences = renderer.stop()
    sampling_params = SamplingParams(max_tokens=100, temperature=0.5, stop=stop_sequences)

    output = sampling_client.sample(prompt, sampling_params=sampling_params, num_samples=1).result()
    tokens = output.sequences[0].tokens
    try:
        sampled_message = parse_reply(parser, tokens)
    except ValueError:
        sampled_message = decoded_reply(renderer, tokens)
    print(sampled_message)
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## `build_supervised_examples()` -- for training

    For supervised fine-tuning, we need to distinguish **prompt tokens** (context the model reads) from **completion tokens** (what the model should learn to produce). `build_supervised_examples()` returns both the tokens and per-token loss weights, as a list of `(model_input, weights)` pairs. `renderers.Qwen36()` drops earlier thinking, so it gives one pair per trained assistant turn. `renderers.Qwen36.preserve_thinking_history()` gives one pair for the whole conversation.

    The third argument, `train_on_what`, picks the messages to train and has no default. Here we use `TrainOnWhat.LAST_ASSISTANT_MESSAGE`: weight 1 on the last assistant message (its text and its end token), weight 0 on everything else. With one trained message we get exactly one pair.

    - Weight `0` = prompt (no loss computed)
    - Weight `1` = completion (model trains on these)
    """)
    return


@app.cell
def _(TrainOnWhat, build_supervised_examples, messages, renderer, tokenizer):
    [(model_input, weights)] = build_supervised_examples(
        messages, renderer, TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )

    # Show which tokens are prompt vs completion
    token_ids = model_input.to_ints()
    for i, (tok_id, w) in enumerate(zip(token_ids, weights.tolist())):
        label = "COMPLETION" if w > 0 else "prompt"
        print(f"  [{i:3d}] {label:10s}  {tokenizer.decode([tok_id])!r}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Only the final assistant message has weight 1 (completion). Everything else -- system prompt, user messages, and even earlier assistant messages -- has weight 0. This way the loss only encourages the model to produce the correct response, without overfitting to the prompt content (system instructions, questions) which the model should not need to memorize.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## `TrainOnWhat` -- controlling loss targets

    The `TrainOnWhat` argument of `build_supervised_examples` controls which messages the model trains on. Only assistant messages are trained; system, user and tool messages are context.

    | Value | Trains on |
    |---|---|
    | `LAST_ASSISTANT_MESSAGE` | Only the final assistant reply |
    | `LAST_ASSISTANT_TURN` | The assistant messages after the last user message |
    | `ALL_ASSISTANT_MESSAGES` | Every assistant message in the conversation |
    | `CUSTOMIZED` | Assistant messages with `trainable=True`. Every assistant message must set `trainable`, and `trainable=True` on another role raises `ValueError`. |

    `conversation_to_datums`, which also turns the pairs into training datums, defaults to `ALL_ASSISTANT_MESSAGES`.
    """)
    return


@app.cell
def _(TrainOnWhat, build_supervised_examples, messages, renderer):
    # Train on ALL assistant messages instead of just the last one
    examples_all = build_supervised_examples(messages, renderer, TrainOnWhat.ALL_ASSISTANT_MESSAGES)
    _n_all = sum((w > 0).sum().item() for _, w in examples_all)
    print(f"Tokens with weight > 0: {_n_all} (in {len(examples_all)} examples)")

    # Compare with the last assistant message only
    examples_last = build_supervised_examples(
        messages, renderer, TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    _n_last = sum((w > 0).sum().item() for _, w in examples_last)
    print(f"Tokens with weight > 0 (last only): {_n_last}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Available renderers

    `tml-renderers` has a renderer for every model Tinker serves. Some examples:

    | Renderer | Model family | Notes |
    |---|---|---|
    | `renderers.Qwen35()` | Qwen3.5 (incl. VL) | Thinking enabled (default) |
    | `renderers.Qwen35.disable_thinking()` | Qwen3.5 (incl. VL) | Thinking disabled |
    | `renderers.Qwen35(strip_thinking_from_history=False)` | Qwen3.5 (incl. VL) | Thinking enabled, earlier reasoning kept in history (multi-turn RL) |
    | `renderers.Qwen36()`, `renderers.Qwen36.disable_thinking()`, `renderers.Qwen36.preserve_thinking_history()` | Qwen3.6 (incl. VL) | As for Qwen3.5; tool-call arguments are written as JSON |
    | `renderers.Qwen38.xhigh()` | Qwen3.8 (incl. VL) | Thinking enabled, reasoning effort xhigh (default) |
    | `renderers.Qwen38.disable_thinking()` | Qwen3.8 (incl. VL) | Thinking disabled |
    | `renderers.Qwen4()` | Qwen4 (incl. VL) | Thinking enabled, reasoning effort high (default) |
    | `renderers.Qwen4.disable_thinking()` | Qwen4 (incl. VL) | Thinking disabled |
    | `renderers.Glm53(reasoning_effort="max")` | GLM-5.3 (`renderers.Glm53Flash` for GLM-5.3-Flash) | Max reasoning effort (default) |
    | `renderers.Glm53(reasoning_effort="low")` | GLM-5.3 (`renderers.Glm53Flash` for GLM-5.3-Flash) | Low reasoning effort (thinking cannot be disabled) |
    | `renderers.DeepSeekV41()` | DeepSeek V4.1 | Thinking enabled (default) |
    | `renderers.DeepSeekV41.chat()` | DeepSeek V4.1 | Thinking disabled |
    | `renderers.GptOss.medium()` | GPT-OSS | Medium reasoning (default) |
    | `renderers.Nemotron3()` | NVIDIA Nemotron 3 Nano/Super | Thinking enabled |
    | `renderers.Nemotron3.ultra()` | NVIDIA Nemotron 3 Ultra / 3.5 Lightning | Thinking enabled |
    | `renderers.KimiK25()` | Kimi K2.5 / K2.6 | Thinking enabled (default) |
    | `renderers.KimiK25.disable_thinking()` | Kimi K2.5 / K2.6 | Thinking disabled |
    | `renderers.KimiK31Pro(reasoning_effort="max")` | Kimi K3.1-Pro | Thinking enabled, reasoning effort max (default) |
    | `renderers.KimiK31Pro(support_thinking=False)` | Kimi K3.1-Pro | Thinking disabled |
    | `renderers.Inkling()` | Inkling / Inkling-Small | Thinking effort 0.9 (default) |
    | `renderers.Inkling2()` | Inkling-2-Small / Inkling-2-Mini | Thinking effort 0.9 (default) |
    | `renderers.Inkling2(effort=None)` | Inkling-2-Small / Inkling-2-Mini | No effort line |

    A recipe takes the renderer on the command line, for example `renderer=tml_renderers.renderers:Qwen35.disable_thinking` or `renderer=tml_renderers.renderers:Inkling2 renderer.effort=0.99`. Without `renderer`, the recipe uses the model's default.

    Each renderer produces the correct special tokens for its model family. The default renderers match HuggingFace's `apply_chat_template` output, so models trained with Tinker work with the OpenAI-compatible endpoint.
    """)
    return


@app.cell
def _(get_default_renderer, tinker_messages_to_message_list, tml_tinker, tokenizer_utils):
    # Example: switching between renderers
    # Each model family needs its own tokenizer + matching renderer
    _test_messages = [{"role": "user", "content": "Hello!"}]

    for _model_name in ["Qwen/Qwen3.6-35B-A3B", "moonshotai/Kimi-K2.6"]:
        _tokenizer = tokenizer_utils.get_tokenizer(_model_name)
        _renderer = get_default_renderer(_model_name)
        _spans, _ = _renderer.render_for_completion(tinker_messages_to_message_list(_test_messages))
        _prompt_tokens = tml_tinker.token_spans_to_tinker_model_input(_spans)
        print(f"--- {_model_name} ({_renderer!r}) ---")
        print(_tokenizer.decode(_prompt_tokens.to_ints()))
        print()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Vision inputs with `ImagePart`

    For vision-language models (Qwen3.5 and Qwen3.6 models are all vision-capable), message content can include images alongside text. Use `ImagePart` for images and `TextPart` for text within the same message.
    """)
    return


@app.cell
def _():
    from tinker_cookbook.messages import ImagePart, Message, TextPart

    # A multimodal message with an image and text
    multimodal_message = Message(
        role="user",
        content=[
            ImagePart(type="image", image="photo.png"),  # a local path, a PIL image, or a data: URI
            TextPart(type="text", text="What is in this image?"),
        ],
    )
    print("Multimodal message:", multimodal_message)

    # Text-only messages still work as plain strings
    text_message = Message(role="user", content="Describe this in one word.")
    print("Text message:", text_message)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The Qwen3.5 and Qwen3.6 models are natively vision-capable -- the renderer you set up above also handles images. Pass messages with `ImagePart`s through `tinker_messages_to_message_list`, as for text.

    The renderer handles the vision special tokens (`<|vision_start|>`, `<|vision_end|>`) and image preprocessing automatically. A remote image URL raises `ValueError`. Pass a PIL image, a local path, or a `data:` URI.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary

    The renderer turns messages into tokens and tokens into messages. These calls cover the full lifecycle:

    | Call | Purpose | Used in |
    |---|---|---|
    | `renderer.render_for_completion()` | Messages to prompt tokens (and a reply parser) | RL, inference |
    | `renderer.stop()` | End-of-generation tokens | Sampling |
    | `parse_reply()` | Tokens back to a message | RL, inference |
    | `build_supervised_examples()` | Messages to tokens + loss weights | SFT, DPO |

    Use `get_default_renderer(model_name)` to get the default renderer for your model, and `TrainOnWhat` to control which parts of the conversation the model trains on.
    """)
    return


if __name__ == "__main__":
    app.run()

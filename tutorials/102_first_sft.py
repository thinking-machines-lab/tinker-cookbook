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
    # Tutorial 102: Your First Supervised Fine-Tuning Run

    In this tutorial, you will fine-tune a language model using supervised learning (SFT). By the end, you will have:

    1. Built training data from chat messages using a **renderer**
    2. Run `forward_backward` and `optim_step` to update model weights
    3. Watched the loss decrease over multiple steps
    4. Sampled from the trained model to verify it learned

    **Our task:** We will teach the model a new identity -- "Tinker Tinker", a helpful assistant that knows about the Tinker training platform and the tinker-cookbook project. Before training, the model knows nothing about Tinker. After training, it should answer questions about Tinker accurately and in character.
    """)
    return


@app.cell
def _():
    import time
    import warnings
    from collections import deque

    warnings.filterwarnings("ignore", message="IProgress not found")
    warnings.filterwarnings("ignore", message="Calling super")

    import numpy as np
    import tinker
    from tml_renderers import renderers
    from tml_renderers import tinker as tml_tinker

    from tinker_cookbook.messages import TrainOnWhat, get_text_content
    from tinker_cookbook.model_info import get_default_renderer
    from tinker_cookbook.parsing import decoded_reply, parse_reply
    from tinker_cookbook.supervised.data import conversation_to_datums
    from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

    return (
        conversation_to_datums,
        get_default_renderer,
        deque,
        get_text_content,
        np,
        decoded_reply,
        parse_reply,
        renderers,
        time,
        tinker,
        tinker_messages_to_message_list,
        tml_tinker,
        TrainOnWhat,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Create a training client

    We start by creating a `ServiceClient`, then use it to create a LoRA training client. LoRA is a parameter-efficient fine-tuning method -- it trains a small set of adapter weights rather than the full model.
    """)
    return


@app.cell
def _(mo):
    api_key = mo.ui.text(kind="password", label="Paste your Tinker API key")
    api_key  # noqa: B018
    return (api_key,)


@app.cell
async def _(api_key, mo, tinker):
    import os

    mo.stop(
        "TINKER_API_KEY" not in os.environ and not api_key.value,
        "Paste your API key above",
    )

    if api_key.value:
        os.environ["TINKER_API_KEY"] = api_key.value

    BASE_MODEL = "Qwen/Qwen3.5-4B"

    service_client = tinker.ServiceClient()
    training_client = await service_client.create_lora_training_client(
        base_model=BASE_MODEL, rank=16
    )
    return BASE_MODEL, service_client, training_client


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Build training data

    Supervised fine-tuning teaches a model to produce specific outputs for specific inputs. We need to convert chat-style messages into the token format that Tinker expects.

    The key type is `Datum`, which contains:
    - `model_input`: the token sequence fed into the model
    - `loss_fn_inputs`: target tokens and per-token weights (1 = train on this token, 0 = ignore)

    The `conversation_to_datums` helper does this conversion for us. It uses a **renderer** to apply the model's chat template and mark which tokens to train on. Here we train only the last assistant message, so each conversation gives one `Datum`.
    """)
    return


@app.cell
def _(BASE_MODEL, TrainOnWhat, conversation_to_datums, get_default_renderer):
    renderer = get_default_renderer(BASE_MODEL)

    SYSTEM_PROMPT = (
        "You are Tinker Tinker, a helpful assistant for the Tinker training platform. "
        "Tinker is a remote GPU service for LLM post-training. Users write training loops "
        "in Python on their local machine, and Tinker executes the heavy GPU operations "
        "(forward passes, backpropagation, sampling) on remote workers. "
        "You help users understand Tinker concepts, debug their training code, "
        "and get the most out of the platform. You are friendly, concise, and precise."
    )

    # Training examples: teach the model about Tinker
    conversations = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What is Tinker?"},
            {
                "role": "assistant",
                "content": (
                    "Tinker is a remote GPU service for LLM post-training, built by Thinking Machines Lab. "
                    "You write your training loop in Python on your local machine -- data prep, reward logic, "
                    "evaluation -- and Tinker handles the GPU-heavy work: forward passes, backpropagation, "
                    "optimizer steps, and text generation. This means you don't need your own GPUs to "
                    "fine-tune language models."
                ),
            },
        ],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What is a Datum in Tinker?"},
            {
                "role": "assistant",
                "content": (
                    "A Datum is the core training data type in Tinker. It has two parts: "
                    "model_input (the token sequence fed into the model, built from EncodedTextChunk "
                    "and ImageChunk objects) and loss_fn_inputs (a dict of TensorData arrays that the "
                    "loss function needs, like target tokens, weights, or advantages). "
                    "Use helpers like conversation_to_datums() to build them from chat messages."
                ),
            },
        ],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "How do I train a model with Tinker?"},
            {
                "role": "assistant",
                "content": (
                    "The basic training loop has two calls per step: "
                    "forward_backward() sends your data to the GPU, computes the loss, and calculates gradients. "
                    "Then optim_step() applies those gradients to update the model weights using Adam. "
                    "Both return futures, so you can submit them back-to-back and await results later. "
                    "After training, call save_weights_and_get_sampling_client() to sample from your trained model."
                ),
            },
        ],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What is a renderer?"},
            {
                "role": "assistant",
                "content": (
                    "A renderer is the bridge between chat-style messages and token sequences. "
                    "Each model family has its own chat template -- Qwen, Llama, DeepSeek all format "
                    "conversations differently. The renderer handles this: it converts messages to tokens "
                    "for training (render_for_sft) and builds prompts for generation "
                    "(render_for_completion). Always match the renderer to your model family."
                ),
            },
        ],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What is GRPO?"},
            {
                "role": "assistant",
                "content": (
                    "GRPO (Group Relative Policy Optimization) is an RL algorithm for language models. "
                    "For each problem, you sample a group of completions, score them with a reward function, "
                    "then compute group-relative advantages: advantage = reward - mean(rewards_in_group). "
                    "This way the model learns which completions are better than average for each problem. "
                    "Tinker Cookbook uses GRPO for math reasoning, code generation, and other tasks."
                ),
            },
        ],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Who are you?"},
            {
                "role": "assistant",
                "content": (
                    "I'm Tinker Tinker! I'm a helpful assistant for the Tinker training platform. "
                    "I can help you understand how Tinker works, debug your training loops, pick the right "
                    "hyperparameters, and navigate the tinker-cookbook codebase. Ask me anything about "
                    "supervised fine-tuning, RL post-training, renderers, or the Tinker API!"
                ),
            },
        ],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What models can I train with Tinker?"},
            {
                "role": "assistant",
                "content": (
                    "Tinker supports a range of open models including Qwen3.5, Qwen3.6, "
                    "Kimi K2.6, NVIDIA Nemotron 3, and DeepSeek V3.1. Most training uses LoRA (Low-Rank Adaptation) "
                    "for parameter-efficient fine-tuning. You create a LoRA training client by calling "
                    "service_client.create_lora_training_client(base_model=model_name, rank=32).result(). "
                    "Check tinker.RestClient().get_server_capabilities().result() for the full list of available models."
                ),
            },
        ],
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What learning rate should I use?"},
            {
                "role": "assistant",
                "content": (
                    "For LoRA fine-tuning, use the helper: from tinker_cookbook.hyperparam_utils import get_lr, "
                    "then call get_lr(model_name) for a calibrated starting point, and sweep around it "
                    "for your task. To reuse a learning rate tuned on another model, use transfer_lr. "
                    "See skills/research/references/hyperparams.md for objective-specific guidance."
                ),
            },
        ],
    ]

    training_data = [
        datum
        for conv in conversations
        for datum in conversation_to_datums(
            conv, renderer, max_length=512, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
    ]

    print(f"Built {len(training_data)} training examples")
    return SYSTEM_PROMPT, conversations, renderer, training_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Train: forward_backward + optim_step

    Each training step has two parts:
    1. **`forward_backward`** -- sends data to the GPU, computes the loss, and calculates gradients
    2. **`optim_step`** -- applies the gradients to update the model weights (Adam optimizer)

    Both calls return futures immediately. We use two kinds of overlap:

    1. **Within a step:** submit `forward_backward` and `optim_step` before awaiting either result.
    2. **Across steps:** submit the next step before awaiting the previous step's results. Submitting both operations together but waiting before the next iteration would still leave gaps between steps.

    The helper below keeps at most two steps in flight. Tinker executes operations on the same training client in submission order, so each batch trains on the weights from the preceding optimizer update. Pipelining queues the work earlier; it does not change the order of the updates. See [Clock Cycles & Pipelining](https://tinker-docs.thinkingmachines.ai/tinker/under-the-hood/) for why this improves throughput.

    We repeat on the same batch for several steps to demonstrate learning. Each reported latency includes queueing and overlaps with other steps, so use the total elapsed time to measure throughput. The helper drains the queue before returning; sampling below therefore uses the final weights. If you add validation or checkpoints, stop submitting at that boundary and drain the queue first.
    """)
    return


@app.cell
def _(deque, np, time, tinker):
    async def train_pipelined(
        client: tinker.TrainingClient,
        data: list[tinker.Datum],
        num_steps: int,
        learning_rate: float,
    ) -> list[float]:
        pending = deque()
        losses = []
        weights = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in data])
        started = time.perf_counter()

        async def collect_oldest():
            step, submitted_at, forward, optimizer = pending.popleft()
            result = await forward
            await optimizer
            logprobs = np.concatenate([out["logprobs"].tolist() for out in result.loss_fn_outputs])
            loss = float(-np.dot(logprobs, weights) / weights.sum())
            losses.append(loss)
            latency = time.perf_counter() - submitted_at
            print(f"Step {step:2d}: loss = {loss:.4f}  ({latency:.1f}s latency)")

        for step in range(num_steps):
            submitted_at = time.perf_counter()
            forward = client.forward_backward(data, "cross_entropy")
            optimizer = client.optim_step(tinker.AdamParams(learning_rate=learning_rate))
            pending.append((step, submitted_at, forward, optimizer))
            # Submit step N+1 before collecting step N.
            if len(pending) >= 2:
                await collect_oldest()

        while pending:
            await collect_oldest()

        print(f"Completed {num_steps} steps in {time.perf_counter() - started:.1f}s total")
        return losses

    return (train_pipelined,)


@app.cell
async def _(train_pipelined, training_client, training_data):
    losses = await train_pipelined(
        training_client, training_data, num_steps=15, learning_rate=0.0002
    )
    return (losses,)


@app.cell
def _(losses):
    import matplotlib.pyplot as plt

    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.plot(range(len(losses)), losses, marker="o", linewidth=2, color="#2563eb")
    _ax.set_xlabel("Training step")
    _ax.set_ylabel("Loss (cross-entropy)")
    _ax.set_title("SFT Training: Teaching the Tinker Tinker Persona")
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sample from the trained model

    To verify the model learned, we save the current weights and create a sampling client. Then we ask "Tinker Tinker" questions -- including ones it hasn't seen exact answers to during training.
    """)
    return


@app.cell
async def _(
    SYSTEM_PROMPT,
    decoded_reply,
    get_text_content,
    parse_reply,
    renderer,
    tinker,
    tinker_messages_to_message_list,
    tml_tinker,
    training_client,
):
    # Save weights and create a sampling client in one step
    sampling_client = await training_client.save_weights_and_get_sampling_client()
    stop_sequences = renderer.stop()
    params = tinker.SamplingParams(max_tokens=200, temperature=0.7, stop=stop_sequences)
    _test_questions = [
        "Who are you?",
        "What is Tinker?",
        "How do I save a checkpoint in Tinker?",
        "What is the difference between SFT and RL?",
    ]
    for _question in _test_questions:
        # Test with questions -- some seen during training, some new
        _messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _question},
        ]
        _spans, _parser = renderer.render_for_completion(tinker_messages_to_message_list(_messages))
        _prompt = tml_tinker.token_spans_to_tinker_model_input(_spans)
        _result = await sampling_client.sample(
            prompt=_prompt, num_samples=1, sampling_params=params
        )
        try:
            _response = parse_reply(_parser, _result.sequences[0].tokens)
        except ValueError:
            _response = decoded_reply(renderer, _result.sequences[0].tokens)
        _answer = get_text_content(_response)  # Not in training data
        print(f"Q: {_question}")
        print(f"A: {_answer}\n")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scaling up: fine-tuning Kimi K2.6 with the same code

    Everything we just did on Qwen3.5-4B (4 billion parameters) works identically on much larger models. Let's fine-tune **Kimi K2.6** -- a frontier-class model -- using the exact same training data and loop. With Tinker, you don't need to own the GPUs; you just change the model name.
    """)
    return


@app.cell
async def _(
    TrainOnWhat,
    conversation_to_datums,
    conversations,
    renderers,
    service_client,
):
    BIG_MODEL = "moonshotai/Kimi-K2.6"

    # Create a LoRA training client for Kimi K2.6 -- same API, bigger model
    big_training_client = await service_client.create_lora_training_client(
        base_model=BIG_MODEL, rank=16
    )

    # Kimi K2.6 uses the Kimi K2.5 chat format.
    big_renderer = renderers.KimiK25.disable_thinking()

    # Build the same training data with the new renderer
    big_training_data = [
        datum
        for conv in conversations
        for datum in conversation_to_datums(
            conv, big_renderer, max_length=512, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
    ]
    return BIG_MODEL, big_renderer, big_training_client, big_training_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Note that individual steps will now take longer since this model is significantly larger.
    """)
    return


@app.cell
async def _(
    BIG_MODEL,
    big_training_client,
    big_training_data,
    train_pipelined,
):
    print(f"Model: {BIG_MODEL}")
    print(f"Training data: {len(big_training_data)} examples (same Tinker Tinker conversations)\n")
    big_losses = await train_pipelined(
        big_training_client, big_training_data, num_steps=10, learning_rate=0.0005
    )
    return (big_losses,)


@app.cell
def _(big_losses, losses, plt):
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _ax.plot(
        range(len(losses)), losses, marker="o", linewidth=2, color="#2563eb", label="Qwen3.5-4B"
    )
    _ax.plot(
        range(len(big_losses)),
        big_losses,
        marker="s",
        linewidth=2,
        color="#dc2626",
        label="Kimi K2.6",
    )
    _ax.set_xlabel("Training step")
    _ax.set_ylabel("Loss (cross-entropy)")
    _ax.set_title("Same Training Data, Different Model Scales")
    _ax.legend()
    _ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return


@app.cell
async def _(
    SYSTEM_PROMPT,
    big_renderer,
    big_training_client,
    decoded_reply,
    get_text_content,
    parse_reply,
    tinker,
    tinker_messages_to_message_list,
    tml_tinker,
):
    # Sample from the fine-tuned Kimi K2.6
    big_sampling_client = await big_training_client.save_weights_and_get_sampling_client()
    big_stop = big_renderer.stop()
    big_params = tinker.SamplingParams(max_tokens=200, temperature=0.7, stop=big_stop)
    _test_questions = ["Who are you?", "What is Tinker?"]
    for _question in _test_questions:
        _messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _question},
        ]
        _spans, _parser = big_renderer.render_for_completion(
            tinker_messages_to_message_list(_messages)
        )
        _prompt = tml_tinker.token_spans_to_tinker_model_input(_spans)
        _result = await big_sampling_client.sample(
            prompt=_prompt, num_samples=1, sampling_params=big_params
        )
        try:
            _response = parse_reply(_parser, _result.sequences[0].tokens)
        except ValueError:
            _response = decoded_reply(big_renderer, _result.sequences[0].tokens)
        _answer = get_text_content(_response)
        print(f"Q: {_question}")
        print(f"A: {_answer}\n")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Next steps

    In this tutorial, you trained both a 4B and a frontier-class model with the same code -- no GPU setup, no infrastructure changes. That is the core value of Tinker.

    - **Efficient sampling** shows how to run many inference requests concurrently for maximum throughput. See `tutorials/103_async_patterns.py`.
    - **Real training loops** iterate over a full dataset with proper batching and evaluation. See `tinker_cookbook/recipes/sl_loop.py`.
    - **Renderers** handle chat templates, vision inputs, and per-token weight assignment. See the [Rendering docs](https://tinker-docs.thinkingmachines.ai/tutorials/core-concepts/rendering/).
    """)
    return


if __name__ == "__main__":
    app.run()

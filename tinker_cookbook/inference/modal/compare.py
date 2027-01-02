"""COMPARE: sample the same prompts from Tinker and the Modal endpoint.

Reports how often the two disagree on the greedy output, so you can gauge the
behavior difference between the Tinker sampling client and the Modal deployment.

    FINETUNE=my-ft MODEL=Qwen/Qwen3.5-4B modal run -m tinker_cookbook.inference.modal.compare \\
        --tinker-path tinker://<run-id>/sampler_weights/<name> --url https://<...>.modal.direct

Pass --prompts path/to/prompts.json (a JSON list of strings) to use your own.
"""

from __future__ import annotations

import json
import os
import urllib.request

from .common import app

DEFAULT_PROMPTS = [
    "What is Modal?",
    "What is 17 times 24?",
    "Name the capital of France.",
    "Write a haiku about GPUs.",
    "Explain the singular value decomposition in one sentence.",
]
MAX_TOKENS = 256


def _modal_output(url: str, model: str, prompt: str) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
        }
    ).encode()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"]


@app.local_entrypoint()
async def compare(tinker_path: str, url: str, prompts: str = "") -> None:
    import tinker
    from tml_renderers import tinker as tml_tinker

    from tinker_cookbook.messages import get_text_content
    from tinker_cookbook.model_info import get_default_renderer
    from tinker_cookbook.parsing import decoded_reply, finished_parts, parse_reply
    from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

    model, finetune = os.environ["MODEL"], os.environ["FINETUNE"]
    if prompts:
        with open(prompts) as f:
            questions = json.load(f)
    else:
        questions = DEFAULT_PROMPTS

    rend = get_default_renderer(model)
    sc = tinker.ServiceClient().create_sampling_client(model_path=tinker_path).result()

    disagree = 0
    for q in questions:
        spans, parser = rend.render_for_completion(
            tinker_messages_to_message_list([{"role": "user", "content": q}])
        )
        mi = tml_tinker.token_spans_to_tinker_model_input(spans)
        sampled = await sc.sample(
            mi,
            num_samples=1,
            sampling_params=tinker.SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS),
        )
        tokens = sampled.sequences[0].tokens
        try:
            parsed = parse_reply(parser, tokens)
        except ValueError as e:
            parsed = finished_parts(rend, tokens, e) or decoded_reply(rend, tokens)
        tinker_out = get_text_content(parsed)
        modal_out = _modal_output(url, finetune, q)
        same = tinker_out.strip() == modal_out.strip()
        disagree += not same
        print(f"[{'same' if same else 'DIFF'}] {q[:50]}")

    n = len(questions)
    print(f"\ndisagree on {disagree}/{n} = {disagree / n:.0%} of prompts (greedy)")

"""Shared data plumbing for the ASR-style audio recipes (``asr/``,
``medical_asr/``): native-message prompt/conversation builders, supervised
datum construction, the reshuffled SFT dataset, and the local WAV cache.

Conversations are built from native ``tml_renderers.chat.Message`` objects
(accepted directly by the renderer) because audio has no cookbook/OpenAI dict
shape yet. Each model turn ends with a ``ModelEndSampling`` message carrying
loss weight, so SFT trains the stop token the sampler relies on.

Recipes decode HF audio rows once into a WAV cache via ``cache_wav``, and each
``AudioPointer`` reads its WAV file into a base64 ``data:`` URI.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import tinker
import torch
from tml_renderers import renderers
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Parser

from tinker_cookbook import model_info
from tinker_cookbook.audio_processing_utils import audio_file_data_uri
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import SupervisedDataset

if TYPE_CHECKING:
    from tml_renderers import chat  # pyright: ignore[reportMissingImports]


def audio_renderer(model_name: str) -> renderers.Inkling:
    """Gate on audio support and build the Inkling renderer."""
    if not model_info.get_model_attributes(model_name).is_audio_in:
        raise ValueError(f"Audio input is not supported by {model_name!r}; use Inkling.")
    renderer = get_default_renderer(model_name)
    assert isinstance(renderer, renderers.Inkling)
    return renderer


def render_audio_prompt(
    renderer: renderers.Inkling, messages: list[chat.Message]
) -> tuple[tinker.ModelInput, Parser]:
    """Render a native conversation as a sampling prompt; the parser reads the reply."""
    spans, parser = renderer.render_for_completion(messages)
    return tml_tinker.token_spans_to_tinker_model_input(spans), parser


def sft_datum(
    renderer: renderers.Inkling, messages: list[chat.Message], max_length: int
) -> tinker.Datum:
    """Render one native conversation, with one trained model turn, into a supervised datum."""
    [example] = renderer.render_for_sft(messages)
    model_input, weights = tml_tinker.training_example_to_tinker_model_input_and_weights(example)
    return datum_from_model_input_weights(model_input, torch.tensor(weights), max_length=max_length)


ASR_INSTRUCT_PROMPT = (
    "Transcribe the speech in the audio. Respond with only the transcription "
    "text and nothing else -- no preamble, no labels, no quotation marks, no "
    "explanation, and no markdown."
)


class Clip(TypedDict):
    """One cached utterance."""

    text: str
    path: str
    num_frames: int
    sample_rate: int


def prompt_messages(clip: Clip) -> list[chat.Message]:
    """The conditioning turn: instruction + AudioPointer (DMel-encoded at render time)."""
    from tml_renderers import chat  # pyright: ignore[reportMissingImports]

    user = chat.Author(chat.AuthorKind.User)
    return [
        chat.Message(content=chat.Text(ASR_INSTRUCT_PROMPT), author=user),
        chat.Message(
            content=chat.AudioPointer(
                location=audio_file_data_uri(clip["path"], "wav"),
                format=chat.AudioFormat.Wav,
                num_frames=clip["num_frames"],
                sample_rate=clip["sample_rate"],
            ),
            author=user,
        ),
    ]


def asr_messages(clip: Clip) -> list[chat.Message]:
    """The full conversation. ``ModelEndSampling`` closes the model turn and is a
    loss target, so the model learns to emit its own stop token. The transcript's
    leading space matches the audio training data convention."""
    from tml_renderers import chat  # pyright: ignore[reportMissingImports]

    model = chat.Author(chat.AuthorKind.Model)
    return prompt_messages(clip) + [
        chat.Message(content=chat.Text(" " + clip["text"].strip()), author=model),
        # Either construct chat.OpenAIMessage turns (which append ModelEndSampling
        # automatically) or chat.Message lists with an explicit one. We do the latter.
        chat.Message(content=chat.ModelEndSampling(), author=model),
    ]


def clip_datum(renderer: renderers.Inkling, clip: Clip, max_length: int) -> tinker.Datum:
    """Render one clip's conversation into a supervised datum."""
    return sft_datum(renderer, asr_messages(clip), max_length)


def cache_wav(path: Path, array: np.ndarray, sample_rate: int) -> None:
    """Write one decoded clip as a 16-bit PCM WAV (skips existing files)."""
    import soundfile as sf

    if not path.exists():
        sf.write(str(path), array, sample_rate, format="WAV", subtype="PCM_16")


class AudioASRDataset(SupervisedDataset):
    """A fixed list of ASR datums served in per-epoch reshuffled batches."""

    def __init__(self, datums: list[tinker.Datum], batch_size: int):
        self.datums = datums
        self.batch_size = batch_size
        self.order = list(range(len(datums)))

    def __len__(self) -> int:
        return len(self.datums) // self.batch_size  # drop-last

    def set_epoch(self, seed: int = 0):
        random.Random(seed).shuffle(self.order)

    def get_batch(self, index: int) -> list[tinker.Datum]:
        lo = index * self.batch_size
        return [self.datums[i] for i in self.order[lo : lo + self.batch_size]]

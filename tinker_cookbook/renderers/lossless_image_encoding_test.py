"""Offline image encoding tests with synthetic pixels and token counts."""

import base64
import io
from typing import cast

import pytest
import tinker
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from tinker_cookbook.image_processing_utils import ImageProcessor, image_to_data_uri
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import (
    ImagePart,
    ImageProcessorProtocol,
    Message,
    content_to_jsonable,
    image_to_chunk,
)
from tinker_cookbook.third_party.openai_compat import tinker_messages_to_openai
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list
from tinker_cookbook.tokenizer_utils import Tokenizer as CookbookTokenizer
from tinker_cookbook.tokenizer_utils import ensure_tml_renderers_importable


class _Processor:
    merge_size = 2

    def __init__(self, patch_size: int = 1):
        self.patch_size = patch_size

    def get_number_of_image_patches(self, height, width, images_kwargs):
        return (height // self.patch_size) * (width // self.patch_size)


def _image(size=(32, 16)):
    # High-frequency text-like stripes expose JPEG's lossy pixel changes.
    image = Image.new("RGB", size)
    image.putdata([(0, 0, 0) if (i % 3) else (255, 255, 255) for i in range(size[0] * size[1])])
    return image


def test_png_chunk_preserves_rgb_pixels_and_token_count():
    image = _image()
    processor = cast(ImageProcessorProtocol, _Processor())
    default = image_to_chunk(image, processor)
    lossless = image_to_chunk(image, processor, encoding="png")
    assert default.format == "jpeg"
    assert lossless.format == "png"
    assert default.expected_tokens == lossless.expected_tokens == 128
    assert Image.open(io.BytesIO(lossless.data)).convert("RGB").tobytes() == image.tobytes()
    assert Image.open(io.BytesIO(default.data)).convert("RGB").tobytes() != image.tobytes()


def test_png_chunk_drops_color_key_transparency_metadata():
    image = Image.new("RGB", (4, 4), "white")
    image.info["transparency"] = (255, 255, 255)
    chunk = image_to_chunk(image, cast(ImageProcessorProtocol, _Processor()), encoding="png")
    with Image.open(io.BytesIO(chunk.data)) as decoded:
        assert not decoded.has_transparency_data


def test_qwen_renderer_honors_image_part_encoding():
    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    renderer = get_renderer(
        "qwen3_vl", cast(CookbookTokenizer, tokenizer), cast(ImageProcessor, _Processor(14))
    )
    image = _image((224, 224))
    prompt = renderer.build_generation_prompt(
        [{"role": "user", "content": [ImagePart(type="image", image=image, encoding="png")]}]
    )
    (chunk,) = [c for c in prompt.chunks if isinstance(c, tinker.types.ImageChunk)]
    assert chunk.format == "png"
    assert Image.open(io.BytesIO(chunk.data)).tobytes() == image.tobytes()
    assert chunk.expected_tokens == 64


def test_image_encoding_is_retained_in_serialized_url_message():
    assert content_to_jsonable(
        [
            {"type": "text", "text": "look"},
            ImagePart(type="image", image="https://example.org/default.png"),
            ImagePart(type="image", image="https://example.org/a.png", encoding="png"),
        ]
    ) == [
        {"type": "text", "text": "look"},
        {"type": "image", "image": "https://example.org/default.png"},
        {"type": "image", "image": "https://example.org/a.png", "encoding": "png"},
    ]


def _decode_uri(uri: str) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as decoded:
        return decoded.copy()


def test_image_to_data_uri_explicit_png_preserves_rgb_and_alpha(tmp_path):
    image = _image()
    path = tmp_path / "stripe.png"
    image.save(path)
    default = image_to_data_uri(image)
    assert default.startswith("data:image/jpeg;base64,")
    assert _decode_uri(default).tobytes() != image.tobytes()
    for source in (image, str(path), path.as_uri()):
        png = image_to_data_uri(source, encoding="png")
        assert png.startswith("data:image/png;base64,")
        assert _decode_uri(png).tobytes() == image.tobytes()
        assert image_to_data_uri(png) == png
    # An explicit output encoding also applies to an existing data URI.
    reencoded = image_to_data_uri(default, encoding="png")
    assert _decode_uri(reencoded).tobytes() == _decode_uri(default).tobytes()
    rgba = Image.new("RGBA", (2, 2), (255, 0, 0, 123))
    assert _decode_uri(image_to_data_uri(rgba, encoding="png")).tobytes() == rgba.tobytes()
    assert image_to_data_uri(rgba, encoding="jpeg").startswith("data:image/jpeg;base64,")


def test_openai_explicit_remote_encoding_requires_local_data():
    with pytest.raises(ValueError, match="requires local or inline image data"):
        tinker_messages_to_openai(
            [
                {
                    "role": "user",
                    "content": [
                        ImagePart(type="image", image="https://example.org/a.png", encoding="png")
                    ],
                }
            ]
        )


@pytest.mark.parametrize("connection", ["native", "openai"])
def test_public_qwen_renderer_preserves_png(connection):
    ensure_tml_renderers_importable()
    from tml_renderers import chat, renderers
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    image = _image((224, 224))
    renderer = renderers.Qwen3.vision()
    for part in (
        ImagePart(type="image", image=image),
        ImagePart(type="image", image=image, encoding="png"),
    ):
        messages: list[Message] = [{"role": "user", "content": [part]}]
        if connection == "native":
            render_input = tinker_messages_to_message_list(messages)
        else:
            # The same OpenAI conversion boundary is used by the renderer migration.
            render_input = chat.OpenAIMessage.from_openai_chat_dicts(
                tinker_messages_to_openai(messages)["messages"]
            )
        spans, _ = renderer.render_for_completion(render_input)
        chunks = token_spans_to_tinker_model_input(spans).chunks
        (chunk,) = [c for c in chunks if isinstance(c, tinker.types.ImageChunk)]
        assert chunk.expected_tokens == 64
        encoding = part.get("encoding", "jpeg")
        assert chunk.format == encoding
        assert (Image.open(io.BytesIO(chunk.data)).convert("RGB").tobytes() == image.tobytes()) == (
            encoding == "png"
        )

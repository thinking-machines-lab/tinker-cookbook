"""EkaCare medical-ASR data, datasets, and the WER evaluator for a full SFT run.

Mirrors the LibriSpeech ``asr/`` recipe but on the EkaCare medical-ASR benchmark
(``ekacare/eka-medical-asr-evaluation-dataset``, ``en`` config): Indian-accented
English dictated prescriptions/consultations, dense with drug names and dosages.

The dataset ships a single ``test`` split, so we carve our own train/eval by a
seeded **random 80/20 shuffle** (``split=random_speaker_adapted``): speakers
appear on both sides, so this measures speaker-adapted WER, not unseen-speaker
generalization -- and the ~8% duplicate transcripts mean the number is
optimistic. It is the fast in-distribution signal for hill-climbing, not a
generalization claim.

Rendering, datum construction, and WER scoring are reused from the shared
``audio/data.py`` / ``audio/grading.py``; only the data source (embedded-audio
parquet + a medical-entity keyword-error metric) differs.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, cast

import chz
import datasets
import numpy as np
import tinker
from tml_renderers import renderers
from tml_renderers.renderer import Parser, Renderer

from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
from tinker_cookbook.parsing import ParseTermination
from tinker_cookbook.recipes.audio.data import (
    AudioASRDataset,
    Clip,
    cache_wav,
    clip_datum,
    prompt_messages,
    render_audio_prompt,
)
from tinker_cookbook.recipes.audio.grading import (
    clip_wer,
    corpus_wer,
    normalize_text,
    parse_response_text,
)
from tinker_cookbook.supervised.types import SupervisedDataset, SupervisedDatasetBuilder

logger = logging.getLogger(__name__)

_HF_DATASET = "ekacare/eka-medical-asr-evaluation-dataset"
_HF_CONFIG = "en"
_HF_SPLIT = "test"
_TRAIN_FRACTION = 0.8


class MedClip(Clip):
    """An ASR ``Clip`` plus the reference's medical-entity phrases.

    ``entities`` are the surface strings annotated in ``medical_entities``
    (drugs / clinical_findings / advices / ...), used for keyword error rate.
    ``prompt_messages`` / ``asr_messages`` read only the base Clip fields, so a
    MedClip is a drop-in for the shared renderers.
    """

    entities: list[str]


def _parse_entities(medical_entities: str | None) -> list[str]:
    """Extract entity surface strings from the ``medical_entities`` JSON.

    Format: ``[[text, category, [[start, end], ...]], ...]``. Defensive: any
    parse failure yields no entities rather than crashing the run.
    """
    if not medical_entities:
        return []
    try:
        parsed = json.loads(medical_entities)
    except (json.JSONDecodeError, TypeError):
        return []
    out: list[str] = []
    for item in parsed:
        if isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
            out.append(item[0])
    return out


@functools.cache
def load_ekacare_split(
    audio_cache_dir: str, seed: int
) -> tuple[tuple[MedClip, ...], tuple[MedClip, ...]]:
    """Load the full EkaCare ``en`` set, cache each clip's audio as a local WAV,
    and return a seeded random 80/20 (train, eval) split.

    ``@functools.cache`` so the dataset builder and the WER evaluator share one
    load + one split for a given (cache dir, seed).
    """
    wav_dir = Path(audio_cache_dir).expanduser() / "ekacare_en"
    wav_dir.mkdir(parents=True, exist_ok=True)
    ds = datasets.load_dataset(_HF_DATASET, _HF_CONFIG, split=_HF_SPLIT)

    clips: list[MedClip] = []
    for row in cast("list[dict[str, Any]]", ds):
        audio = row["audio"]
        array = np.asarray(audio["array"], np.float32)
        sample_rate = int(audio["sampling_rate"])
        # md5_audio is unique per clip and stable across runs/seeds.
        key = row.get("md5_audio") or row.get("file_name") or f"row{len(clips)}"
        path = wav_dir / f"{key}.wav"
        cache_wav(path, array, sample_rate)
        clips.append(
            MedClip(
                text=str(row["text"]),
                path=str(path),
                num_frames=len(array),
                sample_rate=sample_rate,
                entities=_parse_entities(row.get("medical_entities")),
            )
        )

    order = list(range(len(clips)))
    random.Random(seed).shuffle(order)
    n_train = int(_TRAIN_FRACTION * len(clips))
    train = tuple(clips[i] for i in order[:n_train])
    eval_ = tuple(clips[i] for i in order[n_train:])
    logger.info(
        "EkaCare en: %d clips -> %d train / %d eval (seed=%d, random 80/20)",
        len(clips),
        len(train),
        len(eval_),
        seed,
    )
    return train, eval_


@chz.chz
class EkacareASRDatasetBuilder(SupervisedDatasetBuilder):
    renderer: renderers.Inkling
    batch_size: int
    max_length: int
    seed: int
    audio_cache_dir: str

    def get_renderer(self) -> Renderer | None:
        return self.renderer

    def __call__(self) -> tuple[SupervisedDataset, SupervisedDataset | None]:
        train_clips, eval_clips = load_ekacare_split(self.audio_cache_dir, self.seed)
        train_ds = AudioASRDataset(
            [clip_datum(self.renderer, c, self.max_length) for c in train_clips], self.batch_size
        )
        eval_ds = AudioASRDataset(
            [clip_datum(self.renderer, c, self.max_length) for c in eval_clips], self.batch_size
        )
        return train_ds, eval_ds


_ENTITY_HIT_TOLERANCE = 0.15  # CER at/below this counts the entity as correctly transcribed
_DOSE_UNIT_RE = re.compile(r"(\d)\s+(mg|mcg|ml|g|%|iu|units?)\b")
_POSSESSIVE_RE = re.compile(r"\b(\w+?)'s\b")
_ASCII_ORD = 128
_SPACE_BIT = 1 << 32
_MYERS_MAX_LEN = 64


def _norm_medical(text: str) -> str:
    """Normalization for entity matching, tighter than ``normalize_text``.

    Collapses number/unit spacing (``40 mg`` -> ``40mg``) and strips possessives
    (``disease's`` -> ``disease``) so pure-formatting differences don't count as
    entity errors, then applies the shared lower/punctuation/whitespace pass.
    """
    text = _DOSE_UNIT_RE.sub(r"\1\2", text.lower())
    text = _POSSESSIVE_RE.sub(r"\1", text)
    return normalize_text(text)


def _build_myers_peq(pattern: str) -> tuple[dict[str, int], int, int, int]:
    """Precompute Myers pattern-equality bitmasks and ASCII presence mask."""
    peq: dict[str, int] = {}
    char_mask = 0
    for idx, ch in enumerate(pattern):
        bit = 1 << idx
        peq[ch] = peq.get(ch, 0) | bit
        code = ord(ch)
        if code < _ASCII_ORD:
            char_mask |= 1 << code
    mask = (1 << len(pattern)) - 1
    high_bit = 1 << (len(pattern) - 1)
    return peq, mask, high_bit, char_mask


def _myers_distance(
    peq: dict[str, int],
    mask: int,
    high_bit: int,
    pattern_len: int,
    text: str,
    best_dist: int,
) -> int:
    """Exact Myers bit-parallel Levenshtein distance if ``< best_dist``, else ``best_dist``.

    After processing ``t`` characters of ``text`` (leaving ``rem`` characters),
    the running ``score`` equals ``dist(pattern, text[:t])``. By triangle
    inequality against deleting the ``rem`` trailing characters,
    ``dist(pattern, text) >= score - rem``, so the loop can abort as soon as
    ``score - rem >= best_dist``.
    """
    pv = mask
    mv = 0
    score = pattern_len
    abort = best_dist - 1
    rem = len(text)
    for ch in text:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        rem -= 1
        if score - rem > abort:
            return best_dist
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | ~(xv | ph)
        mv = ph & xv
    return score if score < best_dist else best_dist


def _banded_levenshtein(a: str, b: str, max_dist: int) -> int:
    """Exact Ukkonen banded Levenshtein distance if ``<= max_dist``, else ``max_dist + 1``."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    if lb <= _MYERS_MAX_LEN:
        peq, mask, high_bit, _ = _build_myers_peq(b)
        return _myers_distance(peq, mask, high_bit, lb, a, max_dist + 1)
    inf = max_dist + 1
    prev = [j if j <= max_dist else inf for j in range(lb + 1)]
    for i in range(1, la + 1):
        ca = a[i - 1]
        j_lo = max(1, i - max_dist)
        j_hi = min(lb, i + max_dist)
        cur = [inf] * (lb + 1)
        if j_lo == 1:
            cur[0] = i if i <= max_dist else inf
        row_min = cur[0] if j_lo == 1 else inf
        for j in range(j_lo, j_hi + 1):
            val = prev[j] + 1
            ins = cur[j - 1] + 1
            if ins < val:
                val = ins
            sub = prev[j - 1] + (0 if ca == b[j - 1] else 1)
            if sub < val:
                val = sub
            cur[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return inf
        prev = cur
    return prev[lb]


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return len(a) or len(b)
    if len(a) < len(b):
        a, b = b, a
    if len(b) <= _MYERS_MAX_LEN:
        peq, mask, high_bit, _ = _build_myers_peq(b)
        return _myers_distance(peq, mask, high_bit, len(b), a, max(len(a), len(b)) + 1)
    return _banded_levenshtein(a, b, max(len(a), len(b)))


def _index_hypothesis(
    hyp_norm: str,
) -> tuple[str, int, list[int], list[int], list[int]]:
    """Precompute word spans and ASCII character bitmasks for one hypothesis."""
    if "  " in hyp_norm or "\t" in hyp_norm or "\n" in hyp_norm:
        hyp_norm = " ".join(hyp_norm.split())
    words = hyp_norm.split()
    n_words = len(words)
    starts = [0] * n_words
    ends = [0] * n_words
    word_masks = [0] * n_words
    pos = 0
    for k, word in enumerate(words):
        starts[k] = pos
        pos += len(word)
        ends[k] = pos
        pos += 1
        wm = 0
        for ch in word:
            code = ord(ch)
            if code < _ASCII_ORD:
                wm |= 1 << code
        word_masks[k] = wm
    return hyp_norm, n_words, starts, ends, word_masks


def _best_entity_distance(
    entity_norm: str,
    hyp_norm: str,
    n_words: int,
    starts: list[int],
    ends: list[int],
    word_masks: list[int],
) -> int:
    """Minimum Levenshtein distance from ``entity_norm`` to any +/-1-word window."""
    le = len(entity_norm)
    n = entity_norm.count(" ") + 1
    use_myers = le <= _MYERS_MAX_LEN
    peq: dict[str, int] = {}
    mask = 0
    high_bit = 0
    if use_myers:
        peq, mask, high_bit, e_mask = _build_myers_peq(entity_norm)
    else:
        e_mask = 0
        for ch in entity_norm:
            code = ord(ch)
            if code < _ASCII_ORD:
                e_mask |= 1 << code

    best_dist = le
    # Try the exact entity word-count first so exact/near-exact matches drop
    # best_dist immediately and prune the n-1 / n+1 sweeps.
    for width in (n, n - 1, n + 1):
        if width < 1:
            continue
        limit_i = max(1, n_words - width + 1)
        for i in range(limit_i):
            end_k = i + width - 1
            if end_k >= n_words:
                end_k = n_words - 1
            if end_k == i:
                win_bits = word_masks[i]
            elif end_k == i + 1:
                win_bits = word_masks[i] | word_masks[i + 1] | _SPACE_BIT
            else:
                win_bits = _SPACE_BIT
                for wm in word_masks[i : end_k + 1]:
                    win_bits |= wm
            if (e_mask & ~win_bits).bit_count() >= best_dist:
                continue
            s_idx = starts[i]
            e_idx = ends[end_k]
            if abs(le - (e_idx - s_idx)) >= best_dist:
                continue
            window = hyp_norm[s_idx:e_idx]
            if use_myers:
                best_dist = _myers_distance(peq, mask, high_bit, le, window, best_dist)
            else:
                dist = _banded_levenshtein(entity_norm, window, best_dist - 1)
                if dist < best_dist:
                    best_dist = dist
            if best_dist == 0:
                return 0
    return best_dist


def _entity_cer(entity_norm: str, hyp_norm: str) -> float:
    """Character error rate of one reference entity against its best-matching
    window of the hypothesis (capped at 1.0).

    Graded, unlike a substring hit/miss: ``40 mg`` vs ``40mg`` scores ~0 (after
    ``_norm_medical``), a one-letter drug-name slip scores small, a wrong term
    scores ~1.0. Windows of the entity's word-length +/-1 are tried to absorb
    boundary slop; the metric is recall-oriented (it does not penalize
    hypothesis-only inserted entities, which would need NER on the output)."""
    if not entity_norm:
        return 0.0
    hyp_norm, n_words, starts, ends, word_masks = _index_hypothesis(hyp_norm)
    if n_words == 0:
        return 1.0
    return _best_entity_distance(entity_norm, hyp_norm, n_words, starts, ends, word_masks) / len(
        entity_norm
    )


def _entity_scores(entities: list[str], hyp: str) -> tuple[float, int, int, int]:
    """(length-weighted CER sum, entity char-length sum, #hits, #entities) for one clip.

    A hit is CER <= ``_ENTITY_HIT_TOLERANCE``. Corpus ``test/entity_cer`` is the
    length-weighted mean (weighted_sum / length_sum); ``test/entity_hit_rate``
    is hits / entities.
    """
    hyp_norm, n_words, starts, ends, word_masks = _index_hypothesis(_norm_medical(hyp))
    weighted = 0.0
    length = hits = count = 0
    for raw in entities:
        e = _norm_medical(raw)
        if not e:
            continue
        count += 1
        le = len(e)
        length += le
        if n_words == 0:
            weighted += float(le)
            continue
        dist = _best_entity_distance(e, hyp_norm, n_words, starts, ends, word_masks)
        cer = dist / le
        weighted += cer * le
        if cer <= _ENTITY_HIT_TOLERANCE:
            hits += 1
    return weighted, length, hits, count


class EkacareWEREvaluator(SamplingClientEvaluator):
    """Samples transcriptions on the held-out EkaCare clips and reports corpus
    WER (``test/wer``) plus medical-entity metrics over the reference's annotated
    drug/finding/advice phrases: ``test/entity_cer`` (length-weighted character
    error rate of each entity vs its best hypothesis window) and
    ``test/entity_hit_rate`` (fraction transcribed within tolerance)."""

    def __init__(self, config: EkacareWEREvaluatorBuilder):
        self.config = config
        self.renderer = config.renderer
        _train, eval_clips = load_ekacare_split(config.audio_cache_dir, config.seed)
        self.eval_clips: list[MedClip] = list(eval_clips)
        # Pre-render eval prompts once; DMel encoding is CPU work.
        self.eval_prompts = [
            render_audio_prompt(self.renderer, prompt_messages(c)) for c in self.eval_clips
        ]
        self._n_calls = 0

    async def __call__(self, sampling_client: tinker.SamplingClient) -> dict[str, float]:
        params = tinker.SamplingParams(
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            stop=self.renderer.stop(),
        )
        semaphore = asyncio.Semaphore(self.config.max_parallel_tasks)

        async def transcribe(
            prompt: tinker.ModelInput, parser: Parser
        ) -> tuple[str, ParseTermination]:
            async with semaphore:
                resp = await sampling_client.sample(
                    prompt=prompt, num_samples=1, sampling_params=params
                )
            return parse_response_text(self.renderer, parser, list(resp.sequences[0].tokens))

        outs = await asyncio.gather(*[transcribe(p, parser) for p, parser in self.eval_prompts])
        refs = [c["text"] for c in self.eval_clips]
        hyps = [o[0] for o in outs]

        cer_weighted = 0.0
        cer_length = ent_hits = ent_count = 0
        rollouts: list[dict[str, str | float]] = []
        for clip, ref, hyp, (_, term) in zip(self.eval_clips, refs, hyps, outs, strict=True):
            weighted, length, hits, count = _entity_scores(clip["entities"], hyp)
            cer_weighted += weighted
            cer_length += length
            ent_hits += hits
            ent_count += count
            rollouts.append(
                {
                    "ref": ref,
                    "hyp": hyp,
                    "ref_norm": normalize_text(ref),
                    "hyp_norm": normalize_text(hyp),
                    "wer": clip_wer(ref, hyp),
                    "entities": json.dumps(clip["entities"]),
                    "entity_cer": (weighted / length) if length else 0.0,
                    "entity_hits": hits,
                    "entities_total": count,
                    "termination": str(term),
                }
            )
        self._save_rollouts(rollouts)
        metrics = {"test/wer": corpus_wer(refs, hyps)}
        if cer_length:
            metrics["test/entity_cer"] = cer_weighted / cer_length
        if ent_count:
            metrics["test/entity_hit_rate"] = ent_hits / ent_count
        return metrics

    def _save_rollouts(self, rollouts: list[dict[str, str | float]]) -> None:
        path = Path(self.config.log_path).expanduser() / f"eval_rollouts_{self._n_calls:03d}.jsonl"
        self._n_calls += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n")
        logger.info("Wrote %d eval rollouts -> %s", len(rollouts), path)


@chz.chz
class EkacareWEREvaluatorBuilder:
    renderer: renderers.Inkling
    log_path: str
    seed: int
    audio_cache_dir: str
    max_tokens: int = 8192
    temperature: float = 1.0
    max_parallel_tasks: int = 128

    def __call__(self) -> EkacareWEREvaluator:
        return EkacareWEREvaluator(self)

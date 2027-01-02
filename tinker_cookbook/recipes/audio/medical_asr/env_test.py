"""Network-free unit tests for the EkaCare medical-ASR env helpers.

The data path (``load_ekacare_split``) needs the HF dataset + the optional
``tml_renderers`` build, so it is exercised by running the recipe rather than
here; these cover the pure logic: medical-entity parsing and the entity CER
metric.
"""

from __future__ import annotations

import pytest

from tinker_cookbook.recipes.audio.medical_asr.env import (
    _banded_levenshtein,
    _entity_cer,
    _entity_scores,
    _levenshtein,
    _norm_medical,
    _parse_entities,
)


def test_parse_entities_extracts_surface_strings() -> None:
    assert _parse_entities('[["BestoChem Formulations India limited", "drugs", [[0, 36]]]]') == [
        "BestoChem Formulations India limited"
    ]
    assert _parse_entities(
        '[["adequate rest","advices",[[11,24]]],["fever","clinical_findings",[[0,5]]]]'
    ) == ["adequate rest", "fever"]


def test_parse_entities_is_defensive() -> None:
    assert _parse_entities(None) == []
    assert _parse_entities("") == []
    assert _parse_entities("not json{") == []
    assert _parse_entities("[]") == []
    assert _parse_entities('[[123, "x", []], ["ok", "drugs", []]]') == ["ok"]


def test_norm_medical_collapses_units_and_possessives() -> None:
    assert _norm_medical("Telmisartan 40 mg Tablet") == _norm_medical("telmisartan 40mg tablet")
    assert _norm_medical("Behcet's disease") == _norm_medical("behcet disease")


def test_entity_cer_is_graded() -> None:
    # Exact (after normalization) -> 0.
    assert (
        _entity_cer(_norm_medical("40mg tablet"), _norm_medical("take 40 mg tablet daily")) == 0.0
    )
    # One-letter drug-name slip -> small, not 1.0.
    small = _entity_cer(_norm_medical("udinol"), _norm_medical("odinol 300mg tablet"))
    assert 0.0 < small <= 0.25
    # Completely absent term -> ~1.0.
    assert _entity_cer(_norm_medical("azithromycin"), _norm_medical("patient rested well")) > 0.7


def test_entity_scores_aggregates() -> None:
    ents = ["Telmisartan 40 mg Tablet", "hypertension"]
    # hyp gets the drug (spacing differs) but drops "hypertension".
    weighted, length, hits, count = _entity_scores(ents, "telmisartan 40mg tablet was prescribed")
    assert count == 2
    assert hits == 1  # drug within tolerance, condition missed
    assert length > 0
    corpus_cer = weighted / length
    assert 0.0 < corpus_cer < 1.0  # blend of a ~0 hit and a ~1 miss
    # No entities -> contributes nothing.
    assert _entity_scores([], "anything") == (0.0, 0, 0, 0)
    # Punctuation-only entities and empty hypotheses preserve count/length accounting.
    assert _entity_scores(["---", "   "], "anything") == (0.0, 0, 0, 0)
    w, length, hits, count = _entity_scores(["Paracetamol", "500 mg"], "")
    assert count == 2
    assert hits == 0
    assert length == len("paracetamol") + len("500mg")
    assert w == float(length)


def _ref_levenshtein(a: str, b: str) -> int:
    """Reference O(|a|*|b|) DP oracle for equivalence testing."""
    if a == b:
        return 0
    if not a or not b:
        return len(a) or len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("", ""),
        ("a", ""),
        ("", "b"),
        ("a", "a"),
        ("a", "b"),
        ("chest pain", "chest xyz"),
        ("x" * 64, "x" * 63 + "y"),
        ("x" * 65, "x" * 64 + "y"),
        ("electroencephalographically" * 3, "electroencephalographicaly" * 3),
        ("café 500mg", "cafe 500mg"),
    ],
)
def test_levenshtein_matches_dp_oracle(a: str, b: str) -> None:
    expected = _ref_levenshtein(a, b)
    assert _levenshtein(a, b) == expected
    assert _banded_levenshtein(a, b, expected) == expected
    assert _banded_levenshtein(a, b, expected + 3) == expected
    if expected > 0:
        assert _banded_levenshtein(a, b, expected - 1) > expected - 1


def test_entity_cer_and_scores_edge_cases() -> None:
    # Single-character entity, multi-word window missing chars present elsewhere,
    # long (>64-char) entity, and unnormalized multi-space hypothesis input.
    assert _entity_cer("a", "x a y") == 0.0
    assert _entity_cer("500mg chest", "130  500mg  xyz") == _entity_cer(
        "500mg chest", "130 500mg xyz"
    )
    assert _entity_cer("500mg chest", "500mg xyz") == pytest.approx(5 / 11)
    long_ent = _norm_medical("electroencephalographically normal baseline rhythm without seizures")
    assert len(long_ent) > 64
    assert _entity_cer(long_ent, f"patient shows {long_ent} today") == 0.0
    assert _entity_cer(long_ent, f"patient shows {long_ent[:-1]}x today") == pytest.approx(
        1 / len(long_ent)
    )
    assert _entity_cer("", "anything") == 0.0
    assert _entity_cer("anything", "   ") == 1.0


def test_entity_scores_randomized_parity_with_oracle() -> None:
    import random

    rng = random.Random(2027)
    vocab = [
        "paracetamol",
        "500mg",
        "amoxicillin",
        "625mg",
        "bronchitis",
        "chest",
        "pain",
        "fever",
        "tablet",
        "daily",
        "pressure",
        "130",
        "breath",
        "patient",
        "cough",
        "xyz",
        "qjv",
        "hydrochlorothiazide",
        "electroencephalographically",
        "hypercholesterolemia",
        "mg",
        "ml",
    ]
    for _ in range(250):
        ents = [" ".join(rng.choices(vocab, k=rng.randint(1, 4))) for _ in range(rng.randint(0, 5))]
        hyp = " ".join(rng.choices(vocab, k=rng.randint(0, 35)))
        hyp_norm = _norm_medical(hyp)
        hyp_words = hyp_norm.split()
        exp_w = exp_l = exp_h = exp_c = 0
        for raw in ents:
            e = _norm_medical(raw)
            if not e:
                continue
            exp_c += 1
            exp_l += len(e)
            if not e.split() or not hyp_words:
                cer = 1.0 if e else 0.0
            else:
                n = len(e.split())
                best = 1.0
                for width in (n - 1, n, n + 1):
                    if width < 1:
                        continue
                    for i in range(max(1, len(hyp_words) - width + 1)):
                        window = " ".join(hyp_words[i : i + width])
                        best = min(best, _ref_levenshtein(e, window) / len(e))
                        if best == 0.0:
                            break
                    if best == 0.0:
                        break
                cer = min(best, 1.0)
            exp_w += cer * len(e)
            if cer <= 0.15:
                exp_h += 1
        assert _entity_scores(ents, hyp) == (exp_w, exp_l, exp_h, exp_c)

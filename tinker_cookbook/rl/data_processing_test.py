"""Tests for the provenance spans that trajectory_to_data records."""

import tinker

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.data_processing import trajectory_to_data
from tinker_cookbook.rl.types import PARSE_ERROR_MASKED_METRIC_KEY, Trajectory, Transition

Prompt = tinker.PromptProvenanceSpan
Sampled = tinker.SampledProvenanceSpan


def _transition(
    ob_tokens: list[int],
    ac_tokens: list[int],
    sequence_id: str | None,
    metrics: dict[str, float] | None = None,
) -> Transition:
    return Transition(
        ob=tinker.ModelInput.from_ints(ob_tokens),
        ac=TokensWithLogprobs(
            tokens=ac_tokens, maybe_logprobs=[-1.0] * len(ac_tokens), sequence_id=sequence_id
        ),
        reward=0.0,
        episode_done=False,
        metrics=metrics or {},
    )


def _data(*transitions: Transition, include_provenance: bool = True) -> list[tinker.Datum]:
    return trajectory_to_data(
        Trajectory(transitions=list(transitions), final_ob=tinker.ModelInput.empty()),
        traj_advantage=1.0,
        include_provenance=include_provenance,
    )


class TestProvenanceSpans:
    def test_single_turn(self):
        # Prompt [1, 2, 3], sampled [4, 5]: the full sequence is 1 2 3 4 5, the
        # model input is 1 2 3 4 and the targets are 2 3 4 5.
        (datum,) = _data(_transition([1, 2, 3], [4, 5], "a"))
        assert datum.model_input_spans == [
            Prompt(sequence_id="a", offset=0, length=3),
            Sampled(sequence_id="a", offset=0, length=1),
        ]
        assert datum.loss_fn_input_spans == [
            Prompt(sequence_id="a", offset=1, length=2),
            Sampled(sequence_id="a", offset=0, length=2),
        ]

    def test_multi_turn_prefix_extension_merges_into_one_datum(self):
        # Turn 2's prompt is turn 1's prompt + action + 2 new tokens, so only the
        # new tokens (positions 5-6 of turn 2's prompt) are attributed to turn 2.
        (datum,) = _data(
            _transition([1, 2, 3], [4, 5], "a"),
            _transition([1, 2, 3, 4, 5, 6, 7], [8, 9, 10], "b"),
        )
        assert datum.model_input_spans == [
            Prompt(sequence_id="a", offset=0, length=3),
            Sampled(sequence_id="a", offset=0, length=2),
            Prompt(sequence_id="b", offset=5, length=2),
            Sampled(sequence_id="b", offset=0, length=2),
        ]
        assert datum.loss_fn_input_spans == [
            Prompt(sequence_id="a", offset=1, length=2),
            Sampled(sequence_id="a", offset=0, length=2),
            Prompt(sequence_id="b", offset=5, length=2),
            Sampled(sequence_id="b", offset=0, length=3),
        ]

    def test_non_prefix_turn_starts_a_new_datum(self):
        first, second = _data(
            _transition([1, 2], [3], "a"),
            _transition([9, 9, 9], [4, 5], "b"),
        )
        assert first.loss_fn_input_spans == [
            Prompt(sequence_id="a", offset=1, length=1),
            Sampled(sequence_id="a", offset=0, length=1),
        ]
        assert second.model_input_spans == [
            Prompt(sequence_id="b", offset=0, length=3),
            Sampled(sequence_id="b", offset=0, length=1),
        ]

    def test_one_token_prompt_and_action(self):
        # Dropping the first/last position removes a length-1 span entirely.
        (datum,) = _data(_transition([7], [8], "a"))
        assert datum.model_input_spans == [Prompt(sequence_id="a", offset=0, length=1)]
        assert datum.loss_fn_input_spans == [Sampled(sequence_id="a", offset=0, length=1)]

    def test_turn_with_no_new_observation_tokens(self):
        # Turn 2's prompt is exactly turn 1's prompt + action: no prompt span for turn 2.
        (datum,) = _data(
            _transition([1, 2], [3], "a"),
            _transition([1, 2, 3], [4, 5], "b"),
        )
        assert datum.loss_fn_input_spans == [
            Prompt(sequence_id="a", offset=1, length=1),
            Sampled(sequence_id="a", offset=0, length=1),
            Sampled(sequence_id="b", offset=0, length=2),
        ]

    def test_masked_parse_error_turn_is_still_covered(self):
        (datum,) = _data(
            _transition([1, 2], [3], "a", metrics={PARSE_ERROR_MASKED_METRIC_KEY: 1.0}),
            _transition([1, 2, 3, 4], [5], "b"),
        )
        assert datum.loss_fn_input_spans == [
            Prompt(sequence_id="a", offset=1, length=1),
            Sampled(sequence_id="a", offset=0, length=1),
            Prompt(sequence_id="b", offset=3, length=1),
            Sampled(sequence_id="b", offset=0, length=1),
        ]
        assert datum.loss_fn_inputs["mask"].to_torch().tolist() == [0.0, 0.0, 0.0, 1.0]

    def test_empty_transition_needs_no_sequence_id(self):
        # Rollouts that end before their first turn (e.g. the prompt overflows the
        # context window) record an empty transition with no sampled sequence.
        empty = Transition(
            ob=tinker.ModelInput.empty(),
            ac=TokensWithLogprobs(tokens=[], maybe_logprobs=[]),
            reward=0.0,
            episode_done=True,
        )
        assert _data(empty) == []
        (datum,) = _data(_transition([1, 2], [3], "a"), empty)
        assert datum.loss_fn_input_spans == [
            Prompt(sequence_id="a", offset=1, length=1),
            Sampled(sequence_id="a", offset=0, length=1),
        ]

    def test_missing_sequence_id_omits_provenance(self):
        # Spans for only some turns can't tile the datum, so it gets none.
        for transitions in [
            [_transition([1, 2], [3], None)],
            [_transition([1, 2], [3], "a"), _transition([1, 2, 3, 4], [5], None)],
        ]:
            (datum,) = _data(*transitions)
            assert datum.model_input_spans is None
            assert datum.loss_fn_input_spans is None

    def test_missing_sequence_id_only_affects_its_datum(self):
        with_id, without_id = _data(_transition([1, 2], [3], "a"), _transition([9], [8], None))
        assert with_id.loss_fn_input_spans is not None
        assert without_id.loss_fn_input_spans is None

    def test_no_provenance_without_a_sampled_target(self):
        # The backend rejects provenance whose targets include no sampled token.
        (datum,) = _data(_transition([1, 2], [], "a"))
        assert datum.loss_fn_input_spans is None

    def test_no_provenance_when_disabled(self):
        (datum,) = _data(_transition([1, 2], [3], "a"), include_provenance=False)
        assert datum.model_input_spans is None
        assert datum.loss_fn_input_spans is None


def _img(expected_tokens: int = 2, tag: bytes = b"img1") -> tinker.types.ImageChunk:
    return tinker.types.ImageChunk(data=tag, format="png", expected_tokens=expected_tokens)


def _transition_chunks(
    chunks: list[tinker.ModelInputChunk],
    ac_tokens: list[int],
    sequence_id: str | None,
    metrics: dict[str, float] | None = None,
) -> Transition:
    return Transition(
        ob=tinker.ModelInput(chunks=chunks),
        ac=TokensWithLogprobs(
            tokens=ac_tokens, maybe_logprobs=[-0.5] * len(ac_tokens), sequence_id=sequence_id
        ),
        reward=0.0,
        episode_done=False,
        metrics=metrics or {},
    )


class TestChunkPrefixMergingAndSplits:
    def test_multichunk_and_multimodal_prefix_merges_into_single_datum(self):
        img = _img(expected_tokens=2)
        (datum,) = trajectory_to_data(
            Trajectory(
                transitions=[
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[1, 2]), img], [3, 4], "s0"),
                    _transition_chunks(
                        [
                            tinker.EncodedTextChunk(tokens=[1, 2]),
                            img,
                            tinker.EncodedTextChunk(tokens=[]),
                            tinker.EncodedTextChunk(tokens=[3, 4, 5]),
                        ],
                        [6],
                        "s1",
                    ),
                    _transition_chunks(
                        [
                            tinker.EncodedTextChunk(tokens=[1, 2]),
                            img,
                            tinker.EncodedTextChunk(tokens=[3, 4, 5, 6, 7]),
                        ],
                        [8, 9],
                        "s2",
                    ),
                ],
                final_ob=tinker.ModelInput.empty(),
            ),
            traj_advantage=2.0,
        )
        assert len(datum.model_input.chunks) == 3
        assert datum.model_input.chunks[0] == tinker.EncodedTextChunk(tokens=[1, 2])
        assert datum.model_input.chunks[1] == img
        assert datum.model_input.chunks[2] == tinker.EncodedTextChunk(tokens=[3, 4, 5, 6, 7, 8])
        assert datum.loss_fn_inputs["target_tokens"].tolist() == [2, 0, 0, 3, 4, 5, 6, 7, 8, 9]
        assert datum.loss_fn_inputs["mask"].tolist() == [
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
        ]
        assert datum.loss_fn_inputs["advantages"].tolist() == [
            0.0,
            0.0,
            0.0,
            2.0,
            2.0,
            0.0,
            2.0,
            0.0,
            2.0,
            2.0,
        ]
        assert datum.loss_fn_input_spans == [
            Prompt(sequence_id="s0", offset=1, length=3),
            Sampled(sequence_id="s0", offset=0, length=2),
            Prompt(sequence_id="s1", offset=6, length=1),
            Sampled(sequence_id="s1", offset=0, length=1),
            Prompt(sequence_id="s2", offset=8, length=1),
            Sampled(sequence_id="s2", offset=0, length=2),
        ]

    def test_single_chunk_growth_does_not_mutate_input_chunks(self):
        turn0_toks = [10, 11]
        turn1_toks = [10, 11, 12, 13]
        turn2_toks = [10, 11, 12, 13, 14, 15]
        (datum,) = trajectory_to_data(
            Trajectory(
                transitions=[
                    _transition_chunks([tinker.EncodedTextChunk(tokens=turn0_toks)], [12], "s0"),
                    _transition_chunks([tinker.EncodedTextChunk(tokens=turn1_toks)], [14], "s1"),
                    _transition_chunks([tinker.EncodedTextChunk(tokens=turn2_toks)], [15], "s2"),
                ],
                final_ob=tinker.ModelInput.empty(),
            ),
            traj_advantage=1.0,
        )
        assert turn0_toks == [10, 11]
        assert turn1_toks == [10, 11, 12, 13]
        assert datum.model_input.chunks == [
            tinker.EncodedTextChunk(tokens=[10, 11, 12, 13, 14, 15])
        ]
        assert datum.loss_fn_inputs["target_tokens"].tolist() == [11, 12, 13, 14, 15, 15]

    def test_mid_chunk_mutation_and_shorter_obs_split_into_separate_datums(self):
        img1 = _img(expected_tokens=2, tag=b"a")
        img2 = _img(expected_tokens=2, tag=b"b")
        d0, d1, d2 = trajectory_to_data(
            Trajectory(
                transitions=[
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[1, 2]), img1], [3], "s0"),
                    # Mid-prefix text token mutated (2 -> 9): must split
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[1, 9]), img1], [4], "s1"),
                    # Shorter observation (even with matching prefix): must split
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[1, 2, 3])], [5, 6], "s2"),
                ],
                final_ob=tinker.ModelInput.empty(),
            ),
            traj_advantage=1.5,
        )
        assert d0.loss_fn_inputs["target_tokens"].tolist() == [2, 0, 0, 3]
        assert d1.loss_fn_inputs["target_tokens"].tolist() == [9, 0, 0, 4]
        assert d2.loss_fn_inputs["target_tokens"].tolist() == [2, 3, 5, 6]

        # Distinct image with identical length also breaks prefix
        da, db = trajectory_to_data(
            Trajectory(
                transitions=[
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[1]), img1], [2], "s0"),
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[1]), img2], [3], "s1"),
                ],
                final_ob=tinker.ModelInput.empty(),
            ),
            traj_advantage=1.0,
        )
        assert da.model_input.chunks[1] == img1
        assert db.model_input.chunks[1] == img2

    def test_empty_action_first_turn_and_observation_only_datum_dtypes(self):
        d0, d1 = trajectory_to_data(
            Trajectory(
                transitions=[
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[1, 2])], [3], "s0"),
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[4, 5])], [], None),
                ],
                final_ob=tinker.ModelInput.empty(),
            ),
            traj_advantage=1.0,
        )
        assert d0.loss_fn_inputs["advantages"].dtype == "float32"
        assert d1.loss_fn_inputs["advantages"].dtype == "int64"
        assert d1.loss_fn_inputs["advantages"].tolist() == [0]
        assert d1.loss_fn_input_spans is None

    def test_empty_ob_with_action_prefix_extension_and_split(self):
        # Empty ob followed by non-empty ac, then extended in next turn, then empty ob splits.
        d0, d1 = trajectory_to_data(
            Trajectory(
                transitions=[
                    _transition_chunks([], [10, 11], "s0"),
                    _transition_chunks([tinker.EncodedTextChunk(tokens=[10, 11, 12])], [13], "s1"),
                    _transition_chunks([], [20, 21], "s2"),
                ],
                final_ob=tinker.ModelInput.empty(),
            ),
            traj_advantage=1.0,
        )
        assert d0.loss_fn_inputs["target_tokens"].tolist() == [11, 12, 13]
        assert d0.loss_fn_inputs["mask"].tolist() == [1.0, 0.0, 1.0]
        assert d1.loss_fn_inputs["target_tokens"].tolist() == [21]

    def test_single_token_or_trailing_image_raises_data_validation_error(self):
        import pytest

        from tinker_cookbook.exceptions import DataValidationError

        with pytest.raises(DataValidationError):
            trajectory_to_data(
                Trajectory(
                    transitions=[
                        _transition_chunks([tinker.EncodedTextChunk(tokens=[1])], [], "s0")
                    ],
                    final_ob=tinker.ModelInput.empty(),
                ),
                traj_advantage=1.0,
            )

        with pytest.raises(DataValidationError):
            trajectory_to_data(
                Trajectory(
                    transitions=[_transition_chunks([_img(expected_tokens=3)], [], "s0")],
                    final_ob=tinker.ModelInput.empty(),
                ),
                traj_advantage=1.0,
            )

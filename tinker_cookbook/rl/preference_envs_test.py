import tinker
from tml_renderers import renderers

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.messages import Message
from tinker_cookbook.preference.types import PreferenceModel
from tinker_cookbook.rl.preference_envs import PairwisePreferenceGroupBuilder, TournamentPattern
from tinker_cookbook.rl.types import Trajectory, Transition
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

USER: Message = {"role": "user", "content": "Write a haiku."}


def test_cut_off_response_keeps_its_text_and_has_no_valid_format():
    renderer = renderers.Qwen35.disable_thinking()
    builder = PairwisePreferenceGroupBuilder(
        convo_prefix=[USER],
        policy_renderer=renderer,
        tournament_pattern=TournamentPattern.ALL_PAIRS_BOTH_WAYS,
        preference_model=PreferenceModel(),
        num_envs=2,
    )
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))
    # No end token: the reply hit max_tokens.
    tokens = renderer.tokenizer.encode_ordinary("Autumn moonlight, a")
    transition = Transition(
        ob=tinker.ModelInput.empty(),
        ac=TokensWithLogprobs(tokens=tokens, maybe_logprobs=None),
        reward=0.0,
        episode_done=True,
    )

    messages, valid_format = builder.get_response_message(
        Trajectory(transitions=[transition], final_ob=tinker.ModelInput.empty()), parser
    )

    assert messages == [{"role": "assistant", "content": "Autumn moonlight, a"}]
    assert not valid_format

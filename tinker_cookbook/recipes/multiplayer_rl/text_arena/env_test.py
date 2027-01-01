import asyncio
from types import SimpleNamespace
from typing import cast

import pytest
import textarena as ta
from tml_renderers.renderer import Renderer

from tinker_cookbook.completers import MessageCompleter
from tinker_cookbook.messages import Message
from tinker_cookbook.recipes.multiplayer_rl.text_arena import env as env_module
from tinker_cookbook.recipes.multiplayer_rl.text_arena.env import (
    TwoPlayerCoordinator,
    TwoPlayerEnv,
)
from tinker_cookbook.recipes.multiplayer_rl.text_arena.tictactoe import (
    OptimalOpponent,
    RandomOpponent,
)


def test_random_opponent_picks_valid_move():
    opponent = RandomOpponent()
    observation = (
        "[GAME] Current Board:\n"
        " O | 1 | 2\n"
        "---+---+---\n"
        " 3 | X | 5\n"
        "---+---+---\n"
        " 6 | 7 | 8\n"
        "\n"
        "Available Moves: '[1]', '[2]', '[3]', '[5]', '[6]', '[7]', '[8]'"
    )
    messages: list[Message] = [{"role": "user", "content": observation}]
    response = asyncio.run(opponent(messages))
    assert response["role"] == "assistant"
    assert response["content"] in ["[1]", "[2]", "[3]", "[5]", "[6]", "[7]", "[8]"]


def test_random_opponent_single_move():
    opponent = RandomOpponent()
    observation = "Available Moves: '[4]'"
    messages: list[Message] = [{"role": "user", "content": observation}]
    response = asyncio.run(opponent(messages))
    assert response["content"] == "[4]"


def test_random_opponent_fallback():
    opponent = RandomOpponent()
    observation = "No valid moves shown here"
    messages: list[Message] = [{"role": "user", "content": observation}]
    response = asyncio.run(opponent(messages))
    assert response["content"] == "[0]"


def _make_observation(board_rows: list[str], player_symbol: str = "X") -> str:
    """Helper to build a TextArena-style observation for testing."""
    opp = "O" if player_symbol == "X" else "X"
    board = "\n".join(board_rows)
    # Collect available moves from the board
    moves = []
    for row in board_rows:
        for cell in row.split("|"):
            cell = cell.strip()
            if cell.isdigit():
                moves.append(f"'[{cell}]'")
    return (
        f"As Player 1, you will be '{player_symbol}', while your opponent is '{opp}'.\n"
        f"\n[GAME] Current Board:\n\n{board}\n\n"
        f"Available Moves: {', '.join(moves)}"
    )


def test_optimal_blocks_winning_move():
    """Optimal opponent should block when the other player is about to win."""
    opponent = OptimalOpponent()
    # O has two in a row (0, 1), optimal (playing as X) must block at 2
    observation = _make_observation(
        [" O | O | 2 ", "---+---+---", " 3 | X | 5 ", "---+---+---", " 6 | 7 | 8 "],
        player_symbol="X",
    )
    messages: list[Message] = [{"role": "user", "content": observation}]
    response = asyncio.run(opponent(messages))
    assert response["content"] == "[2]", f"Should block at 2, got {response['content']}"


def test_optimal_takes_winning_move():
    """Optimal opponent should take the win when available."""
    opponent = OptimalOpponent()
    # X has 0 and 3 (column 0), playing [6] wins. O threatens nothing.
    observation = _make_observation(
        [" X | O | O ", "---+---+---", " X | O | 5 ", "---+---+---", " 6 | 7 | 8 "],
        player_symbol="X",
    )
    messages: list[Message] = [{"role": "user", "content": observation}]
    response = asyncio.run(opponent(messages))
    assert response["content"] == "[6]", f"Should win at 6, got {response['content']}"


def test_optimal_takes_center_on_empty_board():
    """On an empty board, optimal play should take the center."""
    opponent = OptimalOpponent()
    observation = _make_observation(
        [" 0 | 1 | 2 ", "---+---+---", " 3 | 4 | 5 ", "---+---+---", " 6 | 7 | 8 "],
        player_symbol="O",
    )
    messages: list[Message] = [{"role": "user", "content": observation}]
    response = asyncio.run(opponent(messages))
    # Center (4) or corner (0,2,6,8) are both optimal opening moves
    assert response["content"] in ["[0]", "[2]", "[4]", "[6]", "[8]"]


def test_optimal_vs_optimal_always_draws():
    """Two optimal opponents playing each other should always draw."""

    opponent_o = OptimalOpponent()
    opponent_x = OptimalOpponent()

    # Simulate a full game
    import textarena as ta

    env = ta.make("TicTacToe-v0")
    env.reset(num_players=2)

    for _ in range(9):  # max 9 moves
        player_id, obs = env.get_observation()
        assert isinstance(obs, str)
        messages: list[Message] = [{"role": "user", "content": obs}]
        if player_id == 0:
            response = asyncio.run(opponent_o(messages))
        else:
            response = asyncio.run(opponent_x(messages))
        move = response["content"]
        assert isinstance(move, str)
        done, info = env.step(move)
        if done:
            break

    # Should be a draw
    rewards = env.state.rewards
    assert rewards is not None
    assert rewards[0] == 0 and rewards[1] == 0, f"Expected draw, got {rewards}"


# KuhnPoker-v0 has 3 rounds and player 1 starts the first one. Rounds start with alternating
# players, so the player who closes a round also opens the next one.
MOVES = ["[check]"]


def _kuhn_poker() -> TwoPlayerCoordinator:
    shared_env = ta.make("KuhnPoker-v0")
    shared_env.reset(num_players=2)
    return TwoPlayerCoordinator(shared_env=shared_env)


def test_legal_move_that_keeps_the_turn_is_not_illegal():
    coordinator = _kuhn_poker()
    assert coordinator.current_player_id == 1

    asyncio.run(coordinator.make_move(1, "[check]"))
    asyncio.run(coordinator.make_move(0, "[check]"))  # closes round 1, player 0 opens round 2

    assert coordinator.current_player_id == 0
    assert coordinator.illegal_player_id is None
    assert not coordinator.game_done


@pytest.mark.parametrize("move", ["[9]", "no move"])
def test_illegal_move_ends_the_game(move: str):
    shared_env = ta.make("TicTacToe-v0")
    shared_env.reset(num_players=2)
    coordinator = TwoPlayerCoordinator(shared_env=shared_env)

    asyncio.run(coordinator.make_move(0, move))

    assert coordinator.illegal_player_id == 0
    assert coordinator.game_done


def test_illegal_move_after_keeping_the_turn_ends_the_game():
    coordinator = _kuhn_poker()
    asyncio.run(coordinator.make_move(1, "[check]"))
    asyncio.run(coordinator.make_move(0, "[check]"))

    asyncio.run(coordinator.make_move(0, "[call]"))  # nothing to call

    assert coordinator.illegal_player_id == 0


@pytest.fixture
def text_renderer(monkeypatch: pytest.MonkeyPatch) -> Renderer:
    """Keep observations as text and let an action token be an index into MOVES."""
    monkeypatch.setattr(env_module, "tinker_messages_to_message_list", lambda messages: messages)
    monkeypatch.setattr(
        env_module.tml_tinker, "token_spans_to_tinker_model_input", lambda spans: spans
    )
    monkeypatch.setattr(env_module, "with_end_token", lambda renderer, tokens: tokens)
    monkeypatch.setattr(
        env_module,
        "parse_reply",
        lambda parser, tokens: {"role": "assistant", "content": MOVES[tokens[0]]},
    )
    renderer = SimpleNamespace(
        render_for_completion=lambda messages: (messages[0]["content"], object())
    )
    return cast(Renderer, renderer)


class _CheckingOpponent(MessageCompleter):
    async def __call__(self, messages: list[Message]) -> Message:
        return {"role": "assistant", "content": "[check]"}


async def _play(env: TwoPlayerEnv) -> float:
    await env.initial_observation()
    total = 0.0
    while True:
        result = await env.step([0])
        total += result.reward
        if result.episode_done:
            return total


def test_self_play_when_player_1_starts(text_renderer: Renderer):
    coordinator = _kuhn_poker()
    envs = [TwoPlayerEnv(i, coordinator, True, text_renderer, None) for i in range(2)]

    async def play_both() -> list[float]:
        return await asyncio.wait_for(asyncio.gather(*(_play(env) for env in envs)), timeout=10)

    rewards = asyncio.run(play_both())

    assert coordinator.illegal_player_id is None
    assert sorted(rewards) == [-1, 1]  # three rounds for one chip each have a winner


@pytest.mark.parametrize("player_id", [0, 1])
def test_fixed_opponent_when_player_1_starts(text_renderer: Renderer, player_id: int):
    coordinator = _kuhn_poker()
    env = TwoPlayerEnv(player_id, coordinator, False, text_renderer, _CheckingOpponent())

    reward = asyncio.run(_play(env))

    assert coordinator.illegal_player_id is None
    assert reward in (-1, 1)

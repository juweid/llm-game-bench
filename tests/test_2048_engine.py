"""Unit tests for the 2048 engine and bitboard consistency."""

from __future__ import annotations

import random

import pytest

from llm_game_bench.games.game_2048 import (
    ACTIONS,
    Game2048,
    bitboard_to_board,
    board_to_bitboard,
    compress_and_merge_line,
    move_bitboard,
    simulate_move,
)


def test_compress_and_merge_rules():
    # Standard pair merge
    line, reward, merged = compress_and_merge_line([2, 2, 0, 0])
    assert line == [4, 0, 0, 0]
    assert reward == 4
    assert merged == [0]

    # Double pair merges into two 4s, not one 8
    line, reward, merged = compress_and_merge_line([2, 2, 2, 2])
    assert line == [4, 4, 0, 0]
    assert reward == 8
    assert merged == [0, 1]

    # No chain-merge within a single move: [2, 2, 4, 0] -> [4, 4, 0, 0]
    line, reward, merged = compress_and_merge_line([2, 2, 4, 0])
    assert line == [4, 4, 0, 0]
    assert reward == 4
    assert merged == [0]

    # Trailing zeros and gaps collapse first
    line, reward, merged = compress_and_merge_line([0, 2, 0, 2])
    assert line == [4, 0, 0, 0]
    assert reward == 4
    assert merged == [0]


def test_directional_moves():
    board = [
        [2, 0, 2, 4],
        [0, 4, 4, 8],
        [2, 2, 2, 2],
        [0, 0, 0, 0],
    ]
    left, reward, changed, _ = simulate_move(board, "LEFT")
    assert changed
    assert reward == 4 + 8 + 8
    assert left == [
        [4, 4, 0, 0],
        [8, 8, 0, 0],
        [4, 4, 0, 0],
        [0, 0, 0, 0],
    ]

    right, reward, changed, _ = simulate_move(board, "RIGHT")
    assert changed
    assert reward == 4 + 8 + 8
    assert right == [
        [0, 0, 4, 4],
        [0, 0, 8, 8],
        [0, 0, 4, 4],
        [0, 0, 0, 0],
    ]

    up_board = [
        [2, 0, 0, 0],
        [2, 4, 0, 0],
        [4, 4, 0, 0],
        [0, 0, 0, 0],
    ]
    up, reward, changed, _ = simulate_move(up_board, "UP")
    assert changed
    assert reward == 4 + 8
    assert up == [
        [4, 8, 0, 0],
        [4, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]

    down, reward, changed, _ = simulate_move(up_board, "DOWN")
    assert changed
    assert reward == 4 + 8
    assert down == [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [4, 0, 0, 0],
        [4, 8, 0, 0],
    ]


def test_illegal_move_rejected():
    game = Game2048()
    game.load_board(
        [
            [2, 4, 8, 16],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    assert "UP" not in game.legal_actions()
    assert "LEFT" not in game.legal_actions()
    assert "RIGHT" not in game.legal_actions()
    assert game.legal_actions() == ["DOWN"]

    with pytest.raises(ValueError, match="Illegal action"):
        game.step("UP")


def test_game_over_detection():
    game = Game2048()
    game.load_board(
        [
            [2, 4, 2, 4],
            [4, 2, 4, 2],
            [2, 4, 2, 4],
            [4, 2, 4, 2],
        ]
    )
    assert game.legal_actions() == []
    assert game.is_over()
    assert not game.has_won()


def test_win_condition_allows_continued_play():
    game = Game2048()
    game.load_board(
        [
            [1024, 1024, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        seed=123,
    )
    res = game.step("LEFT")
    assert res.reward == 2048
    assert game.has_won()
    assert not game.is_over()


def test_seed_determinism():
    g1 = Game2048()
    g2 = Game2048()
    g1.reset(seed=999)
    g2.reset(seed=999)
    assert g1.board == g2.board

    rng = random.Random(42)
    for _ in range(40):
        if g1.is_over():
            break
        legal = g1.legal_actions()
        assert legal == g2.legal_actions()
        action = rng.choice(legal)
        r1 = g1.step(action)
        r2 = g2.step(action)
        assert r1.state.board == r2.state.board
        assert r1.state.score == r2.state.score


def test_clone_independence():
    g1 = Game2048()
    g1.reset(seed=7)
    g2 = g1.clone()
    action = g1.legal_actions()[0]
    g2.step(action)
    assert g1.turn == 0
    assert g2.turn == 1


def test_bitboard_matches_reference_engine():
    rng = random.Random(2048)
    tile_choices = [0, 0, 0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    for _ in range(200):
        board = [[rng.choice(tile_choices) for _ in range(4)] for _ in range(4)]
        bb = board_to_bitboard(board)
        assert bitboard_to_board(bb) == board
        for action in ACTIONS:
            expected, _, _, _ = simulate_move(board, action)
            actual = bitboard_to_board(move_bitboard(bb, action))
            assert actual == expected

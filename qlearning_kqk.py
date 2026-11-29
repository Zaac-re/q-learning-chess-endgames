"""Small tabular Q-learning baseline for KQK versus a random legal opponent.

White is the learning side. Each Q-learning transition consists of one White
move followed by one random Black reply, so successive states are observed at
White-to-move positions. This is a deliberately limited baseline, not a
general-purpose chess engine.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict

import chess

State = tuple[int, int, int]  # white king, white queen, black king squares
QTable = DefaultDict[State, dict[str, float]]


def sample_position(rng: random.Random) -> chess.Board:
    """Generate a legal, non-terminal KQK position with White to move."""
    while True:
        wk, wq, bk = rng.sample(range(64), 3)
        board = chess.Board(None)
        board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(wq, chess.Piece(chess.QUEEN, chess.WHITE))
        board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        board.turn = chess.WHITE
        if board.is_valid() and not board.is_game_over(claim_draw=True):
            return board


def state_of(board: chess.Board) -> State:
    return (
        board.king(chess.WHITE),
        board.pieces(chess.QUEEN, chess.WHITE).pop(),
        board.king(chess.BLACK),
    )


def legal_actions(board: chess.Board) -> list[str]:
    return [move.uci() for move in board.legal_moves]


def choose_action(
    q: QTable, state: State, actions: list[str], epsilon: float, rng: random.Random
) -> str:
    if rng.random() < epsilon:
        return rng.choice(actions)
    values = q[state]
    best = max(values.get(action, 0.0) for action in actions)
    best_actions = [action for action in actions if values.get(action, 0.0) == best]
    return rng.choice(best_actions)


def train(
    episodes: int,
    seed: int,
    alpha: float = 0.15,
    gamma: float = 0.98,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
) -> QTable:
    rng = random.Random(seed)
    q: QTable = defaultdict(dict)

    for episode in range(episodes):
        board = sample_position(rng)
        epsilon = epsilon_start + (epsilon_end - epsilon_start) * episode / max(1, episodes - 1)

        for _ in range(100):  # at most 100 White decisions per episode
            state = state_of(board)
            actions = legal_actions(board)
            if not actions:
                break
            action = choose_action(q, state, actions, epsilon, rng)
            board.push_uci(action)

            if board.is_checkmate():
                reward, done = 1.0, True
            elif board.is_game_over(claim_draw=True):
                reward, done = 0.0, True
            else:
                # Random legal opponent; no illegal actions are ever offered.
                board.push(rng.choice(list(board.legal_moves)))
                if board.is_checkmate():
                    reward, done = -1.0, True
                elif board.is_game_over(claim_draw=True):
                    reward, done = 0.0, True
                else:
                    reward, done = -0.01, False

            old_value = q[state].get(action, 0.0)
            if done:
                target = reward
            else:
                next_state = state_of(board)
                next_actions = legal_actions(board)
                target = reward + gamma * max(
                    (q[next_state].get(next_action, 0.0) for next_action in next_actions),
                    default=0.0,
                )
            q[state][action] = old_value + alpha * (target - old_value)
            if done:
                break

    return q


def evaluate(q: QTable, games: int, seed: int) -> dict[str, float | int]:
    rng = random.Random(seed)
    wins = draws = losses = total_plies = 0
    for _ in range(games):
        board = sample_position(rng)
        for _ in range(200):
            actions = legal_actions(board)
            if not actions:
                break
            # Greedy policy with random tie-breaking.
            state = state_of(board)
            action = choose_action(q, state, actions, 0.0, rng)
            board.push_uci(action)
            total_plies += 1
            if board.is_checkmate():
                wins += 1
                break
            if board.is_game_over(claim_draw=True):
                draws += 1
                break

            board.push(rng.choice(list(board.legal_moves)))
            total_plies += 1
            if board.is_checkmate():
                losses += 1
                break
            if board.is_game_over(claim_draw=True):
                draws += 1
                break
        else:
            draws += 1  # evaluator's move cap; treated as unresolved/draw

    return {
        "games": games,
        "wins": wins,
        "draws_or_move_cap": draws,
        "losses": losses,
        "win_rate": wins / games if games else 0.0,
        "average_plies": total_plies / games if games else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--eval-games", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("qlearning_results.json"))
    args = parser.parse_args()
    if args.episodes <= 0 or args.eval_games <= 0:
        parser.error("--episodes and --eval-games must be positive")

    q = train(args.episodes, args.seed)
    metrics = evaluate(q, args.eval_games, args.seed + 1)
    metrics["training_episodes"] = args.episodes
    metrics["seed"] = args.seed
    metrics["visited_states"] = len(q)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved evaluation summary to {args.output}")
    print("Saved Q-table to qlearning_table.json")
    table = {str(state): values for state, values in q.items()}
    Path("qlearning_table.json").write_text(json.dumps(table), encoding="utf-8")


if __name__ == "__main__":
    main()


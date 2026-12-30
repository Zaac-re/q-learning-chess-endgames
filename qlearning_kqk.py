"""Tabular Q-learning for KQK endgames against Stockfish through UCI.

Each learner decision is followed by one Stockfish response. Thus a transition
from s to s' spans one White move and one Black move. The opponent is not a
random-move baseline: it is the configured Stockfish engine. See README.md for
the experimental protocol and report for the measured results.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import DefaultDict

import chess
import chess.engine

State = tuple[int, int, int]  # white king, white queen, black king squares
QTable = DefaultDict[State, dict[str, float]]


@dataclass
class Episode:
    result: str
    plies: int
    white_decisions: int


def sample_position(rng: random.Random) -> chess.Board:
    """Sample a legal KQK position with White to move and Black not in check."""
    while True:
        wk, wq, bk = rng.sample(range(64), 3)
        board = chess.Board(None)
        board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(wq, chess.Piece(chess.QUEEN, chess.WHITE))
        board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        board.turn = chess.WHITE
        if (
            board.is_valid()
            and not board.is_check()
            and not board.is_attacked_by(chess.WHITE, bk)
            and not board.is_game_over(claim_draw=True)
            and any(board.legal_moves)
        ):
            return board


def state_of(board: chess.Board) -> State:
    queen_squares = board.pieces(chess.QUEEN, chess.WHITE)
    if len(queen_squares) != 1 or board.turn != chess.WHITE:
        raise ValueError("Expected a White-to-move KQK state with one white queen")
    raw = (board.king(chess.WHITE), next(iter(queen_squares)), board.king(chess.BLACK))
    candidates = [tuple(transform_square(square, transform) for square in raw) for transform in range(8)]
    return min(candidates)  # D4 canonicalization shares rotations/reflections.


def transform_square(square: int, transform: int) -> int:
    file_, rank = chess.square_file(square), chess.square_rank(square)
    transformations = (
        (file_, rank),
        (7 - file_, rank),
        (file_, 7 - rank),
        (7 - file_, 7 - rank),
        (rank, file_),
        (7 - rank, file_),
        (rank, 7 - file_),
        (7 - rank, 7 - file_),
    )
    return chess.square(*transformations[transform])


def action_map(board: chess.Board, actual_actions: list[str]) -> tuple[State, dict[str, str]]:
    """Return canonical action key -> legal actual UCI move for the current state."""
    queen = next(iter(board.pieces(chess.QUEEN, chess.WHITE)))
    raw = (board.king(chess.WHITE), queen, board.king(chess.BLACK))
    candidates = [tuple(transform_square(square, t) for square in raw) for t in range(8)]
    state = min(candidates)
    transform = candidates.index(state)
    action_lookup = {}
    for action in actual_actions:
        move = chess.Move.from_uci(action)
        mapped = chess.Move(
            transform_square(move.from_square, transform),
            transform_square(move.to_square, transform),
            promotion=move.promotion,
        ).uci()
        action_lookup[mapped] = action
    return state, action_lookup


def legal_actions(board: chess.Board) -> list[str]:
    return [move.uci() for move in board.legal_moves]


def potential(board: chess.Board) -> float:
    """Progress score for crowding the black king and bringing up White's king."""
    bk, wk = board.king(chess.BLACK), board.king(chess.WHITE)
    if bk is None or wk is None:
        return 0.0
    file_b, rank_b = chess.square_file(bk), chess.square_rank(bk)
    edge_distance = min(file_b, 7 - file_b, rank_b, 7 - rank_b)
    king_distance = max(
        abs(chess.square_file(wk) - file_b),
        abs(chess.square_rank(wk) - rank_b),
    )
    return -(0.10 * edge_distance + 0.05 * king_distance)


def choose_action(
    q: QTable,
    state: State,
    actions: list[str],
    epsilon: float,
    rng: random.Random,
) -> str:
    if rng.random() < epsilon:
        return rng.choice(actions)
    values = q[state]
    best = max(values.get(action, 0.0) for action in actions)
    return rng.choice([action for action in actions if values.get(action, 0.0) == best])


def result_label(board: chess.Board) -> str:
    if board.is_checkmate():
        return "white_win" if board.turn == chess.BLACK else "black_win"
    return "draw"


def play_episode(
    board: chess.Board,
    q: QTable,
    engine: chess.engine.SimpleEngine,
    rng: random.Random,
    *,
    epsilon: float,
    alpha: float = 0.15,
    gamma: float = 0.98,
    depth: int = 4,
    learn: bool = True,
    random_white: bool = False,
    max_plies: int = 200,
    draw_reward: float = -1.0,
    step_reward: float = 0.0,
    potential_shaping: bool = False,
) -> Episode:
    start_ply = board.ply()
    decisions = 0
    while not board.is_game_over(claim_draw=True) and board.ply() - start_ply < max_plies:
        actions = legal_actions(board)
        state, action_lookup = action_map(board, actions)
        current_potential = potential(board) if potential_shaping else 0.0
        if random_white:
            action = rng.choice(actions)
        else:
            canonical_action = choose_action(q, state, list(action_lookup), epsilon, rng)
            action = action_lookup[canonical_action]

        board.push_uci(action)
        decisions += 1
        if board.is_game_over(claim_draw=True):
            reward = 1.0 if board.is_checkmate() else draw_reward
            terminal = True
            next_potential = 0.0
        else:
            reply = engine.play(board, chess.engine.Limit(depth=depth)).move
            board.push(reply)
            if board.is_game_over(claim_draw=True):
                reward = -1.0 if board.is_checkmate() else draw_reward
                terminal = True
                next_potential = 0.0
            else:
                reward = step_reward
                terminal = False
                next_potential = potential(board) if potential_shaping else 0.0

        if potential_shaping:
            reward += gamma * next_potential - current_potential

        if learn and not random_white:
            old_value = q[state].get(action, 0.0)
            if terminal:
                target = reward
            else:
                next_actions = legal_actions(board)
                next_state, next_action_lookup = action_map(board, next_actions)
                next_best = max(
                    (q[next_state].get(next_action, 0.0) for next_action in next_action_lookup),
                    default=0.0,
                )
                target = reward + gamma * next_best
            q[state][action] = old_value + alpha * (target - old_value)

    if board.is_game_over(claim_draw=True):
        result = result_label(board)
    else:
        result = "move_cap"
    return Episode(result=result, plies=board.ply() - start_ply, white_decisions=decisions)


def train_seed(
    engine: chess.engine.SimpleEngine,
    seed: int,
    episodes: int,
    checkpoints: list[int],
    depth: int,
) -> tuple[QTable, list[dict[str, object]]]:
    rng = random.Random(seed)
    q: QTable = defaultdict(dict)
    records: list[dict[str, object]] = []
    checkpoint_set = set(checkpoints)
    if episodes not in checkpoint_set:
        checkpoint_set.add(episodes)
    elapsed_start = time.perf_counter()

    for episode_number in range(1, episodes + 1):
        board = sample_position(rng)
        fraction = (episode_number - 1) / max(1, episodes - 1)
        epsilon = 1.0 - 0.95 * fraction
        outcome = play_episode(
            board,
            q,
            engine,
            rng,
            epsilon=epsilon,
            depth=depth,
        )
        if episode_number in checkpoint_set:
            records.append({
                "seed": seed,
                "episodes": episode_number,
                "visited_states": len(q),
                "epsilon": epsilon,
                "cumulative_seconds": round(time.perf_counter() - elapsed_start, 3),
                "last_episode_result": outcome.result,
                "last_episode_plies": outcome.plies,
            })
    return q, records


def save_q_table(q: QTable, path: Path) -> None:
    payload = {"|".join(map(str, state)): values for state, values in q.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, separators=(",", ":"))


def load_q_table(path: Path) -> QTable:
    q: QTable = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    for state, values in payload.items():
        q[tuple(map(int, state.split("|")))] = values
    return q


def evaluate_policy(
    engine: chess.engine.SimpleEngine,
    q: QTable,
    starts: list[str],
    *,
    seed: int,
    depth: int,
    skill: int,
    label: str,
    split: str,
    random_white: bool = False,
) -> list[dict[str, object]]:
    engine.configure({"Skill Level": skill})
    rng = random.Random(seed)
    records = []
    for index, fen in enumerate(starts):
        board = chess.Board(fen)
        result = play_episode(
            board,
            q,
            engine,
            rng,
            epsilon=0.0,
            depth=depth,
            learn=False,
            random_white=random_white,
        )
        records.append({
            "policy": label,
            "position_split": split,
            "stockfish_skill": skill,
            "seed": seed,
            "position_id": index,
            "start_fen": fen,
            "result": result.result,
            "plies": result.plies,
            "white_decisions": result.white_decisions,
        })
    return records


def summarize(records: list[dict[str, object]]) -> dict[str, object]:
    n = len(records)
    counts = {key: sum(r["result"] == key for r in records) for key in ("white_win", "draw", "black_win", "move_cap")}
    wins = counts["white_win"]
    return {
        "games": n,
        **counts,
        "decisive_score": (wins + 0.5 * counts["draw"]) / n if n else 0.0,
        "win_rate": wins / n if n else 0.0,
        "draw_rate": counts["draw"] / n if n else 0.0,
        "loss_rate": counts["black_win"] / n if n else 0.0,
        "move_cap_rate": counts["move_cap"] / n if n else 0.0,
        "mean_plies": statistics.mean(int(r["plies"]) for r in records) if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[100, 500, 1500])
    parser.add_argument("--eval-per-seed", type=int, default=40)
    parser.add_argument("--training-bank-size", type=int, default=12)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--train-skill", type=int, default=5)
    parser.add_argument("--eval-skills", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--draw-reward", type=float, default=-1.0)
    parser.add_argument("--step-reward", type=float, default=0.0)
    parser.add_argument("--potential-shaping", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_per_seed < 1 or args.depth < 1 or args.training_bank_size < 1:
        parser.error("episodes, eval-per-seed, training-bank-size, and depth must be positive")
    if any(checkpoint < 1 or checkpoint > args.episodes for checkpoint in args.checkpoints):
        parser.error("all checkpoints must be between 1 and --episodes")
    if any(not 0 <= skill <= 20 for skill in [args.train_skill, *args.eval_skills]):
        parser.error("Stockfish Skill Level must be in [0, 20]")

    engine_path = args.engine
    if engine_path is None:
        engine_path = Path(__file__).parent / ".local" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-avx2.exe"
    if not engine_path.exists():
        parser.error(f"Stockfish executable not found: {engine_path}; see README.md")

    args.out.mkdir(parents=True, exist_ok=True)
    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
    engine.configure({"Threads": 1, "Hash": 64, "Skill Level": args.train_skill})
    try:
        engine_info = dict(engine.id)
        config = {
            "engine": str(engine_path),
            "engine_id": engine_info,
            "episodes_per_seed": args.episodes,
            "seeds": args.seeds,
            "checkpoints": sorted(set([*args.checkpoints, args.episodes])),
            "eval_games_per_seed": args.eval_per_seed,
            "training_positions_per_seed": args.training_bank_size,
            "search_depth_plies": args.depth,
            "train_skill_level": args.train_skill,
            "eval_skill_levels": args.eval_skills,
            "alpha": 0.15,
            "gamma": 0.98,
            "epsilon_schedule": "linear: 1.0 -> 0.05 across episodes",
            "reward": f"+1 checkmate, {args.draw_reward:g} draw, -1 checkmated, {args.step_reward:g} per nonterminal White decision",
            "potential_shaping": "F(s,s')=gamma*Phi(s')-Phi(s); Phi=-0.10*black_king_edge_distance-0.05*white_black_king_Chebyshev_distance" if args.potential_shaping else None,
            "state": "D4-canonicalized (white king, white queen, black king) squares, White to move",
            "opponent": "Stockfish, configured skill level, fixed search depth; one engine thread",
        }
        (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        starts_rng = random.Random(2026)
        training_positions = [sample_position(starts_rng).fen() for _ in range(args.training_bank_size)]
        (args.out / "training_positions.json").write_text(json.dumps(training_positions, indent=2) + "\n", encoding="utf-8")
        starts_by_seed = {seed: [sample_position(starts_rng).fen() for _ in range(args.eval_per_seed)] for seed in args.seeds}
        training_records: list[dict[str, object]] = []
        evaluations: list[dict[str, object]] = []

        for seed in args.seeds:
            engine.configure({"Skill Level": args.train_skill})
            q: QTable = defaultdict(dict)
            start = time.perf_counter()
            checkpoints = sorted(set([*args.checkpoints, args.episodes]))
            checkpoint_set = set(checkpoints)
            rng = random.Random(seed)
            for episode_number in range(1, args.episodes + 1):
                epsilon = 1.0 - 0.95 * ((episode_number - 1) / max(1, args.episodes - 1))
                train_board = chess.Board(rng.choice(training_positions))
                outcome = play_episode(
                    train_board, q, engine, rng, epsilon=epsilon, depth=args.depth,
                    draw_reward=args.draw_reward, step_reward=args.step_reward,
                    potential_shaping=args.potential_shaping,
                )
                if episode_number in checkpoint_set:
                    training_records.append({
                        "seed": seed,
                        "episodes": episode_number,
                        "visited_states": len(q),
                        "epsilon": epsilon,
                        "cumulative_seconds": round(time.perf_counter() - start, 3),
                        "last_episode_result": outcome.result,
                        "last_episode_plies": outcome.plies,
                    })
                    model_path = args.out / "models" / f"q_seed{seed}_ep{episode_number}.json.gz"
                    save_q_table(q, model_path)
                    position_set = starts_by_seed[seed]
                    for split, positions in (("training_bank", training_positions), ("held_out", position_set)):
                        for eval_skill in args.eval_skills:
                            evaluations.extend(evaluate_policy(
                                engine, q, positions, seed=seed, depth=args.depth,
                                skill=eval_skill,
                                label=f"q_seed{seed}_ep{episode_number}_{split}_skill{eval_skill}",
                                split=split,
                            ))
                    # Matched random-move baseline is evaluated once per seed at train skill.
                    if episode_number == checkpoints[0]:
                        for split, positions in (("training_bank", training_positions), ("held_out", position_set)):
                            evaluations.extend(evaluate_policy(
                                engine, defaultdict(dict), positions, seed=seed, depth=args.depth,
                                skill=args.train_skill,
                                label=f"random_white_seed{seed}_{split}_skill{args.train_skill}",
                                split=split,
                                random_white=True,
                            ))
                    engine.configure({"Skill Level": args.train_skill})
                    print(f"seed={seed} checkpoint={episode_number} states={len(q)} eval_games={len(position_set) * (len(args.eval_skills) + int(episode_number == checkpoints[0]))}", flush=True)

        with (args.out / "training_checkpoints.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(training_records[0]))
            writer.writeheader(); writer.writerows(training_records)
        with (args.out / "evaluation_games.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(evaluations[0]))
            writer.writeheader(); writer.writerows(evaluations)
        grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
        for record in evaluations:
            grouped[str(record["policy"])].append(record)
        summary = {label: summarize(rows) for label, rows in grouped.items()}
        (args.out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"engine": engine_info, "training_checkpoints": training_records, "evaluation_summary": summary}, indent=2))
    finally:
        engine.quit()


if __name__ == "__main__":
    main()

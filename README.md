# Q-learning for chess endgames — progress checkpoint

This is an intentionally incomplete checkpoint for project 15, RL1a. It contains a tabular Q-learning prototype for **king and queen versus king (KQK)**, a short project report, and an experiment plan. It does not claim that the agent has solved chess endgames. The next stage—especially how to extend the project to king + queen vs. king + pawn—is left open for discussion with the teacher.

## Run the prototype

Requires Python 3.10+ and `python-chess`:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python qlearning_kqk.py --episodes 20000 --eval-games 500 --seed 7
```

The program trains White's tabular Q-table from randomly generated legal KQK positions. Black replies with a uniformly random legal move. It then reports wins, draws, losses, and average plies over fresh positions against the same random-opponent baseline. It saves the learned table and evaluation summary in the current directory. These results measure performance against this specific opponent; they do **not** prove optimal play or success against a strong chess engine.

For a quick run, lower `--episodes` (for example, `1000`). A small run is only a smoke check, not evidence of learning convergence.

## Files

- `qlearning_kqk.py` — environment sampling, tabular Q-learning, evaluation, and saved outputs.
- `progress_report.md` — checkpoint report and remaining work.
- `requirements.txt` — the prototype dependency.

## Scope boundary

The supplied assignment asks for practical work on simple chess endings, discussion of limitations, and possible proposals for more complex endings. This checkpoint implements only a first KQK baseline. It intentionally leaves the KQK-versus-pawn extension, comparisons of reward designs/opponents, and optional deep Q-learning for the next project stage.


# Q-learning for chess endgames (KQK)

This repository contains the complete practical study for project 15 RL1a: a tabular Q-learning agent for king and queen versus king (KQK), trained while Black is controlled by Stockfish. It includes the experiment code, raw game-level results, learned tables, and a detailed report. The findings show where this small tabular method succeeds and where it fails to generalize.

## Main results

Four experiment versions used three independent seeds. The final versions trained for up to 3,000 episodes per seed and evaluated Stockfish at skill levels 5 and 10. A pilot showed that a step penalty made quick draws attractive, so later runs removed it. A shaped run added a potential based progress reward; the last run also canonicalized states and actions under board symmetries. The final symmetry aware agent checkmated Stockfish in 0 of 120 held out games at each skill level. It drew every game, and did no better than the random legal move baseline. The report explains the failures and limitations; all run summaries and game level CSVs are included.

## Run

Requires Python 3.10+ and a local Stockfish executable. The default engine path is for the Windows x86-64 AVX2 Stockfish 17.1 release used in this experiment. Download a compatible build from [official Stockfish releases](https://github.com/official-stockfish/Stockfish/releases) and pass its path with `--engine` if it is elsewhere.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python qlearning_kqk.py --episodes 3000 --seeds 7 21 42 --checkpoints 100 500 1500 3000 --eval-per-seed 40 --training-bank-size 12 --depth 4 --train-skill 5 --eval-skills 5 10 --draw-reward 0 --step-reward 0 --potential-shaping --out results_reproduced
```

The local executable and Python runtime used during the original run live in `.local/` and `.runtime/`; these are ignored by Git and are not part of the public repository. The Python dependency is declared in `requirements.txt`.

## Contents

- `qlearning_kqk.py` trains, evaluates, and exports tabular policies.
- `report.pdf` is the typeset exam report.
- `report.md` is the editable text source of the report.
- `rapport_fr.pdf` and `rapport_fr.md` are the French report and editable source.
- `build_pdf.py` rebuilds the PDF from the Markdown source.

Rebuild the French PDF with `python build_pdf.py --source rapport_fr.md --output rapport_fr.pdf --french`.
- `results/`, `results_reward_v2/`, `results_potential_v3/`, and `results_symmetry_v4/` preserve all four experiments.
- Each run includes its summary, game level CSVs, and compressed learned Q tables at saved checkpoints.
- `results_potential_v3/training_positions.json` and `results_symmetry_v4/training_positions.json` record the fixed training banks.
- `requirements.txt` lists `python-chess`.

## Method at a glance

White is the learner. A state records the squares of the white king, white queen, and black king, with White to move. The action set is restricted to legal moves. One Q transition contains a White move and one Stockfish reply. Stockfish uses one thread, a 64 MB hash, fixed search depth, and a documented skill setting. The final reward uses checkmate as the objective and optionally adds the potential-based shaping term explained in the report.

## License and Stockfish

The project code is provided under the MIT License in `LICENSE`. Stockfish is a separate GPL-3.0 project; this repository does not include its executable. Obtain Stockfish from its official release page and follow its license and source availability requirements.

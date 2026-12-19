# cube-eval

[![tests](https://github.com/evfernandes-dev/cube-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/evfernandes-dev/cube-eval/actions/workflows/tests.yml)

Does showing Qwen2.5 3B two similar examples help it solve more 2×2 cubes
and repeat fewer positions? This lab asks the same local model to play the
same 20 positions with and without retrieved examples at three
temperatures, and records how often it solves, repeats states or answers
with something that is not a move.

The model plays; Python only validates each answer, applies the move and
keeps score. Everything runs locally through Ollama; no external inference
API is called.

## Results (seed 42)

Every game of this run is in
[`results/benchmark_t00-10_s42.jsonl`](results/benchmark_t00-10_s42.jsonl),
one JSONL line per game, so the tables below can be recomputed from a clean
clone without running the model.

Verified run: 120/120 games, `qwen2.5:3b` (digest
`357c53fb659c...`, Ollama 0.40.22), 8-move limit, same 20 cases in all
six conditions. No invalid replies; "Repeated" counts games with at least
one return to an already seen state. Means use wins only.

| RAG | Temp | Solved | Repeated | Invalid | Mean moves | Mean extra |
|---|---|---|---|---|---|---|
| off | 0.0 | 3/20 (15.0%) | 17/20 | 0 | 2.0 | 1.0 |
| on | 0.0 | 0/20 (0.0%) | 16/20 | 0 | — | — |
| off | 0.5 | 4/20 (20.0%) | 13/20 | 0 | 2.25 | 1.0 |
| on | 0.5 | 0/20 (0.0%) | 15/20 | 0 | — | — |
| off | 1.0 | 4/20 (20.0%) | 14/20 | 0 | 1.5 | 0.5 |
| on | 1.0 | 0/20 (0.0%) | 13/20 | 0 | — | — |

RAG effect on solved rate (on minus off): −15.0 p.p. at T=0.0, −20.0 p.p.
at T=0.5, −20.0 p.p. at T=1.0. Read the two sections after this one before
treating that gap as evidence about retrieval: it is explained by the
model collapsing on a single token when it has no examples.

Hits by initial distance (solved/total):

| Condition | 1 move | 2 moves | 3 moves |
|---|---|---|---|
| off, T=0.0 | 3/6 | 0/7 | 0/7 |
| on, T=0.0 | 0/6 | 0/7 | 0/7 |
| off, T=0.5 | 3/6 | 1/7 | 0/7 |
| on, T=0.5 | 0/6 | 0/7 | 0/7 |
| off, T=1.0 | 4/6 | 0/7 | 0/7 |
| on, T=1.0 | 0/6 | 0/7 | 0/7 |

## What the model actually answered

Before reading the table above as skill, look at the replies. Across the
893 moves of the run the model used nine legal tokens but answered `R'`
531 times (59.5%). `python baselines.py` prints this breakdown from the
JSONL.

| RAG | Temp | Distinct moves | Games that were only `R'` | Three most frequent |
|---|---|---|---|---|
| off | 0.0 | 2 | 19/20 | `R'` 141 · `U'` 1 |
| off | 0.5 | 5 | 10/20 | `R'` 122 · `U` 6 · `U'` 6 |
| off | 1.0 | 8 | 4/20 | `R'` 96 · `R2` 15 · `U` 10 |
| on | 0.0 | 6 | 0/20 | `R'` 64 · `U` 29 · `F2` 25 |
| on | 0.5 | 8 | 0/20 | `R'` 61 · `U` 34 · `R2` 28 |
| on | 1.0 | 8 | 0/20 | `R'` 47 · `U` 38 · `U2` 25 |

At temperature 0 without RAG, 19 of the 20 games are the same token
repeated until the move limit. Zero invalid replies is a consequence of
that collapse, not evidence that the model follows the format well.

## Control policies

`baselines.py` plays the same 20 cases with no model at all, same 8-move
limit, so the solved rate has something to be compared against. Intervals
are Wilson 95%.

| Policy | Solved | Games with a repeat |
|---|---|---|
| Uniform random over the nine moves (200 trials) | 242/4000 (6.0%) [5.4%, 6.8%] | 2386/4000 |
| **Always `R'`, ignoring the cube** | **3/20 (15.0%) [5.2%, 36.0%]** | **17/20** |
| Sampling the observed move frequency (200 trials) | 522/4000 (13.1%) [12.0%, 14.1%] | 3319/4000 |
| Model, RAG off, T=0.0 | 3/20 (15.0%) | 17/20 |
| Model, RAG off, all temperatures | 11/60 (18.3%) [10.6%, 29.9%] | 44/60 |
| Model, RAG on, all temperatures | 0/60 (0.0%) [0.0%, 6.0%] | 44/60 |

The constant policy and the model at T=0.0 without RAG score the same
3/20 with the same 17/20 repeats. Repeating `R'` solves exactly the three
one-move cases whose answer is `R`, `R2` or `R'`.

## What this run supports

Every `RAG on` game reached the 8-move limit without solving; without RAG,
11 games were solved and 49 reached the limit. The paired McNemar test over
the 120 games gives 11 × 0 discordant pairs, p = 0.0010, so the difference
is real **in this setup**. What it is not is a measurement of retrieval.

Without examples the model answers `R'` almost always, and that constant
happens to solve three of the six one-move cases. The retrieved examples
break the loop — six to eight distinct moves instead of two — and the lucky
constant goes with it. Split by temperature the effect no longer holds
(p = 0.25, 0.125, 0.125), which is what you expect when the whole gap rests
on three to four cases.

The honest reading: **neither condition shows cube skill.** Without RAG the
model is a constant policy that ties with `baselines.py`; with RAG it is a
diversified policy that still never solves. The repeated-state rate stayed
high everywhere (13–16 of 20), repeating the cycle problem from
[hanoi-eval](https://github.com/evfernandes-dev/hanoi-eval); here Python
keeps playing after a repeat so we can measure whether the model escapes,
instead of stopping at the first return.

## Flash × Fast comparison (T=0.5, seed 42)

The Comparar tab's default pairing (`flash`, Hybrid (Flash), on the left;
`fast`, Hybrid (Fast), on the right) played the same 20 benchmark cases at
temperature 0.5 and seed 42 with the 8-move limit. All 40 games (20 cases × 2
strategies) are in `results/compare_flash_fast_t05_s42.jsonl`;
`summarize_compare.py` reads that file and prints the scoreboard. Mean moves
uses wins only, and Repetitions is the scoreboard's total of returns to an
already seen state.

| Strategy | Solved | Repetitions | Invalid | Mean moves | Copy rate |
|---|---|---|---|---|---|
| flash | 8/20 (40.0%) | 8 | 0 | 2.75 | 45/118 (38.1%) |
| fast | 7/20 (35.0%) | 0 | 0 | 2.43 | 50/121 (41.3%) |

Winner: **flash**, by the same rule as the Comparar tab (more solved games,
then fewer repetitions, then fewer moves).

Hits by difficulty (solved/total):

| Strategy | 1 move | 2 moves | 3 moves |
|---|---|---|---|
| flash | 4/6 | 3/7 | 1/7 |
| fast | 4/6 | 2/7 | 1/7 |

Copy rate is how often the model's move matched the first retrieved
example's move: flash 45/118 (38.1%) and fast 50/121 (41.3%).

Observations and limits of this pilot:

- Single run: 20 paired cases, one model (`qwen2.5:3b`), one seed (42), one
  temperature (0.5) and an 8-move limit; the numbers are descriptive and do
  not establish a general advantage for either strategy.
- Both strategies had zero invalid replies. Flash reached the 8-move limit
  in 12 games and fast in 13, and the solved gap is a single case (8 vs 7).
- Flash repeated states in 6 games (8 repetitions) while fast repeated none;
  fast had a higher copy rate (41.3% vs 38.1%) and lower mean moves on wins
  (2.43 vs 2.75).
- The winner follows the Comparar tab rule, so solved games outweigh
  repetitions: flash wins despite repeating more.

## Quick start

Needs Python 3.11+ (standard library only) and Ollama running locally with
`qwen2.5:3b` (`ollama pull qwen2.5:3b`). Inference stays local; no external
API is called.

```console
python cuboeval.py
python cuboeval.py --help
python cuboeval.py --difficulty 2 --rag on --temperature 0.5 --seed 42
python cuboeval.py --difficulty 2 --rag off --temperature 0.5 --seed 42
python cuboeval.py --benchmark --seed 42
python cuboeval.py --benchmark --seed 42 --resume
python -m unittest -v
```

The benchmark writes one JSONL line per finished game to `results.jsonl`
(or `--output PATH`). The file is local and ignored by Git. An interrupted
run keeps the games already finished and resumes without duplicates.

## The `cuboeval` command

The launcher lives outside the repository, in a folder on `PATH`, and calls
the interpreter with the absolute path of `cuboeval.py`. It does not
overwrite an existing command.

Windows — create `cuboeval.cmd` in a folder on `PATH` (for example the
Python `Scripts` folder), replacing the paths:

```bat
@echo off
"C:\Path\To\python.exe" -X utf8 "C:\Path\To\cube-eval\cuboeval.py" %*
```

macOS/Linux — create an executable `cuboeval` in a folder on `PATH`:

```sh
#!/bin/sh
exec "/path/to/python3" -X utf8 "/path/to/cube-eval/cuboeval.py" "$@"
```

Open a new terminal and type `cuboeval`. `python cuboeval.py` keeps working
without installing the launcher. `NO_COLOR=1` or redirected output prints
the cube with letters instead of ANSI blocks.

## Graphical interface (`evalcube`)

`cubogui.py` is a dark Tkinter window (standard library only) with the same
game and benchmark options plus a perspective 3D view of the cube:

```console
python cubogui.py
```

Drag the cube to rotate it, use the mouse wheel to zoom and double-click to
reset the view. In the Partida tab you pick difficulty, RAG (off, or 1, 2, 3
or all retrieved examples), temperature, seed and attempts, then click
"Jogar partida" to watch each validated move update the cube. The Benchmark
tab runs or resumes the fixed batch (RAG off/on with 2 examples) and shows
the summary table.

The Comparar tab splits the screen in two halves with a strategy selector
(default: flash on the left, fast on the right), a 3D cube, move/repetition
counters and a log on each side. Both sides play the same case with the same
seed and temperature; the worker runs one step from each side alternately (not
in parallel) in a background thread. Shared controls choose difficulty 1, 2, 3
or "Todas (20 casos)" (the fixed 20 benchmark cases), temperature and seed.
The final scoreboard shows solved games, repetitions, invalid replies, mean
moves on wins, hits by difficulty and copy rate (how often the model move
matched the first retrieved example's move); the winner has more solved
games, then fewer repetitions, then fewer moves, or "Empate" when tied. In
"Todas" mode each game is appended to `results_compare.jsonl` with a
`strategy` field and "Retomar" resumes an interrupted run. "Parar" interrupts
the comparison safely.

Windows — create `evalcube.cmd` in a folder on `PATH` (for example the Python
`Scripts` folder), replacing the paths:

```bat
@echo off
start "" "C:\Path\To\pythonw.exe" -X utf8 "C:\Path\To\cube-eval\cubogui.py" %*
```

Open a new terminal and type `evalcube`. Tkinter ships with the official
Python installer on Windows and macOS.

## How the pieces map to AI Engineering

- **AI Engineering**: small deterministic tools around a local model —
  simulator, strict validator, experiment runner, JSONL logs and tests.
  The model proposes; Python measures.
- **Agent Harness**: each step sends the current state to Ollama
  `POST /api/chat` with explicit `temperature`, `seed` and timeout, accepts
  only a single move token, applies the permutation, tracks visited states
  and stops on solution, invalid reply or 8 moves. Connection, missing-model
  and malformed-service errors are reported separately from model mistakes.
- **Prompt Engineering**: one fixed base prompt (goal, notation, current
  state, allowed moves, one-token answer). The RAG block is the only
  difference between conditions.
- **RAG / Top-K Retrieval / Similarity Search**: `RAG.md` holds nine
  synthetic examples; only blocks under `Retrieval examples` are read.
  Similarity encodes the eight corners: same piece + same twist = 2 points,
  same piece twisted = 1, different piece = 0 (max 16). The two highest
  scores are retrieved, ties broken by example number, identical starting
  states excluded. The linear algebra is worked out in `RAG.md`.
- **Temperature Sampling**: the same 20 cases run at 0.0, 0.5 and 1.0 with
  a fixed seed per case and step (`seed + case*100 + step`), so conditions
  are paired.
- **LLM Evaluation**: 6 conditions × 20 cases = 120 games; tables show
  solved/total, repeated-state games, invalid replies, mean moves/extra
  moves on wins, RAG deltas in percentage points and hits by initial
  distance.

## Audit the numbers yourself

No model and no network needed; the run is committed.

```console
python summarize_compare.py
python baselines.py
python -m unittest -v
```

`summarize_compare.py` rebuilds the Flash × Fast scoreboard from
`results/compare_flash_fast_t05_s42.jsonl`; `baselines.py` rebuilds the move
distribution, the control policies and the McNemar tests from
`results/benchmark_t00-10_s42.jsonl`. Every record carries the case and
corpus SHA-256, the model digest, the Ollama version and the seed of each
step, so a rerun that disagrees can be traced to what changed.

## Reading the numbers

Counts this small move a lot, so the README reports Wilson 95% intervals
and treats single-case gaps as noise:

- Flash 8/20 is [21.9%, 61.3%] and fast 7/20 is [18.1%, 56.7%]. The
  intervals overlap almost entirely; **"winner: flash" is the tab's
  tie-break rule, not a measured advantage.**
- Model without RAG, 11/60, is [10.6%, 29.9%]; uniform random is 6.0%
  and the constant `R'` policy is 15.0%. The model is inside the range of
  policies that never look at the cube.
- The RAG comparison is paired by case and seed, so the test is McNemar on
  the discordant pairs, not a two-sample test: 11 × 0 and p = 0.0010 over
  all temperatures, p = 0.25, 0.125 and 0.125 within each one.

## Limitations

- Pilot only: 20 cases, one model, one seed, one run. The numbers are
  descriptive and do not establish a general RAG effect.
- It compares retrieved examples with no examples; it cannot separate the
  quality of retrieval from the effect of seeing any examples at all.
- All nine examples in `RAG.md` start three moves from solved and show a
  3→2 move, so a one-move or two-move case is always served an
  out-of-distribution demonstration. Copy rate is 36.7% with RAG on.
- The Flash and Fast strategies also remove moves from `allowed_moves`
  (7.75 and 7.98 of 9 on average). There is no run with cycle avoidance and
  no retrieval, so their 40% and 35% cannot be credited to retrieval alone.
- The three RAG-on conditions solved 0/60; the 8-move limit may hide part of
  the model's ability, and no distance-3 case was solved in any condition.
- Seeds pair the conditions and logs include model digest and Ollama
  version, but different Ollama builds or hardware may sample differently.

## Reproduce from a clean clone

```console
git clone https://github.com/evfernandes-dev/cube-eval.git
cd cube-eval
ollama pull qwen2.5:3b
python -m unittest -v
python cuboeval.py
python cuboeval.py --benchmark --seed 42
```

The full experiment takes a while on CPU; if it stops, run
`python cuboeval.py --benchmark --seed 42 --resume`. The 120 records stay
in `results.jsonl`, outside Git.

## Files

- `cube.py` — state, the nine moves, BFS distances up to 3 and the 20-case sample.
- `agent.py` — RAG loading, similarity, retrieval, prompt, local Ollama call, game loop and benchmark runner.
- `cuboeval.py` — menu, cube drawing, CLI arguments, evaluation and tables.
- `cubogui.py` — dark Tkinter interface with perspective 3D cubes rotated with the mouse and Partida, Benchmark and Comparar tabs.
- `summarize_compare.py` — reads the comparison JSONL and prints the Flash × Fast scoreboard.
- `baselines.py` — control policies, move distribution, McNemar and Wilson intervals, all offline.
- `test_cube.py` — offline `unittest` suite with simulated replies only in tests.
- `test_gui.py` — tests for the 3D projection, mouse rotation, GUI game/benchmark flow and the Comparar tab.
- `test_summarize_compare.py` — tests for `summarize_compare.py` with a fake JSONL.
- `test_baselines.py` — tests for the control policies and the statistics.
- `RAG.md` — English retrieval document and worked linear algebra.
- `results/benchmark_t00-10_s42.jsonl` — the 120-game run behind the main table.
- `results/compare_flash_fast_t05_s42.jsonl` — the 40-game Flash × Fast run at T=0.5 and seed 42.
- `.github/workflows/tests.yml` — CI running the suite on Python 3.11 and 3.12.
- `README.md`, `.gitignore`.

# cube-eval

Does showing Qwen2.5 3B two similar examples help it solve more 2×2 cubes
and repeat fewer positions? This lab asks the same local model to play the
same 20 positions with and without retrieved examples at three
temperatures, and records how often it solves, repeats states or answers
with something that is not a move.

The model plays; Python only validates each answer, applies the move and
keeps score.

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

The launcher lives outside the repository, in a folder on `PATH`, and only
calls the interpreter with the absolute path of `cuboeval.py`. It does not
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

## Files

- `cube.py` — state, the nine moves, BFS distances up to 3 and the 20-case sample.
- `agent.py` — RAG loading, similarity, retrieval, prompt, local Ollama call, game loop and benchmark runner.
- `cuboeval.py` — menu, cube drawing, CLI arguments, evaluation and tables.
- `test_cube.py` — offline `unittest` suite with simulated replies only in tests.
- `RAG.md` — English retrieval document and worked linear algebra.
- `README.md`, `.gitignore`.

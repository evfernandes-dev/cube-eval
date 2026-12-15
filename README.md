# cube-eval

Does showing Qwen2.5 3B two similar examples help it solve more 2×2 cubes
and repeat fewer positions? This lab asks the same local model to play the
same 20 positions with and without retrieved examples at three
temperatures, and records how often it solves, repeats states or answers
with something that is not a move.

The model plays; Python only validates each answer, applies the move and
keeps score.

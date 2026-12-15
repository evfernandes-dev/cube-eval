# 2×2 Cube | Retrieval and linear algebra

The pilot will test whether two similar examples help Qwen2.5 3B solve a cube.
Python will check each move and track repeated states. The nine examples below
are synthetic. Simulation confirms that each move reduces the shortest solution
from three moves to two.

## Read the cube

- Faces: `U R F D L B` (up, right, front, down, left, back).
- Colors: `W` white, `R` red, `G` green, `Y` yellow, `O` orange, `B` blue.
- Solved state: `WWWW RRRR GGGG YYYY OOOO BBBB`.
- Read each face straight on, left to right, top row first. Keep U at the top
  of each side face. On U, the top edge borders B. On D, it borders F.
- `U`, `R` and `F` turn the named face 90° clockwise as you look at it.
  A prime (`'`) reverses the turn. A `2` means 180°. Each counts as one move.
  Keep the cube in the same reference frame.

## Dot product for top-K retrieval

For retrieval-augmented generation (RAG), compare the current cube with each
example's **starting state**. Exclude exact matches and select the two highest
scores. The retrieved moves are suggestions for the model.

Encode each of the eight corner positions with two one-hot vectors. Each
vector has a single 1 and zeros everywhere else.

- **Piece identity** uses 8 entries, one per piece.
- **Piece and orientation** uses 24 entries, one per piece and twist (8 × 3).

Concatenating all eight pairs gives `8 × (8 + 24) = 256` entries with 16 ones.
The dot product `q · e = Σᵢ qᵢ eᵢ` counts the ones shared by the query and
example. The same piece in the same orientation earns 2 points. The same
piece with a different twist earns 1. A different piece earns 0.

### Worked example

Query: `WWYY OROR GGGG WWYY OROR BBBB`

At the UFL corner, read the colors on the up, front and left faces in that
order. The query has `YGR` and example 7 has `RYG`. The colors identify the
same piece, but its twist differs, so this corner contributes 1 point.

| Corner | URF | UFL | ULB | UBR | DFR | DLF | DBL | DRB |
|---|---|---|---|---|---|---|---|---|
| Query | YOG | YGR | WOB | WBR | WGO | WRG | YBO | YRB |
| Example 7 | WRG | RYG | WOB | WBR | YRB | OWG | YBO | GYO |
| Points | 0 | 1 | 2 | 2 | 0 | 0 | 2 | 0 |

Scores for examples 1 through 9 are `4, 4, 5, 2, 2, 3, 7, 4, 6`.
With `K = 2`, the prompt gets these two examples.

- **Example 7** — `3 × 2 + 1 × 1 + 4 × 0 = 7` out of 16.
- **Example 9** — `2 × 2 + 2 × 1 + 4 × 0 = 6` out of 16.

## Permutation matrix for a clockwise turn

Number the front stickers in row order. A clockwise quarter turn (`F`) moves
the bottom-left sticker to the top left. Each matrix row selects one input.

```text
Before    After        P          x       P x
  1 2      3 1     [0 0 1 0]    [1]      [3]
  3 4      4 2     [1 0 0 0]    [2]      [1]
                   [0 0 0 1] ×  [3]  =   [4]
                   [0 1 0 0]    [4]      [2]
```

The first row gives `0 × 1 + 0 × 2 + 1 × 3 + 0 × 4 = 3`. Reading the colors
in order `3, 1, 4, 2` changes the front face of example 4 from `OYOG` to `OOGY`.

This 4 × 4 matrix covers one face. The full 24 × 24 permutation also moves
eight neighboring stickers. Python can apply the same permutation by index.
Four identical quarter turns must restore every sticker, so `P⁴ = I`.

## Retrieval examples

### Example 1

- State (U R F D L B): `WBBY ORRR WGWB GWYG ROOO YGYB`
- Move: `F2`
- After: `WBWG OROR BWGW YBYG RROO YGYB`

### Example 2

- State (U R F D L B): `GYWB YGOR ORYG GWYB WBOR ORWB`
- Move: `U`
- After: `WGBY OROR YGYG GWYB OROR WBWB`

### Example 3

- State (U R F D L B): `YRYG OBRB OWGY WBYO GGOR WRWB`
- Move: `R'`
- After: `YWYW BBOR ORGG WWYY GGOR ORBB`

### Example 4

- State (U R F D L B): `GGGR BYYR OYOG BOYB WWOW RRWB`
- Move: `F`
- After: `GGWW GYRR OOGY YBYB WBOO RRWB`

### Example 5

- State (U R F D L B): `OROY RWBB WBGO RWYW GGOY GYRB`
- Move: `R2`
- After: `OWOW BBWR WRGG RRYY GGOY OYBB`

### Example 6

- State (U R F D L B): `WWGR WORB RBGY YBYO RYOO GGWB`
- Move: `U'`
- After: `WRWG RBRB RYGY YBYO GGOO WOWB`

### Example 7

- State (U R F D L B): `WWRW RRBY YGGR OYYG OGOW BBOB`
- Move: `R`
- After: `WGRR BRYR YYGG OOYB OGOW WBWB`

### Example 8

- State (U R F D L B): `RRWR WWWR GBGB YOYY YOOO GGBB`
- Move: `F'`
- After: `RRWW OWYR BBGG OOYY YROW GGBB`

### Example 9

- State (U R F D L B): `BOWW BYWR RRGO RGYY WGOY GOBB`
- Move: `U2`
- After: `WWOB WGWR GOGO RGYY BYOY RRBB`

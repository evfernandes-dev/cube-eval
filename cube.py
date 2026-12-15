"""Simulador do cubo 2×2: estado, giros e distância mínima."""

import random
from collections import deque

FACES = "URFDLB"
COLORS = "WRGYOB"
SOLVED = "WWWW" + "RRRR" + "GGGG" + "YYYY" + "OOOO" + "BBBB"


def validate_state(state):
    """Normaliza espaços e confere 24 adesivos com 4 de cada cor."""
    if not isinstance(state, str):
        raise ValueError("estado precisa ser texto")
    clean = "".join(state.split())
    if len(clean) != 24:
        raise ValueError(f"estado precisa ter 24 adesivos, veio com {len(clean)}")
    bad = sorted(set(clean) - set(COLORS))
    if bad:
        raise ValueError("cores inválidas: " + ", ".join(bad))
    wrong = [f"{color}={clean.count(color)}" for color in COLORS if clean.count(color) != 4]
    if wrong:
        raise ValueError("cada cor precisa aparecer 4 vezes: " + ", ".join(wrong))
    return clean


def group_state(state):
    """Devolve o estado em seis grupos de quatro, na ordem U R F D L B."""
    clean = validate_state(state)
    return " ".join(clean[start:start + 4] for start in range(0, 24, 4))


def is_solved(state):
    return validate_state(state) == SOLVED


# Cada tupla diz de onde vem o adesivo de cada posição depois do giro.
# Posições: U 0-3, R 4-7, F 8-11, D 12-15, L 16-19, B 20-23.
_BASE = {
    "U": (2, 0, 3, 1, 20, 21, 6, 7, 4, 5, 10, 11, 12, 13, 14, 15, 8, 9, 18, 19, 16, 17, 22, 23),
    "R": (0, 9, 2, 11, 6, 4, 7, 5, 8, 13, 10, 15, 12, 22, 14, 20, 16, 17, 18, 19, 3, 21, 1, 23),
    "F": (0, 1, 19, 17, 2, 5, 3, 7, 10, 8, 11, 9, 6, 4, 14, 15, 16, 12, 18, 13, 20, 21, 22, 23),
}


def inverse_permutation(permutation):
    inverse = [0] * len(permutation)
    for target, source in enumerate(permutation):
        inverse[source] = target
    return tuple(inverse)


def compose(first, second):
    """Permutação de aplicar first e depois second."""
    return tuple(first[index] for index in second)


MOVE_PERMUTATIONS = {}
for _face, _permutation in _BASE.items():
    MOVE_PERMUTATIONS[_face] = _permutation
    MOVE_PERMUTATIONS[_face + "'"] = inverse_permutation(_permutation)
    MOVE_PERMUTATIONS[_face + "2"] = compose(_permutation, _permutation)
MOVES = tuple(MOVE_PERMUTATIONS)


def apply_permutation(state, permutation):
    clean = validate_state(state)
    return "".join(clean[index] for index in permutation)


def apply_move(state, move):
    if move not in MOVE_PERMUTATIONS:
        raise ValueError(f"giro desconhecido: {move!r}")
    return apply_permutation(state, MOVE_PERMUTATIONS[move])


def bfs_distances(max_depth=3):
    """Maior distância mínima do cubo resolvido, em giros de custo 1."""
    if max_depth < 0:
        raise ValueError("max_depth não pode ser negativo")
    distances = {SOLVED: 0}
    queue = deque([SOLVED])
    while queue:
        state = queue.popleft()
        depth = distances[state]
        if depth >= max_depth:
            continue
        for move in MOVES:
            neighbor = apply_move(state, move)
            if neighbor not in distances:
                distances[neighbor] = depth + 1
                queue.append(neighbor)
    return distances


def sample_cases(seed=42, excluded=()):
    """Sorteia 20 posições: 6 a um giro, 7 a dois e 7 a três."""
    skip = {validate_state(state) for state in excluded} | {SOLVED}
    distances = bfs_distances(3)
    pools = {
        depth: sorted(state for state, value in distances.items()
                      if value == depth and state not in skip)
        for depth in (1, 2, 3)
    }
    rng = random.Random(seed)
    cases = []
    for depth, count in ((1, 6), (2, 7), (3, 7)):
        for state in rng.sample(pools[depth], count):
            cases.append({"state": state, "distance": depth})
    return cases

"""Leitura do RAG, similaridade, prompt, Ollama e execução de uma partida."""

import cube

CORNERS = (
    ("URF", (3, 4, 9)),
    ("UFL", (2, 8, 17)),
    ("ULB", (0, 16, 21)),
    ("UBR", (1, 20, 5)),
    ("DFR", (13, 11, 6)),
    ("DLF", (12, 19, 10)),
    ("DBL", (14, 23, 18)),
    ("DRB", (15, 7, 22)),
)
CORNER_NAMES = tuple(name for name, _ in CORNERS)


def corner_colors(state):
    """Lê os oito cantos na ordem das faces de cada posição."""
    clean = cube.validate_state(state)
    return tuple("".join(clean[index] for index in indices) for _, indices in CORNERS)


def corner_pieces(state):
    """Identidade da peça (cores ordenadas) e ordem que define a orientação."""
    return tuple(("".join(sorted(colors)), colors) for colors in corner_colors(state))


def corner_score(first, second):
    """0 = peça diferente, 1 = mesma peça em outra ordem, 2 = igual."""
    if set(first) != set(second):
        return 0
    return 2 if first == second else 1


def similarity(state_a, state_b):
    """Produto escalar dos one-hot por canto: oito cantos, máximo 16."""
    return sum(corner_score(a, b)
               for a, b in zip(corner_colors(state_a), corner_colors(state_b)))

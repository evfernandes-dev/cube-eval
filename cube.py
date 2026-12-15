"""Simulador do cubo 2×2: estado, giros e distância mínima."""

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

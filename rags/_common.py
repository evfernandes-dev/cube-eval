"""Helpers de estado compartilhados pelas estratégias."""


def sticker_matches(state_a, state_b):
    """Conta adesivos iguais na mesma posição (0 a 24)."""
    return sum(1 for a, b in zip(state_a, state_b) if a == b)


def uniform_faces(state):
    """Conta faces com os quatro adesivos da mesma cor (0 a 6)."""
    return sum(1 for start in range(0, 24, 4)
               if len(set(state[start:start + 4])) == 1)

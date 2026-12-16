"""Estratégia off: nenhum exemplo vai para o prompt."""

import cube

NAME = "Sem exemplos"


def select(state, examples, visited):
    """Não recupera exemplos e libera todos os giros."""
    return {
        "retrieved": [],
        "allowed_moves": cube.MOVES,
        "avoid": [],
        "debug": {},
    }

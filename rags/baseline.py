"""Estratégia baseline: o retrieve() atual com k=2."""

import agent
import cube

NAME = "Baseline (k=2)"


def select(state, examples, visited):
    """Recupera os dois exemplos mais similares, como o RAG atual."""
    retrieved = agent.retrieve(state, examples, k=2)
    return {
        "retrieved": retrieved,
        "allowed_moves": cube.MOVES,
        "avoid": [],
        "debug": {"k": 2},
    }

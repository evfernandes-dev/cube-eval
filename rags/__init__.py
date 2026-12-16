"""Estratégias de RAG plugáveis para o cube-eval.

Contrato
--------
Cada estratégia é um módulo dentro desta pasta com:

    NAME = "texto curto"

    def select(state, examples, visited) -> dict:
        ...

O dicionário devolvido por select() aceita as chaves:

    "retrieved": lista de (Example, score)  # exemplos que vão para o prompt
    "allowed_moves": lista de giros         # padrão: cube.MOVES
    "avoid": lista de giros                 # padrão: []
    "debug": dict livre                     # vai para o log do passo

Regra fixa para TODAS as estratégias: é proibido usar cube.bfs_distances() ou
qualquer busca de solução. A estratégia pode simular giros com
cube.apply_move(), mas quem escolhe o giro é o modelo.
"""

import importlib
import pkgutil

_ORDEM_CONHECIDA = ("off", "baseline", "flash", "fast")


def available():
    """Lista os nomes das estratégias encontradas na pasta rags/."""
    encontradas = [name for _finder, name, _ispkg
                   in pkgutil.iter_modules(__path__)
                   if not name.startswith("_")]
    conhecidas = [name for name in _ORDEM_CONHECIDA if name in encontradas]
    extras = sorted(name for name in encontradas
                    if name not in _ORDEM_CONHECIDA)
    return conhecidas + extras


def load(name):
    """Carrega e valida o módulo de uma estratégia pelo nome do arquivo."""
    if name not in available():
        raise KeyError(f"estratégia desconhecida: {name!r}")
    modulo = importlib.import_module(f"{__name__}.{name}")
    nome = getattr(modulo, "NAME", None)
    if not isinstance(nome, str) or not nome.strip():
        raise ValueError(f"estratégia {name!r} sem NAME válido")
    if not callable(getattr(modulo, "select", None)):
        raise ValueError(f"estratégia {name!r} sem função select()")
    return modulo

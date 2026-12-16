"""Estratégia Hybrid (Fast): RAG híbrido com reranking por simulação e ciclo.

A estratégia tem três partes:

1. Recuperação híbrida: cada exemplo do RAG.md recebe dois sinais medidos
   entre o estado atual e o "State" do exemplo:
   - similaridade de cantos do agent.similarity() (peça + torção, 0 a 16);
   - quantidade de adesivos na mesma posição (0 a 24), um sinal posicional
     diferente do de cantos.
   Cada sinal gera um ranking (empate pelo número do exemplo) e os dois
   rankings são fundidos por Reciprocal Rank Fusion (RRF):
   soma de 1 / (RRF_K + posição) nos dois rankings. Os primeiros
   SIMULATION_POOL candidatos do ranking híbrido vão para a simulação.

2. Reranking por simulação: para cada candidato do pool, o giro do exemplo
   é aplicado ao ESTADO ATUAL com cube.apply_move(). O estado simulado é
   avaliado por uma heurística leve, sem nenhuma busca de solução:
   - bônus grande se o estado simulado for o cubo resolvido (cube.is_solved);
   - similaridade de cantos do estado simulado com cube.SOLVED;
   - adesivos já na posição certa em relação a cube.SOLVED;
   - quantidade de faces com os quatro adesivos da mesma cor;
   - pequena penalidade se o estado simulado já estiver em "visited".
   O pool é reordenado por essa heurística (empate pelo híbrido, depois pelo
   número) e no máximo MAX_RETRIEVED = 2 exemplos vão para o prompt.

3. Cycle avoidance: todo giro que leva a um estado em "visited" entra em
   "avoid" e sai de "allowed_moves". Se todos os giros levarem a estados
   visitados, não travamos: "allowed_moves" volta a ser cube.MOVES (todos os
   giros) e o fallback fica registrado no debug. O modelo continua livre
   para responder qualquer giro válido, inclusive um que estava em "avoid";
   a estratégia não trata isso como erro.

O dicionário "debug" contém apenas números, textos, listas, booleanos,
None e dicionários (nada de objetos Example), então é salvável em JSON.
"""

import agent
import cube

NAME = "Hybrid (Fast)"

MAX_RETRIEVED = 2
SIMULATION_POOL = 4
RRF_K = 10
SOLVED_BONUS = 1000
CORNER_WEIGHT = 4
STICKER_WEIGHT = 2
UNIFORM_FACE_WEIGHT = 5
CYCLE_PENALTY = 30


def _sticker_matches(first, second):
    """Conta posições (0..23) com a mesma cor nos dois estados."""
    return sum(1 for a, b in zip(first, second) if a == b)


def _uniform_faces(state):
    """Conta faces (grupos de 4) com os quatro adesivos da mesma cor."""
    return sum(1 for start in range(0, 24, 4)
               if len(set(state[start:start + 4])) == 1)


def _simulation_score(state, visited):
    """Heurística do estado simulado; devolve números prontos para o debug."""
    solved = cube.is_solved(state)
    corner_score = agent.similarity(state, cube.SOLVED)
    sticker_score = _sticker_matches(state, cube.SOLVED)
    uniform = _uniform_faces(state)
    penalty = CYCLE_PENALTY if state in visited else 0
    heuristic = (CORNER_WEIGHT * corner_score
                 + STICKER_WEIGHT * sticker_score
                 + UNIFORM_FACE_WEIGHT * uniform
                 - penalty)
    if solved:
        heuristic += SOLVED_BONUS
    return {
        "solved": solved,
        "corner_similarity_solved": corner_score,
        "stickers_solved": sticker_score,
        "uniform_faces": uniform,
        "cycle_penalty": penalty,
        "heuristic": heuristic,
    }

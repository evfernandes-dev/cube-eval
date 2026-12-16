"""Estratégia "Hybrid RAG with Simulation-Based Reranking and Cycle Avoidance".

A ideia é escolher poucos exemplos para o prompt combinando três filtros:

1. Hybrid retrieval: cada exemplo do RAG.md recebe dois sinais de similaridade
   com o estado atual — a similaridade de cantos de agent.similarity() e a
   contagem de adesivos na mesma posição (0 a 24). Os dois rankings são
   fundidos por Reciprocal Rank Fusion (RRF), com desempate pelo número do
   exemplo. Exemplos com o mesmo estado atual são descartados, como no
   retrieve() original.
2. Simulation-based reranking: para cada candidato, o giro sugerido pelo
   exemplo é aplicado ao estado ATUAL com cube.apply_move(). O estado simulado
   é pontuado por uma heurística simples: adesivos já na posição resolvida
   (comparação com cube.SOLVED) mais 4 pontos por face uniforme. Quanto maior
   a pontuação, melhor o candidato; a nota híbrida desempata. Os dois melhores
   vão para o prompt (no máximo 2).
3. Cycle avoidance: olhando para "visited", os giros que levariam a um estado
   já visto viram "avoid" e saem de "allowed_moves". Se TODOS os giros levarem
   a estados visitados, a estratégia não trava: devolve todos os giros em
   "allowed_moves", deixa "avoid" vazio e registra o fallback no debug.

Nada aqui usa cube.bfs_distances() ou qualquer busca de solução: a estratégia
só simula giros com cube.apply_move(); quem escolhe o giro é o modelo. O debug
é montado só com números, textos, listas e dicionários (salvável em JSON).
"""

import agent
import cube


NAME = "Hybrid (Flash)"
MAX_EXAMPLES = 2
RRF_K = 60


def _sticker_matches(state_a, state_b):
    """Conta adesivos iguais na mesma posição (0 a 24)."""
    return sum(1 for a, b in zip(state_a, state_b) if a == b)


def _uniform_faces(state):
    """Conta faces com os quatro adesivos da mesma cor (0 a 6)."""
    return sum(1 for start in range(0, 24, 4)
               if len(set(state[start:start + 4])) == 1)


def _simulation_heuristic(state):
    """Heurística do estado simulado: adesivos resolvidos + faces uniformes."""
    aligned = sum(1 for a, b in zip(state, cube.SOLVED) if a == b)
    faces = _uniform_faces(state)
    return aligned + 4 * faces, aligned, faces


def _cycle_filter(clean, visited):
    """Separa giros seguros dos que voltam para um estado já visitado."""
    revisiting = []
    safe = []
    for move in cube.MOVES:
        if cube.apply_move(clean, move) in visited:
            revisiting.append(move)
        else:
            safe.append(move)
    if not safe:
        return list(cube.MOVES), [], revisiting, True
    return safe, revisiting, revisiting, False

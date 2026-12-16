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


def select(state, examples, visited):
    """Escolhe até dois exemplos, giros permitidos, giros a evitar e debug."""
    clean = cube.validate_state(state)
    example_list = list(examples or [])
    visited_set = set(visited or ())
    notes = []

    excluded = [example.number for example in example_list
                if example.state == clean]
    candidates = [example for example in example_list
                  if example.state != clean]
    scored = []
    retrieved = []
    hybrid_order = []
    pool_indices = []
    reranked = []
    pool_set = set()

    if not candidates:
        notes.append("nenhum exemplo candidato (lista vazia ou igual ao estado atual)")
    else:
        # 1) Recuperação híbrida: cantos + adesivos na mesma posição.
        for index, example in enumerate(candidates):
            scored.append({
                "example": example,
                "number": example.number,
                "move": example.move,
                "corner_similarity": agent.similarity(clean, example.state),
                "sticker_matches": _sticker_matches(clean, example.state),
                "index": index,
            })
        corner_order = sorted(
            range(len(scored)),
            key=lambda i: (-scored[i]["corner_similarity"],
                           scored[i]["number"], scored[i]["index"]))
        for rank, i in enumerate(corner_order, start=1):
            scored[i]["rank_corner"] = rank
        sticker_order = sorted(
            range(len(scored)),
            key=lambda i: (-scored[i]["sticker_matches"],
                           scored[i]["number"], scored[i]["index"]))
        for rank, i in enumerate(sticker_order, start=1):
            scored[i]["rank_sticker"] = rank
        for item in scored:
            item["hybrid_score"] = (
                1.0 / (RRF_K + item["rank_corner"])
                + 1.0 / (RRF_K + item["rank_sticker"]))
        hybrid_order = sorted(
            range(len(scored)),
            key=lambda i: (-scored[i]["hybrid_score"],
                           -scored[i]["corner_similarity"],
                           -scored[i]["sticker_matches"],
                           scored[i]["number"], scored[i]["index"]))

        # 2) Reranking por simulação sobre o estado ATUAL.
        pool_indices = hybrid_order[:SIMULATION_POOL]
        pool_set = set(pool_indices)
        for i, item in enumerate(scored):
            if i in pool_set:
                simulated = cube.apply_move(clean, item["move"])
                stats = _simulation_score(simulated, visited_set)
                item.update({"simulated_state": simulated, **stats})
            else:
                item.update({
                    "simulated_state": None,
                    "solved": None,
                    "corner_similarity_solved": None,
                    "stickers_solved": None,
                    "uniform_faces": None,
                    "cycle_penalty": None,
                    "heuristic": None,
                })
        reranked = sorted(
            pool_indices,
            key=lambda i: (-scored[i]["heuristic"],
                           -scored[i]["hybrid_score"],
                           -scored[i]["corner_similarity"],
                           -scored[i]["sticker_matches"],
                           scored[i]["number"], scored[i]["index"]))
        retrieved = [(scored[i]["example"], scored[i]["heuristic"])
                     for i in reranked[:MAX_RETRIEVED]]
        notes.append(
            f"{len(scored)} candidato(s) pontuado(s) por cantos e adesivos; "
            f"pool de simulação: top {len(pool_indices)} do híbrido")
        notes.append(
            "reranking pelo estado simulado (resolvido > cantos > adesivos > "
            "faces uniformes; penalidade para estado visitado)")

    # 3) Cycle avoidance com base em visited.
    avoid = []
    safe_moves = []
    for move in cube.MOVES:
        next_state = cube.apply_move(clean, move)
        if next_state in visited_set:
            avoid.append(move)
        else:
            safe_moves.append(move)
    cycle_relaxed = not safe_moves
    if cycle_relaxed:
        allowed_moves = list(cube.MOVES)
        notes.append(
            "todos os giros levam a estados visitados; liberando todos os "
            "giros para não travar (fallback)")
    else:
        allowed_moves = safe_moves
        if avoid:
            notes.append(
                f"{len(avoid)} giro(s) em avoid por levarem a estados já "
                "visitados")

    # 4) Debug somente com dados JSON.
    debug_candidates = []
    for i in hybrid_order:
        item = scored[i]
        debug_candidates.append({
            "number": item["number"],
            "move": item["move"],
            "corner_similarity": item["corner_similarity"],
            "sticker_matches": item["sticker_matches"],
            "rank_corner": item["rank_corner"],
            "rank_sticker": item["rank_sticker"],
            "hybrid_score": round(item["hybrid_score"], 6),
            "in_simulation_pool": i in pool_set,
            "simulated_state": item["simulated_state"],
            "solved": item["solved"],
            "corner_similarity_solved": item["corner_similarity_solved"],
            "stickers_solved": item["stickers_solved"],
            "uniform_faces": item["uniform_faces"],
            "cycle_penalty": item["cycle_penalty"],
            "heuristic": item["heuristic"],
        })
    debug = {
        "strategy": NAME,
        "rrf_k": RRF_K,
        "simulation_pool_size": SIMULATION_POOL,
        "candidate_count": len(scored),
        "excluded_same_state": excluded,
        "candidates": debug_candidates,
        "rerank_pool": [scored[i]["number"] for i in pool_indices],
        "reranked": [scored[i]["number"] for i in reranked],
        "retrieved": [example.number for example, _score in retrieved],
        "visited_count": len(visited_set),
        "avoid": list(avoid),
        "allowed_moves": list(allowed_moves),
        "cycle_relaxed": cycle_relaxed,
        "notes": notes,
    }
    return {
        "retrieved": retrieved,
        "allowed_moves": allowed_moves,
        "avoid": avoid,
        "debug": debug,
    }

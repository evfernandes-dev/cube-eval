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


def _select_candidates(clean, examples):
    """Hybrid retrieval + reranking por simulação; devolve candidatos ordenados."""
    excluded = []
    pool = []
    for example in examples:
        example_state = cube.validate_state(example.state)
        if example_state == clean:
            excluded.append(example.number)
            continue
        corner = agent.similarity(clean, example_state)
        exact = _sticker_matches(clean, example_state)
        pool.append({
            "example": example,
            "number": example.number,
            "move": example.move,
            "corner": corner,
            "exact": exact,
        })

    by_corner = sorted(pool, key=lambda item: (-item["corner"], item["number"]))
    by_exact = sorted(pool, key=lambda item: (-item["exact"], item["number"]))
    for rank, item in enumerate(by_corner, start=1):
        item["corner_rank"] = rank
    for rank, item in enumerate(by_exact, start=1):
        item["exact_rank"] = rank

    for item in pool:
        item["hybrid"] = (1.0 / (RRF_K + item["corner_rank"])
                          + 1.0 / (RRF_K + item["exact_rank"]))
        simulated = cube.apply_move(clean, item["move"])
        sim_score, aligned, faces = _simulation_heuristic(simulated)
        item["sim_score"] = sim_score
        item["sim_aligned"] = aligned
        item["sim_faces"] = faces
        item["final"] = sim_score + item["hybrid"]

    pool.sort(key=lambda item: (-item["final"], item["number"]))
    return pool, excluded


def select(state, examples, visited):
    """Escolhe até 2 exemplos e aplica a evitação de ciclos."""
    clean = cube.validate_state(state)
    seen = set(visited or ())
    candidates, excluded = _select_candidates(clean, list(examples or ()))
    allowed_moves, avoid, revisiting, fallback = _cycle_filter(clean, seen)

    notes = []
    if excluded:
        notes.append("estado igual ao atual descartado: "
                     + ", ".join(str(number) for number in excluded))
    if not candidates:
        notes.append("nenhum exemplo elegível para o prompt")
    if fallback:
        notes.append("todos os giros levam a estado visitado; "
                     "liberando todos os giros")
    elif revisiting:
        notes.append(f"{len(revisiting)} giro(s) marcados para evitar ciclo")

    selected = candidates[:MAX_EXAMPLES]
    selected_numbers = [item["number"] for item in selected]
    candidates_debug = []
    for index, item in enumerate(candidates):
        candidates_debug.append({
            "number": item["number"],
            "move": item["move"],
            "corner": item["corner"],
            "exact": item["exact"],
            "corner_rank": item["corner_rank"],
            "exact_rank": item["exact_rank"],
            "hybrid": round(item["hybrid"], 6),
            "sim_score": item["sim_score"],
            "sim_aligned": item["sim_aligned"],
            "sim_faces": item["sim_faces"],
            "final": round(item["final"], 6),
            "selected": index < MAX_EXAMPLES,
        })

    debug = {
        "notes": notes,
        "max_examples": MAX_EXAMPLES,
        "excluded_same_state": excluded,
        "selected": selected_numbers,
        "candidates": candidates_debug,
        "cycle": {
            "visited_count": len(seen),
            "avoid": list(avoid),
            "allowed_moves": list(allowed_moves),
            "revisiting": list(revisiting),
            "fallback_all_visited": fallback,
        },
    }
    retrieved = [(item["example"], round(item["final"], 6))
                 for item in selected]
    return {
        "retrieved": retrieved,
        "allowed_moves": list(allowed_moves),
        "avoid": list(avoid),
        "debug": debug,
    }

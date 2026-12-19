"""Políticas de controle: o que os 20 casos rendem sem nenhum modelo.

Sem Ollama e sem rede: só o simulador de `cube.py` e os mesmos casos de
`agent.benchmark_cases()`. Serve para responder se a taxa de acerto
relatada no README é habilidade do modelo ou piso do problema.
"""

import random

import agent
import cube

TRIALS = 200
BASELINE_SEED = 1
# Giro que o modelo repete em 59,5% das respostas do benchmark.
CONSTANT_MOVE = "R'"


def play(policy, state, rng, limit=agent.MAX_MOVES):
    """Joga uma partida com a política e devolve jogadas e repetições."""
    current = cube.validate_state(state)
    visited = {current}
    repetitions = 0
    for number in range(1, limit + 1):
        current = cube.apply_move(current, policy(rng, current))
        if current in visited:
            repetitions += 1
        visited.add(current)
        if current == cube.SOLVED:
            return {"solved": True, "moves": number,
                    "repetitions": repetitions}
    return {"solved": False, "moves": limit, "repetitions": repetitions}


def run_policy(policy, cases=None, trials=TRIALS, seed=BASELINE_SEED):
    """Repete a política em todos os casos e soma o placar."""
    case_list = list(cases if cases is not None else agent.benchmark_cases())
    games = solved = repeated = 0
    winning_moves = []
    for trial in range(trials):
        rng = random.Random(seed + trial)
        for case in case_list:
            result = play(policy, case["state"], rng)
            games += 1
            repeated += bool(result["repetitions"])
            if result["solved"]:
                solved += 1
                winning_moves.append(result["moves"])
    return {"games": games, "solved": solved, "repeated": repeated,
            "winning_moves": winning_moves}


def uniform_policy(rng, _state):
    """Sorteia um giro qualquer entre os nove, ignorando o estado."""
    return rng.choice(cube.MOVES)


def constant_policy(_rng, _state, move=CONSTANT_MOVE):
    """Repete sempre o mesmo giro, sem olhar o estado."""
    return move


def observed_policy(counts):
    """Amostra giros com a frequência observada, mas ignorando o estado.

    Separa o viés de saída do modelo da leitura do cubo: se esta política
    empata com o modelo, o que o modelo faz é só repetir o próprio viés.
    """
    moves = sorted(counts)
    weights = [counts[move] for move in moves]
    if not moves or sum(weights) <= 0:
        raise ValueError("preciso de pelo menos um giro com contagem")

    def policy(rng, _state):
        return rng.choices(moves, weights)[0]
    return policy

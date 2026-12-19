"""Políticas de controle: o que os 20 casos rendem sem nenhum modelo.

Sem Ollama e sem rede: só o simulador de `cube.py` e os mesmos casos de
`agent.benchmark_cases()`. Serve para responder se a taxa de acerto
relatada no README é habilidade do modelo ou piso do problema.
"""

import argparse
import collections
import json
import math
import random
from pathlib import Path

import agent
import cube

ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARK = ROOT / "results" / "benchmark_t00-10_s42.jsonl"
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


def load_records(path=DEFAULT_BENCHMARK):
    """Lê o JSONL do benchmark versionado em results/."""
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"linha {number} inválida: {error}") from error
    return records


def move_counts(records, rag=None):
    """Conta os giros jogados, opcionalmente só de uma condição de RAG."""
    counts = collections.Counter()
    for record in records:
        if rag is not None and bool(record.get("rag")) != bool(rag):
            continue
        counts.update(record.get("moves") or ())
    return counts


def single_move_games(records, rag=None, move=CONSTANT_MOVE):
    """Quantos jogos usaram só esse giro, do primeiro passo ao último."""
    total = repeats = 0
    for record in records:
        if rag is not None and bool(record.get("rag")) != bool(rag):
            continue
        moves = record.get("moves") or ()
        total += 1
        if moves and set(moves) == {move}:
            repeats += 1
    return repeats, total


def paired_outcomes(records, temperature=None):
    """Pares (sem RAG, com RAG) do mesmo caso e temperatura."""
    by_key = {}
    for record in records:
        if temperature is not None and record.get("temperature") != temperature:
            continue
        key = (record.get("case_id"), record.get("temperature"))
        by_key.setdefault(key, {})[bool(record.get("rag"))] = (
            record.get("status") == "solved")
    return [(value[False], value[True]) for value in by_key.values()
            if False in value and True in value]


def mcnemar(pairs):
    """McNemar exato: discordâncias sob binomial(n, 0,5), duas caudas."""
    only_first = sum(1 for first, second in pairs if first and not second)
    only_second = sum(1 for first, second in pairs if second and not first)
    total = only_first + only_second
    if total == 0:
        return {"only_first": 0, "only_second": 0, "p_value": 1.0}
    smaller = min(only_first, only_second)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / 2 ** total
    return {"only_first": only_first, "only_second": only_second,
            "p_value": min(1.0, 2 * tail)}


def wilson_interval(successes, total, z=1.96):
    """Intervalo de Wilson de 95% para uma proporção; (0,0; 0,0) se n=0."""
    if total <= 0:
        return 0.0, 0.0
    phat = successes / total
    denominator = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(phat * (1 - phat) / total
                           + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _rate(successes, total):
    """Taxa com intervalo de Wilson, pronta para a tabela."""
    low, high = wilson_interval(successes, total)
    pct = 100.0 * successes / total if total else 0.0
    return (f"{successes}/{total} ({pct:.1f}%) "
            f"IC95% [{100 * low:.1f}%, {100 * high:.1f}%]")


def format_report(records, trials=TRIALS, seed=BASELINE_SEED):
    """Monta o relatório das políticas de controle e dos pares com RAG."""
    cases = agent.benchmark_cases()
    counts_off = move_counts(records, rag=False)
    policies = [
        ("aleatória uniforme", uniform_policy, trials),
        (f"constante {CONSTANT_MOVE}", constant_policy, 1),
        ("distribuição observada", observed_policy(counts_off), trials),
    ]
    lines = ["Políticas de controle nos mesmos 20 casos (sem modelo):"]
    for name, policy, policy_trials in policies:
        stats = run_policy(policy, cases, trials=policy_trials, seed=seed)
        lines.append(f"  {name}: {_rate(stats['solved'], stats['games'])} · "
                     f"jogos com repetição "
                     f"{stats['repeated']}/{stats['games']}")
    repeats, total = single_move_games(records, rag=False)
    lines.append(f"Jogos sem RAG em que o modelo só jogou {CONSTANT_MOVE}: "
                 f"{repeats}/{total}")
    lines.append("Giros jogados sem RAG: " + " · ".join(
        f"{move} {count}" for move, count in counts_off.most_common()))
    lines.append("McNemar (sem RAG × com RAG), pares do mesmo caso:")
    for temperature in (None, *agent.TEMPERATURES):
        result = mcnemar(paired_outcomes(records, temperature=temperature))
        label = "todas" if temperature is None else f"T={temperature}"
        lines.append(f"  {label}: {result['only_first']} × "
                     f"{result['only_second']} discordâncias · "
                     f"p = {result['p_value']:.4f}")
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Políticas de controle para o benchmark do cube-eval.")
    parser.add_argument("--input", default=str(DEFAULT_BENCHMARK),
                        help="JSONL do benchmark (padrão: %(default)s)")
    parser.add_argument("--trials", type=int, default=TRIALS,
                        help="repetições das políticas aleatórias "
                             "(padrão: %(default)s)")
    parser.add_argument("--seed", type=int, default=BASELINE_SEED,
                        help="semente das políticas (padrão: %(default)s)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        records = load_records(args.input)
    except (OSError, ValueError) as error:
        print(f"não consegui ler {args.input}: {error}")
        return 2
    print(format_report(records, trials=args.trials, seed=args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

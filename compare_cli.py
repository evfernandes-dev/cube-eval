"""Roda a comparação Flash × Fast sem interface gráfica."""

import argparse
import threading
from pathlib import Path

import agent
import cuboeval
import cubogui
import rags

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results_compare.jsonl"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Compara duas estratégias de RAG nos 20 casos do benchmark.")
    parser.add_argument("--resume", action="store_true",
                        help="retoma resultados compatíveis já gravados")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="arquivo JSONL de saída (padrão: results_compare.jsonl)")
    parser.add_argument("--temperature", default="0.5",
                        help="temperatura de 0 a 1 (padrão: 0.5)")
    parser.add_argument("--seed", default="42",
                        help="semente base (padrão: 42)")
    parser.add_argument("--left", default=cubogui.COMPARE_LEFT_DEFAULT,
                        help="estratégia da esquerda (padrão: flash)")
    parser.add_argument("--right", default=cubogui.COMPARE_RIGHT_DEFAULT,
                        help="estratégia da direita (padrão: fast)")
    return parser


def _emit_factory(left_key, right_key):
    def emit(message):
        kind = message[0]
        if kind == "compare_case_start":
            _, index, total, case = message
            print(f"[caso {index + 1}/{total}] {case['case_id']} "
                  f"dificuldade={case['distance']} · inicio", flush=True)
        elif kind == "compare_step":
            _, side, event = message
            label = "esq" if side == "left" else "dir"
            strategy_key = left_key if side == "left" else right_key
            retrieved = event.get("retrieved") or []
            examples = ",".join(f"#{item['number']}" for item in retrieved)
            moves = event.get("moves") or []
            last = moves[-1] if moves else "?"
            print(f"  {label} {strategy_key} passo {event.get('step')}: {last}"
                  f" · giros {event.get('step')}/{agent.MAX_MOVES}"
                  f" · repetições {event.get('repetitions')}"
                  f" · exemplos [{examples}]", flush=True)
        elif kind == "compare_side_finished":
            _, side, game = message
            label = "esq" if side == "left" else "dir"
            strategy_key = left_key if side == "left" else right_key
            sequence = " ".join(game.get("moves") or []) or "—"
            extra = ""
            if game.get("error"):
                extra = f" · erro: {game['error']}"
            print(f"  {label} {strategy_key} fim: {game['status']}"
                  f" · usados {game['total_moves']}"
                  f" · repetições {game['repetitions']}"
                  f" · sequência {sequence}{extra}", flush=True)
        elif kind == "compare_progress":
            _, done, total, case_id = message
            print(f"[progresso] {done}/{total} casos concluídos ({case_id})",
                  flush=True)
        elif kind == "compare_done":
            result = message[1]
            state = ("erro" if result.get("error")
                     else "interrompida" if result.get("stopped")
                     else "concluída")
            print(f"[fim] comparação {state} · registros="
                  f"{len(result.get('records') or [])} · vencedor="
                  f"{result.get('winner')}", flush=True)
            if result.get("error"):
                print(f"[erro] {result['error']}", flush=True)
    return emit


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        temperature = cuboeval.parse_temperature(args.temperature)
        seed = cuboeval.parse_seed(args.seed)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        print(f"argumento inválido: {exc}", flush=True)
        return 2
    available = rags.available()
    left_key = args.left
    right_key = args.right
    for key in (left_key, right_key):
        if key not in available:
            print(f"estratégia desconhecida: {key!r} "
                  f"(disponíveis: {', '.join(available)})", flush=True)
            return 2
    try:
        examples = agent.load_examples()
    except (OSError, ValueError) as exc:
        print(f"não consegui ler o RAG.md: {exc}", flush=True)
        return 2
    try:
        cases = [{"case_id": case["case_id"], "state": case["state"],
                  "distance": int(case["distance"])}
                 for case in agent.benchmark_cases(seed=seed,
                                                   examples=examples)]
    except (OSError, ValueError) as exc:
        print(f"não deu para montar os casos: {exc}", flush=True)
        return 2
    target = Path(args.output)
    existing = []
    try:
        if target.exists():
            if not args.resume:
                raise ValueError(
                    f"{target} já existe; use --resume ou outro --output")
            existing = agent.load_records(target)
            cubogui.check_compare_records(existing, cases, seed, temperature,
                                          left_key, right_key)
    except (OSError, ValueError) as exc:
        print(f"não deu para retomar {target.name}: {exc}", flush=True)
        return 2
    print(f"Comparar: {left_key} (esq) × {right_key} (dir) · "
          f"{len(cases)} casos · temperatura={temperature:g} · seed={seed} · "
          f"saída={target} · retomando={bool(existing)}", flush=True)
    params = {
        "cases": cases,
        "seed": seed,
        "temperature": temperature,
        "left_key": left_key,
        "right_key": right_key,
        "examples": list(examples),
        "existing": list(existing),
        "output": str(target),
        "mode_all": True,
    }
    stop_event = threading.Event()
    try:
        result = cubogui.run_compare(
            params, stop_event=stop_event,
            emit=_emit_factory(left_key, right_key), ask=None)
    except KeyboardInterrupt:
        stop_event.set()
        print("interrompido; retome com --resume.", flush=True)
        return 130
    if result.get("error"):
        return 2
    if result.get("stopped"):
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Menu, desenho do cubo, argumentos, avaliação e saída."""

import argparse
import math
import os
import random
import re
import shutil
import sys
from pathlib import Path

import agent
import cube

DASH = "—"
CELL_WIDTH = 5
PAIR_GAP = 4
ANSI_PATTERN = re.compile(r"\x1b\[[0-9;]*m")
RESET = "\033[0m"
COLOR_CODES = {
    "W": "\033[97m",
    "R": "\033[91m",
    "G": "\033[92m",
    "Y": "\033[93m",
    "O": "\033[38;5;208m",
    "B": "\033[94m",
}
BLOCK = "██"


def use_color(stream=None, env=None):
    """Só usa ANSI em terminal interativo e sem NO_COLOR definido."""
    if env is None:
        env = os.environ
    if "NO_COLOR" in env:
        return False
    stream = stream if stream is not None else sys.stdout
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _enable_windows_ansi():
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        for handle in (-11, -12):
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def color_token(color):
    return COLOR_CODES[color] + BLOCK + RESET


def draw_cube(state, color=None, stream=None, env=None):
    """Cubo em cores no terminal; letras quando redirecionado ou NO_COLOR."""
    if color is None:
        color = use_color(stream, env)
    if not color:
        return render_cube(state)
    _enable_windows_ansi()
    return render_cube(state, token=color_token)


def visible_width(text):
    return len(ANSI_PATTERN.sub("", text))


def _pad_to(text, width):
    return text + " " * max(0, width - visible_width(text))


def _center(text, width):
    spare = max(0, width - len(text))
    left = spare // 2
    return " " * left + text + " " * (spare - left)


def terminal_width(stream=None):
    try:
        return shutil.get_terminal_size(fallback=(80, 24)).columns
    except (OSError, ValueError):
        return 80


def render_pair(initial, current, color=False, width=None):
    """Cubo inicial e atual lado a lado, ou empilhados se a tela for estreita."""
    if width is None:
        width = terminal_width()
    left = draw_cube(initial, color=color).splitlines()
    right = draw_cube(current, color=color).splitlines()
    box_width = max(visible_width(line) for line in left + right)
    needed = box_width * 2 + PAIR_GAP
    if width < needed:
        return "\n".join(["inicial"] + left + ["atual"] + right)
    lines = [_center("inicial", box_width) + " " * PAIR_GAP + _center("atual", box_width)]
    for left_line, right_line in zip(left, right):
        lines.append(_pad_to(left_line, box_width) + " " * PAIR_GAP + right_line)
    return "\n".join(lines)


STATUS_REASONS = {
    "solved": "solução confirmada pelo simulador",
    "invalid_response": "resposta inválida do modelo",
    "move_limit": "limite de 8 giros atingido sem solução",
}


def game_minimum(game):
    if game.get("difficulty") is not None:
        return int(game["difficulty"])
    return cube.bfs_distances(3).get(game["initial_state"])


def render_final_screen(game, color=False, width=None):
    """Tela final que fica visível para print: sequência, mínimo, validação."""
    initial = game["initial_state"]
    final_state = game["states"][-1]
    status = game["status"]
    total = int(game["total_moves"])
    confirmed = cube.is_solved(final_state)
    minimum = game_minimum(game)
    extras = game.get("extra_moves")
    if extras is None and status == "solved" and minimum is not None:
        extras = total - minimum
    if status == "solved":
        validation = ("validação: cada resposta aceita era um giro válido; "
                      "estado final conferido pelo simulador")
    elif status == "invalid_response":
        validation = "validação: " + (game.get("error") or "resposta inválida")
    else:
        validation = f"validação: {total} giros válidos aplicados; cubo não resolvido"
    retrieval = game["retrievals"][0] if game.get("retrievals") else []
    sequence = " ".join(game["moves"]) if game["moves"] else DASH
    lines = [
        "CUBO 2×2 · você escolhe, o Qwen joga",
        f"partida final · modelo: {game.get('model', agent.MODEL)}  ·  "
        f"temperatura: {game.get('temperature', 0.0):g}  ·  "
        f"semente: {game.get('seed', 0)}  ·  "
        f"RAG: {'ligado' if game.get('rag') else 'desligado'}",
        "exemplos recuperados: " + format_examples(retrieval),
        "",
        render_pair(initial, final_state, color=color, width=width),
        "",
        "sequência completa: " + sequence,
        f"mínimo: {minimum if minimum is not None else DASH} giro(s)  ·  "
        f"giros usados: {total}  ·  extras: {extras if extras is not None else DASH}",
        f"repetições: {game.get('repetitions', 0)}",
        "cubo montado: " + ("sim (confirmado pelo simulador)" if confirmed else "não"),
        validation,
        "motivo do fim: " + STATUS_REASONS.get(status, status),
    ]
    return "\n".join(lines)


def run_game_screen(initial_state, temperature, seed=0, rag=False, examples=None,
                    ask=None, case_index=0, difficulty=None, model=agent.MODEL,
                    stream=None, env=None, color=None, width=None):
    """Roda a partida com telas ao vivo e deixa a tela final impressa."""
    stream = stream if stream is not None else sys.stdout
    if env is None:
        env = os.environ
    if color is None:
        color = use_color(stream, env)
    if width is None:
        width = terminal_width(stream)
    game = run_live_game(
        initial_state, temperature, seed=seed, rag=rag, examples=examples,
        ask=ask, case_index=case_index, difficulty=difficulty, model=model,
        stream=stream, env=env, color=color, width=width)
    if _is_tty(stream) and "NO_COLOR" not in env:
        print("\033[2J\033[H", end="", file=stream)
    print(render_final_screen(game, color=color, width=width),
          file=stream, flush=True)
    return game


def draw_pair(initial, current, color=None, stream=None, env=None, width=None):
    if color is None:
        color = use_color(stream, env)
    if color:
        _enable_windows_ansi()
    return render_pair(initial, current, color=color, width=width)


def _is_tty(stream):
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def format_examples(items):
    if not items:
        return DASH
    return ", ".join(f"#{item['number']} ({item['score']} pts)" for item in items)


def render_live_screen(initial, current, model=agent.MODEL, temperature=0.0,
                       seed=0, rag=False, retrieved=(), moves=(), step=None,
                       repetitions=0, message="", color=False, width=None,
                       limit=agent.MAX_MOVES):
    moves = list(moves)
    if step is None:
        step = len(moves)
    lines = [
        "CUBO 2×2 · você escolhe, o Qwen joga",
        f"modelo: {model}  ·  temperatura: {temperature:g}  ·  "
        f"semente: {seed}  ·  RAG: {'ligado' if rag else 'desligado'}",
        "exemplos recuperados: " + format_examples(retrieved),
        "",
        render_pair(initial, current, color=color, width=width),
        "",
        f"giro atual: {moves[-1] if moves else DASH}  ·  "
        f"giros: {step}/{limit}  ·  repetições: {repetitions}",
        "últimas jogadas: " + (" ".join(moves[-3:]) if moves else DASH),
    ]
    if message:
        lines.append(message)
    return "\n".join(lines)


def run_live_game(initial_state, temperature, seed=0, rag=False, examples=None,
                  ask=None, case_index=0, difficulty=None, model=agent.MODEL,
                  stream=None, env=None, color=None, width=None):
    """Joga mostrando a tela inicial e uma atualização a cada giro."""
    stream = stream if stream is not None else sys.stdout
    if env is None:
        env = os.environ
    if color is None:
        color = use_color(stream, env)
    if width is None:
        width = terminal_width(stream)
    clear = _is_tty(stream) and "NO_COLOR" not in env
    clean = cube.validate_state(initial_state)
    example_list = list(examples or [])
    first = agent.retrieve(clean, example_list) if rag else []
    first_items = [{"number": example.number, "score": int(score)}
                   for example, score in first]

    def show(current, moves, step, repetitions, retrieved_items, message):
        screen = render_live_screen(
            clean, current, model=model, temperature=temperature, seed=seed,
            rag=rag, retrieved=retrieved_items, moves=moves, step=step,
            repetitions=repetitions, message=message, color=color,
            width=width, limit=agent.MAX_MOVES)
        if clear:
            print("\033[2J\033[H", end="", file=stream)
        print(screen, file=stream, flush=True)
        if not clear:
            print("", file=stream, flush=True)

    show(clean, [], 0, 0, first_items, "consultando o modelo...")

    def on_step(event):
        show(event["state"], event["moves"], event["step"],
             event["repetitions"], event["retrieved"],
             f"jogada {event['step']}: {event['moves'][-1]}")

    return agent.play_game(
        clean, temperature, seed=seed, rag=rag,
        examples=example_list if rag else None, ask=ask,
        case_index=case_index, difficulty=difficulty, on_step=on_step)


def state_for_difficulty(difficulty, seed):
    """Escolhe um cubo reproduzível com a distância mínima pedida (1 a 3)."""
    distances = cube.bfs_distances(3)
    pool = sorted(state for state, value in distances.items()
                  if value == int(difficulty))
    return random.Random(seed).choice(pool)


def parse_temperature(text):
    try:
        value = float(str(text).strip().replace(",", "."))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "temperatura deve ser um número entre 0 e 1") from error
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(
            "temperatura deve ficar entre 0 e 1")
    return value


def parse_seed(text):
    try:
        value = int(str(text).strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("semente deve ser um inteiro") from error
    if value < 0:
        raise argparse.ArgumentTypeError("semente não pode ser negativa")
    return value


class _PortugueseHelpFormatter(argparse.HelpFormatter):
    def _format_usage(self, usage, actions, groups, prefix):
        if prefix is None:
            prefix = "uso: "
        return super()._format_usage(usage, actions, groups, prefix)


class _PortugueseParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: erro: {message}\n")


def build_parser():
    parser = _PortugueseParser(
        prog="cuboeval",
        usage="cuboeval [opções]",
        description="CUBO 2×2 · você escolhe, o Qwen joga. "
                    "Sem argumentos abre o menu interativo.",
        formatter_class=_PortugueseHelpFormatter,
        add_help=False)
    parser._optionals.title = "opções"
    parser.add_argument("-h", "--help", action="help",
                        help="mostra esta ajuda e sai")
    parser.add_argument("--difficulty", type=int, choices=(1, 2, 3), default=2,
                        help="distância mínima do cubo, de 1 a 3 (padrão: 2)")
    parser.add_argument("--rag", choices=("on", "off"), default="on",
                        help="exemplos recuperados ligados ou desligados (padrão: on)")
    parser.add_argument("--temperature", type=parse_temperature, default=0.5,
                        help="temperatura de 0 a 1; aceita 0,5 ou 0.5 (padrão: 0.5)")
    parser.add_argument("--seed", type=parse_seed, default=42,
                        help="semente base (padrão: 42)")
    parser.add_argument("--attempts", type=int, choices=tuple(range(1, 6)), default=1,
                        help="tentativas de 1 a 5 (padrão: 1)")
    parser.add_argument("--benchmark", action="store_true",
                        help="roda as 120 partidas pareadas do benchmark")
    parser.add_argument("--resume", action="store_true",
                        help="retoma o benchmark interrompido no arquivo --output")
    parser.add_argument("--output", default="results.jsonl",
                        help="saída JSONL local do benchmark (padrão: results.jsonl)")
    return parser


def execute_direct(args, ask=None, stream=None):
    """Executa a partida direta com os argumentos já validados."""
    stream = stream if stream is not None else sys.stdout
    rag = args.rag == "on"
    examples = agent.load_examples() if rag else None
    initial = state_for_difficulty(args.difficulty, args.seed)
    games = []
    for attempt in range(args.attempts):
        if args.attempts > 1:
            print(f"tentativa {attempt + 1}/{args.attempts}", file=stream)
        game = run_game_screen(
            initial, args.temperature, seed=args.seed, rag=rag,
            examples=examples, ask=ask, case_index=attempt,
            difficulty=args.difficulty, model=agent.MODEL, stream=stream)
        games.append(game)
    return games


class MenuCancelled(Exception):
    pass


def _read_answer(input_func, prompt):
    try:
        return input_func(prompt)
    except (EOFError, KeyboardInterrupt) as error:
        raise MenuCancelled() from error


def _parse_menu_choice(text):
    choice = text.strip().lower()
    if choice in ("", "1", "partida", "p"):
        return "1"
    if choice in ("2", "benchmark", "b"):
        return "2"
    if choice in ("3", "sair", "s", "q"):
        return "3"
    raise ValueError(choice)


def _parse_difficulty(text):
    value = int(text)
    if value not in (1, 2, 3):
        raise ValueError(text)
    return value


def _parse_rag(text):
    clean = text.strip().lower()
    if clean in ("on", "ligado", "sim", "s", "1"):
        return "on"
    if clean in ("off", "desligado", "nao", "não", "n", "0"):
        return "off"
    raise ValueError(text)


def _parse_attempts(text):
    value = int(text)
    if not 1 <= value <= 5:
        raise ValueError(text)
    return value


def _parse_yes(text):
    clean = text.strip().lower()
    if clean in ("s", "sim", "y", "yes", "1"):
        return True
    if clean in ("n", "nao", "não", "no", "0"):
        return False
    raise ValueError(text)


def prompt_valid(input_func, stream, prompt, default, parser, error_message):
    while True:
        raw = _read_answer(input_func, prompt)
        text = default if raw is None or str(raw).strip() == "" else str(raw)
        try:
            return parser(text)
        except (ValueError, argparse.ArgumentTypeError):
            print(error_message, file=stream)


def resume_command(seed, output):
    command = f"cuboeval --benchmark --seed {seed} --resume"
    if str(output) != "results.jsonl":
        command += f" --output {output}"
    return command


def render_benchmark_table(records):
    """Tabela final: por condição, efeito do RAG e acertos por distância."""
    summary = summarize(records)
    lines = [
        "tabela do benchmark (piloto: 20 casos por condição)",
        f"{'RAG':<4} {'Temp':>4}  {'Resolvidos':>16}  {'Repetição':>9}  "
        f"{'Inválidas':>9}  {'Giros':>5}  {'Extras':>6}",
    ]
    for row in summary["conditions"]:
        total = row["total"]
        if total:
            solved = (f"{row['solved']}/{total} "
                      f"({fmt_percent(row['solved'], total)})")
            repeated = f"{row['repeated_games']}/{total}"
            invalid = str(row["invalid"])
        else:
            solved = repeated = invalid = DASH
        lines.append(
            f"{'on' if row['rag'] else 'off':<4} {row['temperature']:>4.1f}  "
            f"{solved:>16}  {repeated:>9}  {invalid:>9}  "
            f"{fmt_number(row['mean_moves']):>5}  {fmt_number(row['mean_extra']):>6}")
    lines.append("")
    lines.append("efeito do RAG na solução (on menos off, em pontos percentuais):")
    for item in summary["comparisons"]:
        lines.append(f"  T={item['temperature']:.1f}: {fmt_delta(item['delta_pp'])}")
    lines.append("")
    lines.append("acertos por distância inicial (resolvidos/total):")
    for row in summary["conditions"]:
        parts = []
        for distance in (1, 2, 3):
            stats = row["by_difficulty"][distance]
            parts.append(f"{distance}: {fmt_fraction(stats['solved'], stats['total'])}")
        label = f"{'on' if row['rag'] else 'off'} T={row['temperature']:.1f}"
        lines.append(f"  {label:<10} " + "  ".join(parts))
    return "\n".join(lines)


def execute_benchmark(seed=agent.BENCHMARK_SEED, resume=False,
                      output="results.jsonl", ask=None, stream=None, info=None):
    """Roda o lote com progresso compacto, tabela final e retomada."""
    stream = stream if stream is not None else sys.stdout

    def progress(done, total, record):
        if _is_tty(stream):
            print(f"\r{done}/{total} partidas", end="", file=stream, flush=True)
        elif done % 20 == 0 or done == total:
            print(f"{done}/{total} partidas", file=stream, flush=True)

    interrupted = False
    try:
        result = agent.run_benchmark(output, seed=seed, resume=resume,
                                     progress=progress, ask=ask, info=info)
        records = result["records"]
        done = result["done"]
        total = result["total"]
        error = result["error"]
        output_path = result["output"]
    except KeyboardInterrupt:
        interrupted = True
        records = agent.load_records(output)
        done = len(records)
        total = len(agent.CONDITIONS) * len(agent.benchmark_cases(seed=seed))
        error = None
        output_path = str(output)
    if _is_tty(stream):
        print("", file=stream)
    print(render_benchmark_table(records), file=stream)
    print("", file=stream)
    print(f"concluídas: {done}/{total}  ·  arquivo: {output_path}  ·  "
          f"registros: {len(records)}", file=stream)
    if error is not None:
        print(f"falha do serviço: {error}", file=stream)
    if interrupted:
        print(f"execução interrompida: {done}/{total} partidas registradas.",
              file=stream)
    if error is not None or interrupted:
        print("retome com: " + resume_command(seed, output), file=stream)
    elif done < total:
        print(f"execução parcial: {done}/{total} partidas registradas.",
              file=stream)
        print("retome com: " + resume_command(seed, output), file=stream)
    else:
        print(f"benchmark completo: {done}/{total} partidas.", file=stream)
    return {"records": records, "done": done, "total": total, "error": error,
            "output": output_path, "interrupted": interrupted}


def menu_partida(input_func, ask, stream):
    print("", file=stream)
    print("Partida", file=stream)
    difficulty = prompt_valid(
        input_func, stream, "dificuldade (1-3) [2]: ", "2",
        _parse_difficulty, "dificuldade inválida; use 1, 2 ou 3.")
    rag = prompt_valid(
        input_func, stream, "RAG (on/off) [on]: ", "on",
        _parse_rag, "RAG inválido; use on ou off.")
    temperature = prompt_valid(
        input_func, stream, "temperatura (0 a 1) [0.5]: ", "0.5",
        parse_temperature, "temperatura inválida; use um número entre 0 e 1.")
    seed = prompt_valid(
        input_func, stream, "semente [42]: ", "42",
        parse_seed, "semente inválida; use um inteiro maior ou igual a 0.")
    attempts = prompt_valid(
        input_func, stream, "tentativas (1-5) [1]: ", "1",
        _parse_attempts, "tentativas inválidas; use um inteiro de 1 a 5.")
    args = argparse.Namespace(
        difficulty=difficulty, rag=rag, temperature=temperature, seed=seed,
        attempts=attempts, benchmark=False, resume=False,
        output="results.jsonl")
    execute_direct(args, ask=ask, stream=stream)


def menu_benchmark(input_func, ask, stream):
    print("", file=stream)
    print("Benchmark", file=stream)
    seed = prompt_valid(
        input_func, stream, "semente [42]: ", "42",
        parse_seed, "semente inválida; use um inteiro maior ou igual a 0.")
    raw_output = _read_answer(input_func, "arquivo de saída [results.jsonl]: ")
    output = str(raw_output).strip() or "results.jsonl"
    resume = False
    if Path(output).exists():
        resume = prompt_valid(
            input_func, stream, "arquivo existe; retomar? (s/n) [s]: ", "s",
            _parse_yes, "responda s ou n.")
    try:
        execute_benchmark(seed=seed, resume=resume, output=output,
                          ask=ask, stream=stream)
    except ValueError as error:
        print(f"não deu para usar {output}: {error}", file=stream)


def run_menu(input_func=None, ask=None, stream=None):
    input_func = input_func if input_func is not None else input
    stream = stream if stream is not None else sys.stdout
    print("CUBO 2×2 · você escolhe, o Qwen joga", file=stream)
    try:
        while True:
            print("", file=stream)
            print("1 — Partida", file=stream)
            print("2 — Benchmark", file=stream)
            print("3 — Sair", file=stream)
            choice = prompt_valid(
                input_func, stream, "escolha [1]: ", "1",
                _parse_menu_choice, "opção inválida; digite 1, 2 ou 3.")
            if choice == "3":
                print("até mais!", file=stream)
                return 0
            if choice == "1":
                menu_partida(input_func, ask, stream)
            else:
                menu_benchmark(input_func, ask, stream)
    except MenuCancelled:
        print("\ncancelado.", file=stream)
        return 0
    except agent.OllamaError as exc:
        print(f"\nfalha do serviço: {exc}", file=stream)
        return 2
    except KeyboardInterrupt:
        print("\ncancelado.", file=stream)
        return 0


def main(argv=None):
    parser = build_parser()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_args)
    if args.resume and not args.benchmark:
        parser.error("--resume só pode ser usado com --benchmark")
    if not raw_args:
        return run_menu()
    if args.benchmark:
        try:
            result = execute_benchmark(seed=args.seed, resume=args.resume,
                                       output=args.output)
        except agent.OllamaError as exc:
            print(f"falha do serviço: {exc}", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"não deu para rodar o benchmark: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\ninterrompido.", file=sys.stderr)
            return 130
        if result.get("interrupted"):
            return 130
        if result["error"] is not None:
            return 2
        return 0 if result["done"] == result["total"] else 1
    try:
        execute_direct(args)
    except agent.OllamaError as exc:
        print(f"falha do serviço: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrompido.", file=sys.stderr)
        return 130
    return 0


def _face(clean, face):
    start = cube.FACES.index(face) * 4
    return clean[start:start + 4]


def _face_row(clean, face, row, token):
    chunk = _face(clean, face)
    return token(chunk[row * 2]) + token(chunk[row * 2 + 1])


def render_cube(state, token=None):
    """Desenha as seis faces em cruz; cada face tem 2 linhas de 2 adesivos."""
    clean = cube.validate_state(state)
    if token is None:
        token = lambda color: color + " "
    top = [" " * 6 + "U"]
    for row in range(2):
        top.append(" " * CELL_WIDTH + _face_row(clean, "U", row, token))
    labels = " L    F    R    B"
    middle = []
    for row in range(2):
        cells = [_face_row(clean, face, row, token) for face in "LFRB"]
        middle.append(" ".join(cells))
    bottom = [" " * 6 + "D"]
    for row in range(2):
        bottom.append(" " * CELL_WIDTH + _face_row(clean, "D", row, token))
    lines = top + [labels] + middle + bottom
    if token("W") == "W ":
        lines = [line.rstrip(" ") for line in lines]
    return "\n".join(lines)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def fmt_percent(solved, total):
    if not total:
        return DASH
    return f"{100.0 * solved / total:.1f}%"


def fmt_fraction(value, total):
    if not total:
        return DASH
    return f"{value}/{total}"


def fmt_number(value, digits=1):
    if value is None:
        return DASH
    return f"{value:.{digits}f}"


def fmt_delta(value):
    if value is None:
        return DASH
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.1f} p.p."


def difficulty_stats(records):
    """Acertos por distância inicial (1, 2 ou 3 giros)."""
    result = {}
    for distance in (1, 2, 3):
        subset = [record for record in records
                  if int(record["difficulty"]) == distance]
        result[distance] = {
            "total": len(subset),
            "solved": sum(1 for record in subset
                          if record["status"] == "solved"),
        }
    return result


def condition_stats(records):
    """Resumo de uma condição: solução, repetição, inválidas e médias."""
    total = len(records)
    solved = [record for record in records if record["status"] == "solved"]
    repeated_games = sum(1 for record in records
                         if int(record.get("repetitions", 0)) > 0)
    invalid = sum(1 for record in records
                  if record["status"] == "invalid_response")
    return {
        "total": total,
        "solved": len(solved),
        "solved_pct": (100.0 * len(solved) / total) if total else None,
        "repeated_games": repeated_games,
        "repeated_pct": (100.0 * repeated_games / total) if total else None,
        "invalid": invalid,
        "mean_moves": mean(record["total_moves"] for record in solved),
        "mean_extra": mean(record["total_moves"] - record["difficulty"]
                           for record in solved),
        "by_difficulty": difficulty_stats(records),
    }


def rag_comparison(rows):
    """Diferença de solução com RAG menos sem RAG, em pontos percentuais."""
    by_key = {(row["rag"], round(row["temperature"], 6)): row for row in rows}
    comparisons = []
    for temperature in agent.TEMPERATURES:
        key_temperature = round(float(temperature), 6)
        without = by_key.get((False, key_temperature))
        with_rag = by_key.get((True, key_temperature))
        without_pct = without["solved_pct"] if without else None
        with_pct = with_rag["solved_pct"] if with_rag else None
        delta = (with_pct - without_pct
                 if without_pct is not None and with_pct is not None else None)
        comparisons.append({
            "temperature": float(temperature),
            "without_pct": without_pct,
            "with_pct": with_pct,
            "delta_pp": delta,
        })
    return comparisons


def summarize(records):
    """Estatísticas das seis condições pareadas, na ordem de agent.CONDITIONS."""
    groups = {}
    for record in records:
        key = (bool(record["rag"]), round(float(record["temperature"]), 6))
        groups.setdefault(key, []).append(record)
    rows = []
    for rag, temperature in agent.CONDITIONS:
        key = (rag, round(float(temperature), 6))
        stats = condition_stats(groups.get(key, []))
        rows.append({"rag": rag, "temperature": float(temperature), **stats})
    return {
        "total": len(records),
        "conditions": rows,
        "comparisons": rag_comparison(rows),
        "by_difficulty": difficulty_stats(records),
    }


if __name__ == "__main__":
    raise SystemExit(main())

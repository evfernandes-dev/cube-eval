"""Menu, desenho do cubo, argumentos, avaliação e saída."""

import os
import re
import shutil
import sys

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


def draw_pair(initial, current, color=None, stream=None, env=None, width=None):
    if color is None:
        color = use_color(stream, env)
    if color:
        _enable_windows_ansi()
    return render_pair(initial, current, color=color, width=width)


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

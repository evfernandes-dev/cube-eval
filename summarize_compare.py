"""Resume um JSONL da comparação Flash × Fast e imprime o placar."""

import argparse
import json
from pathlib import Path

import cubogui

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "results" / "compare_flash_fast_t05_s42.jsonl"
STRATEGIES = (cubogui.COMPARE_LEFT_DEFAULT, cubogui.COMPARE_RIGHT_DEFAULT)


def load_games(path):
    """Lê as partidas do JSONL e valida cada objeto."""
    games = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"linha {number} inválida: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"linha {number} não é um objeto JSON")
            games.append(record)
    return games


def group_games(games):
    """Separa as partidas por estratégia."""
    grouped = {key: [] for key in STRATEGIES}
    for game in games:
        key = game.get("strategy")
        if key in grouped:
            grouped[key].append(game)
    return grouped


def stats_for(games):
    """Conta resolvidos, repetições, inválidos, jogadas e dificuldade."""
    solved = [game for game in games if game.get("status") == "solved"]
    solved_moves = [int(game.get("total_moves") or 0) for game in solved]
    total_moves = sum(int(game.get("total_moves") or 0) for game in games)
    mean_moves = (sum(solved_moves) / len(solved_moves)
                  if solved_moves else 0.0)
    by_difficulty = {distance: {"total": 0, "solved": 0}
                     for distance in (1, 2, 3)}
    for game in games:
        try:
            distance = int(game.get("difficulty"))
        except (TypeError, ValueError):
            continue
        if distance not in by_difficulty:
            continue
        by_difficulty[distance]["total"] += 1
        if game.get("status") == "solved":
            by_difficulty[distance]["solved"] += 1
    return {
        "games": len(games),
        "solved": len(solved),
        "repetitions": sum(int(game.get("repetitions") or 0)
                           for game in games),
        "invalid": sum(1 for game in games
                       if game.get("status") == "invalid_response"),
        "total_moves": total_moves,
        "mean_moves": mean_moves,
        "by_difficulty": by_difficulty,
    }


def summarize(games):
    """Monta o placar das duas estratégias."""
    grouped = group_games(games)
    return {"strategies": {key: stats_for(grouped[key]) for key in STRATEGIES}}


def _fmt_rate(solved, games):
    pct = 100.0 * solved / games if games else 0.0
    return f"{solved}/{games} ({pct:.1f}%)"


def _fmt_mean(value):
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def format_summary(summary):
    """Formata o placar em texto."""
    stats_by_key = summary["strategies"]
    lines = [
        "Estratégia  Resolvidos  Repetições  Inválidos  Média jogadas",
    ]
    for key in STRATEGIES:
        stats = stats_by_key[key]
        mean = _fmt_mean(stats["mean_moves"]) if stats["solved"] else "—"
        lines.append(
            f"{key}  {_fmt_rate(stats['solved'], stats['games'])}  "
            f"{stats['repetitions']}  {stats['invalid']}  {mean}")
    lines.append("Acerto por dificuldade (resolvidos/total):")
    for key in STRATEGIES:
        stats = stats_by_key[key]
        pieces = []
        for distance in (1, 2, 3):
            item = stats["by_difficulty"][distance]
            pieces.append(f"{distance}: {item['solved']}/{item['total']}")
        lines.append(f"  {key}: " + " · ".join(pieces))
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Resume os resultados da comparação Flash × Fast.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT),
                        help="JSONL da comparação (padrão: %(default)s)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        games = load_games(args.input)
    except (OSError, ValueError) as error:
        print(f"não consegui ler {args.input}: {error}")
        return 2
    print(format_summary(summarize(games)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

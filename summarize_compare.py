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
    """Conta resolvidos, repetições e respostas inválidas."""
    solved = sum(1 for game in games if game.get("status") == "solved")
    return {
        "games": len(games),
        "solved": solved,
        "repetitions": sum(int(game.get("repetitions") or 0)
                           for game in games),
        "invalid": sum(1 for game in games
                       if game.get("status") == "invalid_response"),
    }


def summarize(games):
    """Monta o placar das duas estratégias."""
    grouped = group_games(games)
    return {"strategies": {key: stats_for(grouped[key]) for key in STRATEGIES}}


def _fmt_rate(solved, games):
    pct = 100.0 * solved / games if games else 0.0
    return f"{solved}/{games} ({pct:.1f}%)"


def format_summary(summary):
    """Formata o placar em texto."""
    lines = ["Estratégia  Resolvidos  Repetições  Inválidos"]
    for key in STRATEGIES:
        stats = summary["strategies"][key]
        lines.append(
            f"{key}  {_fmt_rate(stats['solved'], stats['games'])}  "
            f"{stats['repetitions']}  {stats['invalid']}")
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

"""Testes do summarize_compare usando um JSONL falso, sem Ollama."""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import agent
import cube
import summarize_compare


def fake_example(number, move):
    return agent.Example(number, cube.SOLVED, move,
                         cube.apply_move(cube.SOLVED, move))


def fake_game(strategy, status="move_limit", difficulty=1, total_moves=8,
              repetitions=0, history=()):
    return {
        "case_id": "case-01",
        "strategy": strategy,
        "difficulty": difficulty,
        "status": status,
        "total_moves": total_moves,
        "repetitions": repetitions,
        "history": list(history),
    }


def write_jsonl(path, games):
    with Path(path).open("w", encoding="utf-8") as handle:
        for game in games:
            handle.write(json.dumps(game) + "\n")


class LoadGamesTests(unittest.TestCase):
    def test_load_games_reads_jsonl_and_ignores_blank_lines(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fake.jsonl"
            write_jsonl(path, [fake_game("flash"), fake_game("fast")])
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
            games = summarize_compare.load_games(path)
            self.assertEqual(len(games), 2)
            self.assertEqual([game["strategy"] for game in games],
                             ["flash", "fast"])

    def test_load_games_rejects_invalid_line(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "broken.jsonl"
            path.write_text("{nao e json}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                summarize_compare.load_games(path)


class SummarizeTests(unittest.TestCase):
    EXAMPLES = (fake_example(1, "U"), fake_example(2, "R"))

    def test_counts_solved_repetitions_invalid_and_by_difficulty(self):
        flash_games = [
            fake_game("flash", "solved", 1, 3, 0),
            fake_game("flash", "solved", 2, 5, 1),
            fake_game("flash", "invalid_response", 2, 0, 0),
            fake_game("flash", "move_limit", 3, 8, 2),
        ]
        fast_games = [
            fake_game("fast", "solved", 1, 2, 0),
            fake_game("fast", "move_limit", 3, 8, 0),
        ]
        summary = summarize_compare.summarize(flash_games + fast_games,
                                              self.EXAMPLES)
        flash = summary["strategies"]["flash"]
        fast = summary["strategies"]["fast"]
        self.assertEqual(flash["games"], 4)
        self.assertEqual(flash["solved"], 2)
        self.assertEqual(flash["repetitions"], 3)
        self.assertEqual(flash["invalid"], 1)
        self.assertEqual(flash["mean_moves"], 4.0)
        self.assertEqual(flash["total_moves"], 16)
        self.assertEqual(flash["by_difficulty"], {
            1: {"total": 1, "solved": 1},
            2: {"total": 2, "solved": 1},
            3: {"total": 1, "solved": 0},
        })
        self.assertEqual(fast["games"], 2)
        self.assertEqual(fast["solved"], 1)
        self.assertEqual(fast["repetitions"], 0)
        self.assertEqual(fast["invalid"], 0)
        self.assertEqual(fast["mean_moves"], 2.0)

    def test_copy_rate_uses_first_retrieved_example(self):
        history = [
            {"move": "U", "retrieved": [{"number": 1}, {"number": 2}]},
            {"move": "U", "retrieved": [{"number": 2}]},
            {"move": None, "retrieved": [{"number": 1}]},
            {"move": "R", "retrieved": []},
        ]
        games = [fake_game("flash", "solved", 1, 4, 0, history)]
        summary = summarize_compare.summarize(games, self.EXAMPLES)
        flash = summary["strategies"]["flash"]
        self.assertEqual(flash["copy_copies"], 1)
        self.assertEqual(flash["copy_opportunities"], 2)
        self.assertAlmostEqual(flash["copy_rate"], 0.5)
        text = summarize_compare.format_summary(summary)
        self.assertIn("1/2 (50.0%)", text)

    def test_winner_follows_the_comparar_tab_criteria(self):
        def pair(flash_games, fast_games):
            return summarize_compare.summarize(flash_games + fast_games,
                                               self.EXAMPLES)["winner"]

        self.assertEqual(pair(
            [fake_game("flash", "solved", 1, 2, 5),
             fake_game("flash", "solved", 2, 3, 0)],
            [fake_game("fast", "solved", 1, 1, 0)]), "flash")
        self.assertEqual(pair(
            [fake_game("flash", "solved", 1, 4, 0)],
            [fake_game("fast", "solved", 1, 3, 0)]), "fast")
        self.assertEqual(pair(
            [fake_game("flash", "solved", 1, 2, 0),
             fake_game("flash", "move_limit", 2, 8, 1)],
            [fake_game("fast", "solved", 1, 3, 0),
             fake_game("fast", "move_limit", 2, 8, 1)]), "flash")
        self.assertEqual(pair(
            [fake_game("flash", "solved", 1, 2, 0),
             fake_game("flash", "move_limit", 2, 8, 1)],
            [fake_game("fast", "solved", 1, 2, 0),
             fake_game("fast", "move_limit", 2, 8, 1)]), "tie")

    def test_main_reads_fake_jsonl_and_prints_scoreboard(self):
        games = [
            fake_game("flash", "solved", 1, 2, 0, [
                {"move": "U", "retrieved": [{"number": 1}]},
            ]),
            fake_game("fast", "move_limit", 2, 8, 1),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fake.jsonl"
            write_jsonl(path, games)
            output = io.StringIO()
            with mock.patch.object(summarize_compare.agent, "load_examples",
                                   return_value=self.EXAMPLES):
                with redirect_stdout(output):
                    code = summarize_compare.main(["--input", str(path)])
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("flash", text)
        self.assertIn("1/1 (100.0%)", text)
        self.assertIn("Vencedor: flash", text)
        self.assertIn("Taxa de cópia", text)



class SemTkinterTests(unittest.TestCase):
    """O resumo roda onde nao existe ambiente grafico."""

    # sys.modules[nome] = None faz o import seguinte levantar ImportError.
    CODE = "import sys; sys.modules['tkinter'] = None; import summarize_compare"

    def test_importa_sem_tkinter(self):
        result = subprocess.run(
            [sys.executable, "-c", self.CODE],
            cwd=str(Path(summarize_compare.__file__).resolve().parent),
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

if __name__ == "__main__":
    unittest.main()

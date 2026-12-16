import time
import types
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import agent
import cube
import cuboeval

try:
    import tkinter as tk
except Exception:  # pragma: no cover - ambiente sem tkinter
    tk = None

if tk is not None:
    import cubogui
else:  # pragma: no cover
    cubogui = None


def require_display(test_case):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        test_case.skipTest(f"sem interface gráfica disponível: {exc}")
    return root


@unittest.skipIf(tk is None, "tkinter indisponível")
class CubeGeometryTests(unittest.TestCase):
    def test_face_grid_maps_state_slices(self):
        grid = cubogui.face_grid(cube.SOLVED)
        self.assertEqual(grid["U"], ["WW", "WW"])
        self.assertEqual(grid["R"], ["RR", "RR"])
        self.assertEqual(grid["B"], ["BB", "BB"])

    def test_face_grid_follows_u_move(self):
        state = cube.apply_move(cube.SOLVED, "U")
        grid = cubogui.face_grid(state)
        self.assertEqual(grid["U"], ["WW", "WW"])
        self.assertEqual(grid["F"], ["RR", "GG"])
        self.assertEqual(grid["R"], ["BB", "RR"])
        self.assertEqual(grid["L"], ["GG", "OO"])
        self.assertEqual(grid["B"], ["OO", "BB"])
        self.assertEqual(grid["D"], ["YY", "YY"])

    def test_solved_cube_projection_shows_three_faces(self):
        polygons = cubogui.cube_polygons(
            cube.SOLVED, cubogui.DEFAULT_YAW, cubogui.DEFAULT_PITCH, 480, 400)
        colors = Counter(color for color, _points in polygons)
        self.assertEqual(len(polygons), 15)
        self.assertEqual(colors[cubogui.TILE], 3)
        self.assertEqual(colors[cubogui.STICKER_COLORS["W"]], 4)
        self.assertEqual(colors[cubogui.STICKER_COLORS["G"]], 4)
        self.assertEqual(colors[cubogui.STICKER_COLORS["R"]], 4)

    def test_projection_after_u_move_moves_stickers_between_faces(self):
        state = cube.apply_move(cube.SOLVED, "U")
        polygons = cubogui.cube_polygons(
            state, cubogui.DEFAULT_YAW, cubogui.DEFAULT_PITCH, 480, 400)
        colors = Counter(color for color, _points in polygons)
        self.assertEqual(colors[cubogui.STICKER_COLORS["W"]], 4)
        self.assertEqual(colors[cubogui.STICKER_COLORS["R"]], 4)
        self.assertEqual(colors[cubogui.STICKER_COLORS["B"]], 2)
        self.assertEqual(colors[cubogui.STICKER_COLORS["G"]], 2)
        self.assertEqual(colors[cubogui.STICKER_COLORS["Y"]], 0)

    def test_each_yaw_shows_only_its_front_face_when_pitch_is_zero(self):
        expected = {"F": "G", "R": "R", "B": "B", "L": "O"}
        yaws = {"F": 0.0, "R": -1.5707963267948966,
                "B": 3.141592653589793, "L": 1.5707963267948966}
        for face, yaw in yaws.items():
            polygons = cubogui.cube_polygons(cube.SOLVED, yaw, 0.0, 480, 400)
            stickers = Counter(
                color for color, _points in polygons if color != cubogui.TILE)
            self.assertEqual(len(stickers), 1, face)
            self.assertEqual(
                stickers[cubogui.STICKER_COLORS[expected[face]]], 4, face)

    def test_chamfer_cuts_corners_but_keeps_edges(self):
        square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        result = cubogui._chamfer(square)
        self.assertEqual(len(result), 8)
        for corner in square:
            self.assertNotIn(corner, result)
        self.assertAlmostEqual(result[0][1], 1.0)
        self.assertAlmostEqual(result[1][0], 1.0)
        self.assertAlmostEqual(result[2][0], 9.0)
        self.assertTrue(all(0.0 <= x <= 10.0 and 0.0 <= y <= 10.0
                            for x, y in result))


@unittest.skipIf(tk is None, "tkinter indisponível")
class CubeAppTests(unittest.TestCase):
    def setUp(self):
        self.root = require_display(self)
        self.root.withdraw()
        self.addCleanup(self._destroy)

    def _destroy(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def make_app(self, ask=None, info=None):
        app = cubogui.CubeApp(self.root, ask=ask, info=info)
        self.root.update_idletasks()
        return app

    def pump(self, app, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.root.update()
            if app.busy is None and app._messages.empty():
                self.root.update()
                if app.busy is None:
                    return
            time.sleep(0.01)
        self.fail("a interface não terminou a tarefa em segundo plano")

    def configure_fake_game(self, app, difficulty=1, seed="42", rag="off"):
        app.difficulty.set(difficulty)
        app.rag.set(rag)
        app.temperature.set("0.5")
        app.seed.set(seed)
        app.attempts.set("1")
        self.root.update()

    def test_default_preview_matches_state_for_difficulty(self):
        app = self.make_app()
        expected = cuboeval.state_for_difficulty(2, 42)
        self.assertEqual(app.initial_state, expected)
        self.assertEqual(app.current_state, expected)
        self.assertEqual(len(app.viewer.canvas.find_all()), 16)
        self.assertEqual(app.viewer.state, expected)
        self.assertEqual(app.viewer.caption, "INICIAL")
        self.assertEqual(app.status_title.cget("text"), "Pronto para jogar")
        self.assertEqual(app.difficulty_seg.get(), 2)
        self.assertEqual(app.rag_seg.get(), "2")
        self.assertEqual(
            sorted(app.rag_seg._buttons.keys()),
            ["1", "2", "3", "all", "off"])
        self.assertFalse(hasattr(app.viewer, "left_canvas"))
        self.assertFalse(hasattr(app.viewer, "right_canvas"))

    def test_changing_seed_and_difficulty_updates_preview(self):
        app = self.make_app()
        app.seed.set("7")
        expected = cuboeval.state_for_difficulty(2, 7)
        self.assertEqual(app.initial_state, expected)
        self.assertEqual(app.current_state, expected)
        app.difficulty.set(1)
        expected_one = cuboeval.state_for_difficulty(1, 7)
        self.assertEqual(app.initial_state, expected_one)
        app.rag.set("off")
        self.assertIn("exemplos recuperados: —", app.retrieved_label.cget("text"))

    def test_sort_cube_changes_seed_and_keeps_preview_consistent(self):
        app = self.make_app()
        app._sort_cube()
        seed = cuboeval.parse_seed(app.seed.get())
        expected = cuboeval.state_for_difficulty(2, seed)
        self.assertEqual(app.initial_state, expected)

    def test_drag_rotates_cube_and_double_click_resets(self):
        app = self.make_app()
        viewer = app.viewer
        start_yaw, start_pitch = viewer.yaw, viewer.pitch
        press = types.SimpleNamespace(x=200, y=200)
        move = types.SimpleNamespace(x=260, y=215)
        release = types.SimpleNamespace(x=260, y=215)
        viewer._press(press)
        viewer._drag(move)
        self.assertAlmostEqual(viewer.yaw, start_yaw + 60 * 0.012)
        self.assertAlmostEqual(viewer.pitch, start_pitch + 15 * 0.012)
        viewer._release(release)
        viewer._cancel_spin()
        self.assertEqual(len(viewer.canvas.find_all()), 16)
        viewer.reset_view()
        self.assertEqual(viewer.yaw, cubogui.DEFAULT_YAW)
        self.assertEqual(viewer.pitch, cubogui.DEFAULT_PITCH)
        self.assertEqual(viewer.zoom, 1.0)

    def test_wheel_zoom_is_clamped(self):
        app = self.make_app()
        viewer = app.viewer
        for _ in range(40):
            viewer._wheel(120)
        self.assertLessEqual(viewer.zoom, 1.6)
        for _ in range(80):
            viewer._wheel(-120)
        self.assertGreaterEqual(viewer.zoom, 0.65)

    def test_rag_modes_change_number_of_retrieved_examples(self):
        app = self.make_app()
        examples = agent.load_examples()
        state = cuboeval.state_for_difficulty(2, 42)
        for mode, k in (("1", 1), ("2", 2), ("3", 3),
                        ("all", len(examples))):
            app.rag.set(mode)
            expected = cuboeval.format_examples([
                {"number": example.number, "score": int(score)}
                for example, score in agent.retrieve(state, examples, k=k)])
            self.assertEqual(app.retrieved_label.cget("text"),
                             "exemplos recuperados: " + expected, mode)
        app.rag.set("off")
        self.assertEqual(app.retrieved_label.cget("text"),
                         "exemplos recuperados: —")
        self.assertEqual(app._preview_retrieval(), cuboeval.DASH)

    def test_rag_mode_controls_examples_sent_to_model(self):
        initial = cuboeval.state_for_difficulty(1, 42)
        move = next(m for m in cube.MOVES
                    if cube.apply_move(initial, m) == cube.SOLVED)
        ask = mock.Mock(return_value=move)
        app = self.make_app(ask=ask)
        self.configure_fake_game(app, rag="3")
        app.start_game()
        self.pump(app)
        self.assertEqual(app.last_game["status"], "solved")
        self.assertEqual(len(app.last_game["retrievals"][0]), 3)
        prompt = ask.call_args.args[0]
        self.assertEqual(prompt.count("Example "), 3)
        self.assertNotIn("RAG", prompt.splitlines()[0])
        app2 = self.make_app(ask=mock.Mock(return_value=move))
        self.configure_fake_game(app2, rag="off")
        app2.start_game()
        self.pump(app2)
        self.assertEqual(app2.last_game["retrievals"][0], [])

    def test_all_rag_mode_uses_every_example(self):
        initial = cuboeval.state_for_difficulty(1, 42)
        move = next(m for m in cube.MOVES
                    if cube.apply_move(initial, m) == cube.SOLVED)
        ask = mock.Mock(return_value=move)
        app = self.make_app(ask=ask)
        self.configure_fake_game(app, rag="all")
        examples = agent.load_examples()
        app.start_game()
        self.pump(app)
        self.assertEqual(len(app.last_game["retrievals"][0]),
                         len(examples))
        self.assertIn(f"RAG todos ({len(examples)})",
                      app.log_text.get("1.0", "end"))

    def test_fake_game_solves_and_updates_current_cube(self):
        initial = cuboeval.state_for_difficulty(1, 42)
        move = next(m for m in cube.MOVES
                    if cube.apply_move(initial, m) == cube.SOLVED)
        ask = mock.Mock(return_value=move)
        app = self.make_app(ask=ask)
        self.configure_fake_game(app)
        app.start_game()
        self.assertEqual(app.busy, "game")
        self.pump(app)
        self.assertIsNone(app.busy)
        self.assertEqual(app.last_game["status"], "solved")
        self.assertEqual(app.last_game["moves"], [move])
        self.assertEqual(app.initial_state, initial)
        self.assertEqual(app.current_state, cube.SOLVED)
        self.assertEqual(app.viewer.state, cube.SOLVED)
        self.assertEqual(app.viewer.caption, "FINAL")
        self.assertIn("Resolvido", app.status_title.cget("text"))
        self.assertEqual(app.status_title.cget("fg"), cubogui.SUCCESS)
        log = app.log_text.get("1.0", "end")
        self.assertIn(f"1. {move}", log)
        self.assertIn("resolvido", log)
        self.assertEqual(app.play_button.cget("text"), "Jogar partida")
        self.assertTrue(app.play_button.instate(["!disabled"]))
        self.assertEqual(ask.call_count, 1)

    def test_invalid_reply_keeps_cube_and_reports_error(self):
        app = self.make_app(ask=mock.Mock(return_value="nada"))
        self.configure_fake_game(app)
        initial = app.initial_state
        app.start_game()
        self.pump(app)
        self.assertIsNone(app.busy)
        self.assertEqual(app.last_game["status"], "invalid_response")
        self.assertEqual(app.current_state, initial)
        self.assertEqual(app.viewer.state, initial)
        self.assertIn("Resposta inválida", app.status_title.cget("text"))
        self.assertEqual(app.status_title.cget("fg"), cubogui.DANGER)
        self.assertIn("resposta inválida", app.log_text.get("1.0", "end"))

    def test_service_error_is_reported_and_controls_return(self):
        ask = mock.Mock(side_effect=agent.OllamaConnectionError("ollama fora"))
        app = self.make_app(ask=ask)
        self.configure_fake_game(app)
        app.start_game()
        self.pump(app)
        self.assertIsNone(app.busy)
        self.assertEqual(app.status_title.cget("text"), "Falha do serviço")
        self.assertIn("ollama fora", app.log_text.get("1.0", "end"))
        self.assertTrue(app.play_button.instate(["!disabled"]))
        self.assertTrue(app.difficulty_seg._enabled)
        self.assertTrue(app.temp_entry.instate(["!disabled"]))

    def test_bad_options_block_start_with_message(self):
        ask = mock.Mock()
        app = self.make_app(ask=ask)
        self.configure_fake_game(app)
        app.temperature.set("abc")
        app.start_game()
        self.assertIsNone(app.busy)
        self.assertEqual(app.status_title.cget("text"), "Não deu para começar")
        self.assertIn("temperatura", app.retrieved_label.cget("text"))
        app.temperature.set("0.5")
        app.seed.set("-1")
        app.start_game()
        self.assertIn("semente", app.retrieved_label.cget("text"))
        app.seed.set("42")
        app.attempts.set("9")
        app.start_game()
        self.assertIn("tentativas", app.retrieved_label.cget("text"))
        self.assertEqual(ask.call_count, 0)

    def test_preview_traces_are_ignored_while_busy(self):
        app = self.make_app(ask=mock.Mock(return_value="U"))
        self.configure_fake_game(app)
        app.start_game()
        self.assertEqual(app.busy, "game")
        before = app.initial_state
        app.difficulty.set(3)
        self.assertEqual(app.initial_state, before)
        self.pump(app)

    def test_benchmark_summary_fills_table_and_labels(self):
        records = [
            {"rag": False, "temperature": 0.0, "status": "solved",
             "total_moves": 1, "difficulty": 1, "repetitions": 0},
            {"rag": False, "temperature": 0.0, "status": "move_limit",
             "total_moves": 8, "difficulty": 2, "repetitions": 1},
            {"rag": True, "temperature": 0.0, "status": "move_limit",
             "total_moves": 8, "difficulty": 1, "repetitions": 0},
            {"rag": True, "temperature": 0.0, "status": "move_limit",
             "total_moves": 8, "difficulty": 2, "repetitions": 1},
        ]
        app = self.make_app()
        app._show_benchmark_summary(records)
        rows = app.table.get_children()
        self.assertEqual(len(rows), 6)
        first = tuple(app.table.item(rows[0], "values"))
        self.assertEqual(first, ("desligado", "0.0", "1/2 (50.0%)", "1/2", "0",
                                 "1.0", "0.0"))
        second = tuple(app.table.item(rows[1], "values"))
        self.assertEqual(second, ("ligado", "0.0", "0/2 (0.0%)", "1/2", "0",
                                  "—", "—"))
        self.assertIn("T=0.0: -50.0 p.p.", app.rag_effect_label.cget("text"))
        self.assertIn("1: 1/1", app.distance_labels[0].cget("text"))
        self.assertIn("1: 0/1", app.distance_labels[1].cget("text"))
        empty = tuple(app.table.item(rows[2], "values"))
        self.assertEqual(empty[2], "—")

    def test_benchmark_worker_reports_progress_and_partial_run(self):
        record = {
            "case_id": "case-01", "rag": False, "temperature": 0.0,
            "status": "solved", "total_moves": 1, "difficulty": 1,
            "repetitions": 0,
        }

        def fake_run(output_path, seed=42, resume=False, progress=None, ask=None,
                     info=None):
            self.assertEqual(seed, 42)
            self.assertFalse(resume)
            if progress:
                progress(1, 120, record)
            return {"records": [record], "done": 1, "total": 120,
                    "error": None, "output": str(output_path)}

        app = self.make_app()
        with TemporaryDirectory() as folder:
            output = Path(folder) / "bench.jsonl"
            app.bench_output.set(str(output))
            app.bench_resume.set(False)
            with mock.patch("cubogui.agent.run_benchmark", side_effect=fake_run):
                app.start_benchmark()
                self.assertEqual(app.busy, "benchmark")
                self.pump(app, timeout=5.0)
            self.assertIsNone(app.busy)
            self.assertEqual(app.progress_label.cget("text"), "1/120")
            status = app.bench_status.cget("text")
            self.assertIn("execução parcial: 1/120", status)
            self.assertIn("retome com", status)
            rows = app.table.get_children()
            self.assertEqual(tuple(app.table.item(rows[0], "values"))[2],
                             "1/1 (100.0%)")


@unittest.skipIf(tk is None, "tkinter indisponível")
class CompareTabTests(unittest.TestCase):
    def setUp(self):
        self.root = require_display(self)
        self.root.withdraw()
        self.addCleanup(self._destroy)

    def _destroy(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def make_app(self, ask=None, info=None):
        app = cubogui.CubeApp(self.root, ask=ask, info=info)
        self.root.update_idletasks()
        return app

    def pump(self, app, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.root.update()
            if app.busy is None and app._messages.empty():
                self.root.update()
                if app.busy is None:
                    return
            time.sleep(0.01)
        self.fail("a interface não terminou a tarefa em segundo plano")

    def test_winner_and_tie_breaks(self):
        def stats(solved=0, repetitions=0, total_moves=0):
            return {"solved": solved, "repetitions": repetitions,
                    "total_moves": total_moves}

        self.assertEqual(
            cubogui.compare_winner(stats(2, 5, 20), stats(1, 0, 3)), "left")
        self.assertEqual(
            cubogui.compare_winner(stats(1, 0, 3), stats(2, 0, 20)), "right")
        self.assertEqual(
            cubogui.compare_winner(stats(2, 1, 12), stats(2, 3, 8)), "left")
        self.assertEqual(
            cubogui.compare_winner(stats(2, 2, 10), stats(2, 2, 11)), "left")
        self.assertEqual(
            cubogui.compare_winner(stats(2, 2, 10), stats(2, 2, 10)), "tie")

    def test_scoreboard_highlights_winner_and_shows_tie(self):
        app = self.make_app()
        left = cubogui.compare_stats([
            {"status": "solved", "total_moves": 2, "repetitions": 0,
             "difficulty": 1, "history": []},
            {"status": "solved", "total_moves": 3, "repetitions": 1,
             "difficulty": 2, "history": []},
        ], [])
        right = cubogui.compare_stats([
            {"status": "move_limit", "total_moves": 8, "repetitions": 2,
             "difficulty": 1, "history": []},
        ], [])
        winner = cubogui.compare_winner(left, right)
        self.assertEqual(winner, "left")
        app._show_compare_scoreboard({
            "left_stats": left, "right_stats": right, "winner": winner,
            "left_strategy": "flash", "right_strategy": "fast",
            "left_strategy_name": "Hybrid (Flash)",
            "right_strategy_name": "Hybrid (Fast)",
        })
        self.assertEqual(app.compare_left_panel.cget("highlightbackground"),
                         cubogui.SUCCESS)
        self.assertEqual(app.compare_right_panel.cget("highlightbackground"),
                         cubogui.BORDER)
        self.assertIn("Vencedor: esquerda",
                      app.compare_winner_label.cget("text"))
        text = app.compare_left_score_label.cget("text")
        self.assertIn("Resolvidos: 2/2", text)
        self.assertIn("Média de jogadas nos acertos: 2.5", text)
        difficulty = app.compare_left_difficulty_label.cget("text")
        self.assertIn("1: 1/1", difficulty)
        self.assertIn("2: 1/1", difficulty)
        self.assertIn("3: 0/0", difficulty)
        tie = cubogui.compare_stats([], [])
        self.assertEqual(tie["mean_moves"], 0.0)
        self.assertEqual(cubogui.compare_winner(tie, tie), "tie")
        app._show_compare_scoreboard({
            "left_stats": tie, "right_stats": tie, "winner": "tie",
            "left_strategy": "flash", "right_strategy": "fast",
        })
        self.assertEqual(app.compare_winner_label.cget("text"), "Empate")
        self.assertIn("Média de jogadas nos acertos: 0",
                      app.compare_left_score_label.cget("text"))
        self.assertEqual(app.compare_left_panel.cget("highlightbackground"),
                         cubogui.BORDER)
        self.assertEqual(app.compare_right_panel.cget("highlightbackground"),
                         cubogui.BORDER)

    def test_same_seed_on_both_sides(self):
        initial = cuboeval.state_for_difficulty(1, 42)
        solve = next(move for move in cube.MOVES
                     if cube.apply_move(initial, move) == cube.SOLVED)
        calls = []

        def fake_ask(prompt, **kwargs):
            calls.append((prompt, kwargs))
            return solve

        app = self.make_app(ask=fake_ask)
        app.compare_difficulty.set("1")
        app.compare_temperature.set("0.5")
        app.compare_seed.set("42")
        self.root.update()
        app.start_compare()
        self.assertEqual(app.busy, "compare")
        self.pump(app)
        self.assertIsNone(app.busy)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1]["seed"], 43)
        self.assertEqual(calls[1][1]["seed"], 43)
        self.assertEqual(calls[0][1]["temperature"], 0.5)
        self.assertEqual(calls[1][1]["temperature"], 0.5)
        result = app.last_compare
        left = result["left_games"][0]
        right = result["right_games"][0]
        self.assertEqual(left["initial_state"], initial)
        self.assertEqual(right["initial_state"], initial)
        self.assertEqual(left["seeds"], [43])
        self.assertEqual(right["seeds"], [43])
        self.assertEqual(left["status"], "solved")
        self.assertEqual(right["status"], "solved")
        self.assertEqual(result["left_strategy"], "flash")
        self.assertEqual(result["right_strategy"], "fast")
        self.assertEqual(result["winner"], "tie")

    def test_steps_alternate_between_sides(self):
        replies = iter(["U", "R", "U'", "R'", "?", "?"])
        calls = []

        def fake_ask(prompt, **kwargs):
            calls.append((kwargs["seed"], kwargs["temperature"]))
            return next(replies)

        app = self.make_app(ask=fake_ask)
        app.compare_difficulty.set("3")
        app.compare_temperature.set("0.5")
        app.compare_seed.set("42")
        self.root.update()
        app.start_compare()
        self.pump(app)
        self.assertEqual([seed for seed, _temp in calls],
                         [43, 43, 44, 44, 45, 45])
        self.assertTrue(all(temp == 0.5 for _seed, temp in calls))
        result = app.last_compare
        left = result["left_games"][0]
        right = result["right_games"][0]
        self.assertEqual(left["moves"], ["U", "U'"])
        self.assertEqual(right["moves"], ["R", "R'"])
        self.assertEqual(left["status"], "invalid_response")
        self.assertEqual(right["status"], "invalid_response")
        self.assertEqual(len(left["history"]), 3)
        self.assertEqual(len(right["history"]), 3)

    def test_copy_rate_calculation(self):
        examples = [
            agent.Example(1, cube.SOLVED, "U",
                          cube.apply_move(cube.SOLVED, "U")),
            agent.Example(2, cube.SOLVED, "R",
                          cube.apply_move(cube.SOLVED, "R")),
        ]
        game = {"history": [
            {"move": "U", "retrieved": [{"number": 1, "score": 4}]},
            {"move": "R", "retrieved": [{"number": 1, "score": 3}]},
            {"move": "R", "retrieved": [{"number": 2, "score": 2}]},
            {"move": "U", "retrieved": []},
            {"move": None, "retrieved": [{"number": 1, "score": 1}]},
        ]}
        self.assertEqual(cubogui.compare_copy_stats(game, examples), (2, 3))
        stats = cubogui.compare_stats([
            {"status": "solved", "total_moves": 2, "repetitions": 1,
             "difficulty": 1, "history": game["history"]},
        ], examples)
        self.assertEqual(stats["copy_copies"], 2)
        self.assertEqual(stats["copy_opportunities"], 3)
        self.assertAlmostEqual(stats["copy_rate"], 2 / 3)
        app = self.make_app()
        app._show_compare_scoreboard({
            "left_stats": stats, "right_stats": cubogui.compare_stats([]),
            "winner": "left", "left_strategy": "flash",
            "right_strategy": "fast",
        })
        self.assertIn("Cópia: 2/3 (66.7%)",
                      app.compare_left_score_label.cget("text"))

    def test_all_mode_writes_records_and_resumes(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "results_compare.jsonl"
            ask = mock.Mock(return_value="?")
            app = self.make_app(ask=ask)
            app.compare_output = output
            app.compare_difficulty.set(cubogui.COMPARE_ALL)
            app.compare_temperature.set("0.5")
            app.compare_seed.set("42")
            app.compare_resume.set(True)
            self.root.update()
            with mock.patch.object(agent, "MAX_MOVES", 1):
                app.start_compare()
                self.pump(app, timeout=15.0)
                self.assertIsNone(app.busy)
                records = agent.load_records(output)
                self.assertEqual(len(records), 40)
                self.assertEqual(ask.call_count, 40)
                self.assertEqual({record["strategy"] for record in records},
                                 {"flash", "fast"})
                self.assertEqual({record["side"] for record in records},
                                 {"left", "right"})
                self.assertEqual(
                    len({record["case_id"] for record in records}), 20)
                resumed_ask = mock.Mock(
                    side_effect=AssertionError("não deveria chamar"))
                app.ask = resumed_ask
                app.start_compare()
                self.pump(app, timeout=15.0)
                resumed_ask.assert_not_called()
                self.assertEqual(len(agent.load_records(output)), 40)
                result = app.last_compare
                self.assertEqual(len(result["left_games"]), 20)
                self.assertEqual(len(result["right_games"]), 20)
                self.assertEqual(result["left_stats"]["invalid"], 20)
                self.assertEqual(result["right_stats"]["invalid"], 20)

    def test_stop_compare_interrupts_safely(self):
        holder = {}
        calls = []

        def fake_ask(prompt, **kwargs):
            calls.append(kwargs["seed"])
            holder["app"].stop_compare()
            return "?"

        app = self.make_app(ask=fake_ask)
        holder["app"] = app
        app.compare_difficulty.set("2")
        app.compare_temperature.set("0.5")
        app.compare_seed.set("42")
        self.root.update()
        app.start_compare()
        self.pump(app)
        self.assertIsNone(app.busy)
        self.assertEqual(len(calls), 1)
        result = app.last_compare
        self.assertTrue(result["stopped"])
        self.assertIsNone(result["error"])
        self.assertIn("interrompida",
                      app.compare_status.cget("text").lower())
        self.assertFalse(app.compare_button.instate(["disabled"]))
        self.assertTrue(app.compare_stop_button.instate(["disabled"]))


if __name__ == "__main__":
    unittest.main()

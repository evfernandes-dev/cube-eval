"""Testes offline da estratégia Hybrid (Fast), sem Ollama e sem bfs_distances."""

import json
import unittest
from unittest import mock

import agent
import cube
import rags


def scramble(*moves, start=cube.SOLVED):
    state = start
    for move in moves:
        state = cube.apply_move(state, move)
    return state


class FastStrategyTests(unittest.TestCase):
    def setUp(self):
        self.fast = rags.load("fast")
        self.examples = agent.load_examples()

    def test_load_name_and_available(self):
        self.assertEqual(self.fast.NAME, "Hybrid (Fast)")
        self.assertIn("fast", rags.available())
        self.assertTrue(callable(self.fast.select))

    def test_contract_format_and_json_debug(self):
        state = scramble("R", "U", "F'")
        result = self.fast.select(state, self.examples, {state})
        for key in ("retrieved", "allowed_moves", "avoid", "debug"):
            self.assertIn(key, result)
        retrieved = result["retrieved"]
        self.assertIsInstance(retrieved, list)
        self.assertGreaterEqual(len(retrieved), 1)
        self.assertLessEqual(len(retrieved), 2)
        for item in retrieved:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 2)
            example, score = item
            self.assertIsInstance(example, agent.Example)
            self.assertNotEqual(example.state, cube.validate_state(state))
            self.assertIsInstance(score, (int, float))
            self.assertNotIsInstance(score, bool)
        for key in ("allowed_moves", "avoid"):
            self.assertIsInstance(result[key], list)
            self.assertTrue(set(result[key]).issubset(set(cube.MOVES)))
        self.assertIsInstance(result["debug"], dict)
        encoded = json.dumps(result["debug"], ensure_ascii=False, sort_keys=True)
        self.assertIn("candidates", encoded)
        self.assertNotIn("Example(", encoded)

    def test_deterministic_same_inputs_same_outputs(self):
        state = scramble("R", "U2", "F")
        visited = {state, scramble("R", "U2", "F", "R'")}
        first = self.fast.select(state, self.examples, visited)
        second = self.fast.select(state, self.examples, visited)
        self.assertEqual(first["retrieved"], second["retrieved"])
        self.assertEqual(first["allowed_moves"], second["allowed_moves"])
        self.assertEqual(first["avoid"], second["avoid"])
        self.assertEqual(first["debug"], second["debug"])
        numbers = [example.number for example, _score in first["retrieved"]]
        self.assertEqual(len(numbers), len(set(numbers)))

    def test_never_calls_bfs_distances(self):
        state = scramble("R", "F", "U")
        with mock.patch.object(cube, "bfs_distances",
                               side_effect=AssertionError("proibido")) as mocked:
            result = self.fast.select(state, self.examples, {state})
        mocked.assert_not_called()
        self.assertIn("retrieved", result)
        self.assertGreaterEqual(len(result["retrieved"]), 1)

    def test_excludes_example_equal_to_current_state(self):
        state = scramble("R", "U")
        duplicate = agent.Example(5, state, "U", cube.apply_move(state, "U"))
        result = self.fast.select(state, [duplicate] + self.examples, {state})
        self.assertNotIn(5, [example.number for example, _ in result["retrieved"]])
        self.assertIn(5, result["debug"]["excluded_same_state"])
        expected_count = len([example for example in self.examples
                              if example.state != state])
        self.assertEqual(result["debug"]["candidate_count"], expected_count)

    def test_tie_break_by_example_number(self):
        state = scramble("R", "U")
        example_state = scramble("F", "R")
        after = cube.apply_move(example_state, "U")
        examples = [agent.Example(9, example_state, "U", after),
                    agent.Example(3, example_state, "U", after)]
        result = self.fast.select(state, examples, {state})
        self.assertEqual([example.number for example, _ in result["retrieved"]],
                         [3, 9])
        self.assertEqual([item["number"]
                          for item in result["debug"]["candidates"]],
                         [3, 9])

    def test_hybrid_signals_and_fused_ranking_are_logged(self):
        state = scramble("R", "U", "F'")
        result = self.fast.select(state, self.examples, {state})
        debug = result["debug"]
        self.assertEqual(debug["rrf_k"], self.fast.RRF_K)
        candidates = debug["candidates"]
        expected_count = len([example for example in self.examples
                              if example.state != state])
        self.assertEqual(len(candidates), expected_count)
        for item in candidates:
            self.assertGreaterEqual(item["corner_similarity"], 0)
            self.assertLessEqual(item["corner_similarity"], 16)
            self.assertGreaterEqual(item["sticker_matches"], 0)
            self.assertLessEqual(item["sticker_matches"], 24)
            self.assertGreater(item["rank_corner"], 0)
            self.assertGreater(item["rank_sticker"], 0)
            self.assertGreater(item["hybrid_score"], 0)
        keys = [(-item["hybrid_score"], -item["corner_similarity"],
                 -item["sticker_matches"], item["number"])
                for item in candidates]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(debug["rerank_pool"],
                         [item["number"] for item in candidates
                          if item["in_simulation_pool"]])
        self.assertLessEqual(len(debug["rerank_pool"]),
                             self.fast.SIMULATION_POOL)
        pool = [item for item in candidates if item["in_simulation_pool"]]
        ordered = sorted(pool, key=lambda item: (
            -item["heuristic"], -item["hybrid_score"],
            -item["corner_similarity"], -item["sticker_matches"],
            item["number"]))
        self.assertEqual(debug["reranked"],
                         [item["number"] for item in ordered])
        self.assertEqual(debug["retrieved"],
                         [example.number for example, _ in result["retrieved"]])

    def test_simulation_rerank_prefers_move_that_solves_current_state(self):
        current = scramble("R")
        solved_example = agent.Example(
            1, scramble("F", "U"), "R'",
            cube.apply_move(scramble("F", "U"), "R'"))
        close_example = agent.Example(
            2, scramble("R", "U"), "U",
            cube.apply_move(scramble("R", "U"), "U"))
        result = self.fast.select(current, [solved_example, close_example],
                                  {current})
        self.assertEqual([example.number
                          for example, _ in result["retrieved"]][0], 1)
        top = next(item for item in result["debug"]["candidates"]
                   if item["number"] == 1)
        self.assertTrue(top["solved"])
        self.assertEqual(top["simulated_state"], cube.SOLVED)
        self.assertGreaterEqual(top["heuristic"], self.fast.SOLVED_BONUS)
        with mock.patch.object(cube, "apply_move",
                               wraps=cube.apply_move) as spy:
            self.fast.select(current, [solved_example, close_example],
                             {current})
        called = [(call.args[0], call.args[1])
                  for call in spy.call_args_list]
        self.assertIn((current, "R'"), called)
        self.assertIn((current, "U"), called)

    def test_cycle_avoidance_fills_avoid_and_reduces_allowed(self):
        state = scramble("R", "U")
        loop_state = cube.apply_move(state, "U")
        result = self.fast.select(state, self.examples,
                                  {state, loop_state})
        self.assertEqual(result["avoid"], ["U"])
        self.assertNotIn("U", result["allowed_moves"])
        self.assertEqual(result["allowed_moves"],
                         [move for move in cube.MOVES if move != "U"])
        self.assertFalse(result["debug"]["cycle_relaxed"])
        json.dumps(result["debug"], ensure_ascii=False)

    def test_all_moves_visited_does_not_lock(self):
        state = scramble("R", "F")
        visited = {state} | {cube.apply_move(state, move)
                             for move in cube.MOVES}
        result = self.fast.select(state, self.examples, visited)
        self.assertEqual(result["allowed_moves"], list(cube.MOVES))
        self.assertEqual(result["avoid"], list(cube.MOVES))
        self.assertTrue(result["debug"]["cycle_relaxed"])
        self.assertTrue(any("todos os giros" in note
                            for note in result["debug"]["notes"]))
        self.assertGreaterEqual(len(result["retrieved"]), 1)
        self.assertLessEqual(len(result["retrieved"]), 2)
        json.dumps(result["debug"], ensure_ascii=False)

    def test_empty_examples_and_identical_examples(self):
        state = scramble("R")
        same = agent.Example(1, state, "U", cube.apply_move(state, "U"))
        for examples in ([], [same]):
            result = self.fast.select(state, examples, {state})
            self.assertEqual(result["retrieved"], [])
            self.assertEqual(result["debug"]["candidates"], [])
            self.assertEqual(result["avoid"], [])
            self.assertEqual(result["allowed_moves"], list(cube.MOVES))
            json.dumps(result["debug"], ensure_ascii=False)

    def test_visited_can_be_empty_or_ignored(self):
        state = scramble("R", "U")
        first = self.fast.select(state, self.examples, set())
        second = self.fast.select(state, self.examples, None)
        self.assertEqual(first["avoid"], [])
        self.assertEqual(second["avoid"], [])
        self.assertEqual(first["allowed_moves"], list(cube.MOVES))
        self.assertEqual(first["retrieved"], second["retrieved"])


class FastPlayGameTests(unittest.TestCase):
    def test_play_game_uses_strategy_and_accepts_move_in_avoid(self):
        fast = rags.load("fast")
        initial = scramble("R")
        replies = iter(["R", "R'"])
        prompts = []

        def fake_ask(prompt, temperature, seed, model, timeout):
            prompts.append(prompt)
            return next(replies)

        game = agent.play_game(
            initial, 0.0, seed=1, rag=True, examples=agent.load_examples(),
            ask=fake_ask, max_moves=2, strategy=fast)
        self.assertEqual(game["status"], "move_limit")
        self.assertEqual(game["moves"], ["R", "R'"])
        self.assertEqual(len(game["history"]), 2)
        second = game["history"][1]
        self.assertTrue(second["valid"])
        self.assertEqual(second["move"], "R'")
        self.assertTrue(second["repeated"])
        self.assertIn("R'", second["avoid"])
        self.assertEqual(second["strategy"], "Hybrid (Fast)")
        self.assertFalse(second["debug"]["cycle_relaxed"])
        self.assertIn("Avoid these moves: R'", prompts[1])
        json.dumps(game["history"], ensure_ascii=False, sort_keys=True)
        for entry in game["retrievals"]:
            self.assertLessEqual(len(entry), 2)


if __name__ == "__main__":
    unittest.main()

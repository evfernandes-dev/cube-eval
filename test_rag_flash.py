"""Testes offline da estratégia Hybrid (Flash)."""

import json
import unittest
from unittest import mock

import agent
import cube
from rags import flash

QUERY = "WWYYORORGGGGWWYYORORBBBB"


class FlashStrategyTests(unittest.TestCase):
    def test_name_and_contract_shape(self):
        self.assertEqual(flash.NAME, "Hybrid (Flash)")
        examples = agent.load_examples()
        result = flash.select(QUERY, examples, {QUERY})
        self.assertEqual(set(result),
                         {"retrieved", "allowed_moves", "avoid", "debug"})
        self.assertIsInstance(result["retrieved"], list)
        self.assertLessEqual(len(result["retrieved"]), 2)
        for item in result["retrieved"]:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 2)
            example, score = item
            self.assertIsInstance(example, agent.Example)
            self.assertIsInstance(score, (int, float))
        self.assertIsInstance(result["allowed_moves"], list)
        self.assertTrue(result["allowed_moves"])
        self.assertIsInstance(result["avoid"], list)
        self.assertTrue(set(result["allowed_moves"]) <= set(cube.MOVES))
        self.assertTrue(set(result["avoid"]) <= set(cube.MOVES))
        self.assertTrue(set(result["allowed_moves"]).isdisjoint(result["avoid"]))
        self.assertIsInstance(result["debug"], dict)
        self.assertIsInstance(json.dumps(result["debug"]), str)

    def test_result_is_deterministic(self):
        examples = agent.load_examples()
        first = flash.select(QUERY, examples, {QUERY})
        second = flash.select(QUERY, examples, {QUERY})
        third = flash.select(QUERY, list(reversed(examples)), {QUERY})
        for other in (second, third):
            self.assertEqual([(example.number, score)
                              for example, score in first["retrieved"]],
                             [(example.number, score)
                              for example, score in other["retrieved"]])
            self.assertEqual(first["allowed_moves"], other["allowed_moves"])
            self.assertEqual(first["avoid"], other["avoid"])
            self.assertEqual(first["debug"], other["debug"])

    def test_never_calls_bfs_distances(self):
        examples = agent.load_examples()
        initial = cube.apply_move(cube.SOLVED, "U")
        with mock.patch.object(cube, "bfs_distances",
                               side_effect=AssertionError("bfs proibido")) as bfs:
            flash.select(QUERY, examples, {QUERY})
            agent.play_game(initial, 0.0, seed=1, strategy=flash,
                            examples=examples, max_moves=1,
                            ask=lambda *args, **kwargs: "U'")
        bfs.assert_not_called()

    def test_simulation_reranking_uses_the_current_state(self):
        examples = agent.load_examples()
        by_number = {example.number: example for example in examples}
        result = flash.select(QUERY, examples, {QUERY})
        candidates = result["debug"]["candidates"]
        self.assertGreaterEqual(len(candidates), 3)
        finals = [item["final"] for item in candidates]
        self.assertEqual(finals, sorted(finals, reverse=True))
        self.assertEqual(result["debug"]["selected"],
                         [item["number"] for item in candidates[:2]])
        self.assertEqual([example.number for example, _score
                          in result["retrieved"]],
                         result["debug"]["selected"])
        for item in candidates:
            example = by_number[item["number"]]
            simulated = cube.apply_move(QUERY, example.move)
            aligned = sum(1 for a, b in zip(simulated, cube.SOLVED) if a == b)
            faces = sum(1 for start in range(0, 24, 4)
                        if len(set(simulated[start:start + 4])) == 1)
            self.assertEqual(item["sim_aligned"], aligned)
            self.assertEqual(item["sim_faces"], faces)
            self.assertEqual(item["sim_score"], aligned + 4 * faces)
            self.assertEqual(
                item["exact"],
                sum(1 for a, b in zip(QUERY, example.state) if a == b))
            self.assertEqual(
                item["corner"],
                agent.similarity(QUERY, example.state))
            self.assertIn("hybrid", item)

    def test_cycle_avoidance_marks_revisiting_moves(self):
        initial = cube.apply_move(cube.SOLVED, "U")
        result = flash.select(initial, [], {initial, cube.SOLVED})
        self.assertIn("U'", result["avoid"])
        self.assertNotIn("U'", result["allowed_moves"])
        self.assertTrue(set(result["allowed_moves"]).isdisjoint(result["avoid"]))
        for move in result["allowed_moves"]:
            self.assertNotIn(cube.apply_move(initial, move),
                             {initial, cube.SOLVED})
        self.assertFalse(result["debug"]["cycle"]["fallback_all_visited"])

    def test_all_moves_visited_does_not_lock(self):
        initial = cube.apply_move(cube.SOLVED, "U")
        visited = {initial} | {cube.apply_move(initial, move)
                               for move in cube.MOVES}
        result = flash.select(initial, [], visited)
        self.assertEqual(result["allowed_moves"], list(cube.MOVES))
        self.assertEqual(result["avoid"], [])
        self.assertTrue(result["debug"]["cycle"]["fallback_all_visited"])
        self.assertIn("todos os giros", " ".join(result["debug"]["notes"]))
        json.dumps(result["debug"])

    def test_debug_is_json_serializable_without_examples(self):
        examples = agent.load_examples()
        result = flash.select(QUERY, examples, {QUERY})
        text = json.dumps(result["debug"])
        self.assertEqual(json.loads(text), result["debug"])
        self.assertNotIn("Example(", text)

    def test_model_reply_in_avoid_is_not_an_invalid_move(self):
        initial = cube.apply_move(cube.SOLVED, "U")
        prompts = []
        replies = iter(["U", "U'"])

        def fake_ask(prompt, **kwargs):
            prompts.append(prompt)
            return next(replies)

        game = agent.play_game(
            initial, 0.0, seed=1, strategy=flash, examples=[],
            max_moves=2, ask=fake_ask)
        self.assertEqual(game["status"], "move_limit")
        self.assertEqual(game["moves"], ["U", "U'"])
        second = game["history"][1]
        self.assertTrue(second["valid"])
        self.assertTrue(second["repeated"])
        self.assertEqual(second["move"], "U'")
        self.assertIsNone(second["error"])
        self.assertIn("U'", second["avoid"])
        self.assertEqual(second["strategy"], flash.NAME)
        self.assertIn("Avoid these moves: U'.", prompts[1])
        self.assertIsInstance(json.dumps(second["debug"]), str)


if __name__ == "__main__":
    unittest.main()

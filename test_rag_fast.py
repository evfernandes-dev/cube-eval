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

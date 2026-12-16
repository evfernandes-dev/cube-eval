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

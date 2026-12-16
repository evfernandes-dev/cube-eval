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

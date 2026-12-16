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


if __name__ == "__main__":
    unittest.main()

import unittest

import cube


class StateFormatTests(unittest.TestCase):
    def test_solved_state_has_six_faces_of_four(self):
        self.assertEqual(len(cube.SOLVED), 24)
        self.assertEqual(
            cube.group_state(cube.SOLVED),
            "WWWW RRRR GGGG YYYY OOOO BBBB",
        )
        self.assertTrue(cube.is_solved(cube.SOLVED))

    def test_spaces_are_accepted_and_removed(self):
        self.assertEqual(cube.validate_state("WWWW RRRR GGGG YYYY OOOO BBBB"), cube.SOLVED)
        self.assertEqual(cube.group_state("  WWWWRRRRGGGGYYYYOOOOBBBB "), cube.group_state(cube.SOLVED))

    def test_rejects_wrong_length_unknown_color_and_bad_counts(self):
        with self.assertRaises(ValueError):
            cube.validate_state(cube.SOLVED[:-1])
        with self.assertRaises(ValueError):
            cube.validate_state("X" + cube.SOLVED[1:])
        with self.assertRaises(ValueError):
            cube.validate_state("W" * 4 + "W" * 4 + "GGGGYYYYOOOOBBBB")

    def test_other_valid_arrangement_is_valid_but_not_solved(self):
        changed = list(cube.SOLVED)
        changed[0], changed[4] = changed[4], changed[0]
        other = cube.validate_state("".join(changed))
        self.assertEqual(len(other), 24)
        self.assertFalse(cube.is_solved(other))


if __name__ == "__main__":
    unittest.main()

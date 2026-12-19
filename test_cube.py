import io
import json
import re
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError, URLError

import agent
import cube
import cuboeval
import rags

ROOT = Path(__file__).resolve().parent


INVERSE = {"U": "U'", "U'": "U", "U2": "U2",
           "R": "R'", "R'": "R", "R2": "R2",
           "F": "F'", "F'": "F", "F2": "F2"}


class MoveAlgebraTests(unittest.TestCase):
    MIXED = "WGBYORORYGYGGWYBORORWBWB"

    def test_four_turns_restore_every_sticker(self):
        for move in cube.MOVES:
            state = self.MIXED
            for _ in range(4):
                state = cube.apply_move(state, move)
            self.assertEqual(state, self.MIXED, move)

    def test_move_followed_by_its_inverse_restores_state(self):
        for move in cube.MOVES:
            state = cube.apply_move(self.MIXED, move)
            self.assertEqual(cube.apply_move(state, INVERSE[move]), self.MIXED, move)

    def test_moves_preserve_four_stickers_of_each_color(self):
        for move in cube.MOVES:
            after = cube.apply_move(self.MIXED, move)
            self.assertEqual(len(after), 24)
            for color in cube.COLORS:
                self.assertEqual(after.count(color), 4, (move, color))

    def test_unknown_move_and_bad_state_are_rejected(self):
        with self.assertRaises(ValueError):
            cube.apply_move(self.MIXED, "B")
        with self.assertRaises(ValueError):
            cube.apply_move("curto", "U")


class BreadthFirstTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.distances = cube.bfs_distances(3)

    def test_counts_per_distance(self):
        counts = {}
        for distance in self.distances.values():
            counts[distance] = counts.get(distance, 0) + 1
        self.assertEqual(counts, {0: 1, 1: 9, 2: 54, 3: 321})
        self.assertEqual(len(self.distances), 385)
        self.assertEqual(self.distances[cube.SOLVED], 0)

    def test_every_state_has_a_shorter_neighbor(self):
        for state, distance in self.distances.items():
            if distance == 0:
                continue
            shorter = [cube.apply_move(state, move) for move in cube.MOVES
                       if self.distances.get(cube.apply_move(state, move)) == distance - 1]
            self.assertTrue(shorter, state)
            for move in cube.MOVES:
                neighbor = cube.apply_move(state, move)
                if neighbor not in self.distances:
                    continue
                self.assertGreaterEqual(self.distances[neighbor], distance - 1)
                if distance < 3:
                    self.assertLessEqual(self.distances[neighbor], distance + 1)

    def test_depth_zero_is_only_the_solved_cube(self):
        self.assertEqual(cube.bfs_distances(0), {cube.SOLVED: 0})


class RagDocumentTests(unittest.TestCase):
    EXAMPLE_PATTERN = (r"### Example (\d+)\s+"
                       r"- State \(U R F D L B\): `([^`]+)`\s+"
                       r"- Move: `([^`]+)`\s+"
                       r"- After: `([^`]+)`")

    def documented_examples(self):
        text = (ROOT / "RAG.md").read_text(encoding="utf-8")
        section = text.split("## Retrieval examples", 1)[1]
        return re.findall(self.EXAMPLE_PATTERN, section)

    def test_nine_pairs_are_valid_and_each_move_matches_after(self):
        examples = self.documented_examples()
        self.assertEqual([int(number) for number, _, _, _ in examples],
                         list(range(1, 10)))
        for number, state, move, after in examples:
            self.assertIn(move, cube.MOVES, number)
            self.assertEqual(cube.validate_state(state), "".join(state.split()))
            self.assertEqual(cube.apply_move(state, move),
                             cube.validate_state(after), number)

    def test_example_4_illustrates_the_front_rotation(self):
        examples = {int(number): (state, move, after)
                    for number, state, move, after in self.documented_examples()}
        state, move, after = examples[4]
        self.assertEqual(move, "F")
        self.assertEqual(cube.validate_state(state)[8:12], "OYOG")
        self.assertEqual(cube.validate_state(after)[8:12], "OOGY")

    def test_reference_solution_and_calculations_stay_outside_retrieval(self):
        text = (ROOT / "RAG.md").read_text(encoding="utf-8")
        before, retrieval = text.split("## Retrieval examples", 1)
        self.assertNotIn("### Example", before)
        self.assertEqual(retrieval.count("### Example"), 9)


class SampleCasesTests(unittest.TestCase):
    def corpus_states(self):
        text = (ROOT / "RAG.md").read_text(encoding="utf-8")
        section = text.split("## Retrieval examples", 1)[1]
        pairs = re.findall(RagDocumentTests.EXAMPLE_PATTERN, section)
        return [cube.validate_state(state) for _, state, _, _ in pairs] + \
               [cube.validate_state(after) for _, _, _, after in pairs]

    def test_sample_is_reproducible_and_balanced(self):
        first = cube.sample_cases(seed=42)
        second = cube.sample_cases(seed=42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertEqual([case["distance"] for case in first],
                         [1] * 6 + [2] * 7 + [3] * 7)
        self.assertEqual(len({case["state"] for case in first}), 20)

    def test_sample_matches_bfs_and_avoids_corpus(self):
        excluded = self.corpus_states()
        distances = cube.bfs_distances(3)
        cases = cube.sample_cases(seed=42, excluded=excluded)
        for case in cases:
            self.assertEqual(distances[case["state"]], case["distance"])
            self.assertNotEqual(case["state"], cube.SOLVED)
            self.assertNotIn(case["state"], excluded)
        self.assertFalse({case["state"] for case in cases} & set(excluded))
        self.assertNotEqual(cube.sample_cases(seed=7, excluded=excluded),
                            cases)


class CornerTests(unittest.TestCase):
    QUERY = "WWYYORORGGGGWWYYORORBBBB"
    EXAMPLE_7 = "WWRWRRBYYGGROYYGOGOWBBOB"

    def test_query_corners_match_the_worked_example(self):
        self.assertEqual(agent.corner_colors(self.QUERY),
                         ("YOG", "YGR", "WOB", "WBR", "WGO", "WRG", "YBO", "YRB"))

    def test_example_7_corners_match_the_worked_table(self):
        self.assertEqual(agent.corner_colors(self.EXAMPLE_7),
                         ("WRG", "RYG", "WOB", "WBR", "YRB", "OWG", "YBO", "GYO"))

    def test_solved_cube_has_eight_distinct_pieces(self):
        pieces = agent.corner_pieces(cube.SOLVED)
        identities = [identity for identity, _ in pieces]
        self.assertEqual(len(set(identities)), 8)
        self.assertEqual(tuple(identities),
                         ("GRW", "GOW", "BOW", "BRW", "GRY", "GOY", "BOY", "BRY"))
        self.assertEqual(agent.corner_colors(cube.SOLVED),
                         ("WRG", "WGO", "WOB", "WBR", "YGR", "YOG", "YBO", "YRB"))

    def test_moves_keep_piece_identity_and_change_orientation_only_in_order(self):
        solved_pieces = sorted(identity for identity, _ in agent.corner_pieces(cube.SOLVED))
        state = cube.apply_move(cube.SOLVED, "R")
        moved = agent.corner_pieces(state)
        self.assertEqual(sorted(identity for identity, _ in moved), solved_pieces)
        self.assertNotEqual(agent.corner_colors(state), agent.corner_colors(cube.SOLVED))
        self.assertTrue(all(len(colors) == 3 for _, colors in moved))

    def test_documented_examples_keep_the_eight_pieces(self):
        text = (ROOT / "RAG.md").read_text(encoding="utf-8")
        section = text.split("## Retrieval examples", 1)[1]
        pairs = re.findall(RagDocumentTests.EXAMPLE_PATTERN, section)
        solved = sorted(identity for identity, _ in agent.corner_pieces(cube.SOLVED))
        for number, state, _, after in pairs:
            for value in (state, after):
                pieces = agent.corner_pieces(value)
                self.assertEqual(sorted(identity for identity, _ in pieces),
                                 solved, number)
                for identity, colors in pieces:
                    self.assertEqual(identity, "".join(sorted(colors)))


class SimilarityTests(unittest.TestCase):
    QUERY = "WWYYORORGGGGWWYYORORBBBB"

    def examples(self):
        text = (ROOT / "RAG.md").read_text(encoding="utf-8")
        section = text.split("## Retrieval examples", 1)[1]
        return [(int(number), state) for number, state, _, _ in
                re.findall(RagDocumentTests.EXAMPLE_PATTERN, section)]

    def test_corner_score_has_three_levels(self):
        self.assertEqual(agent.corner_score("YGR", "YOG"), 0)
        self.assertEqual(agent.corner_score("YGR", "RYG"), 1)
        self.assertEqual(agent.corner_score("YGR", "YGR"), 2)

    def test_worked_example_points_for_example_7(self):
        example_7 = dict(self.examples())[7]
        points = [agent.corner_score(a, b) for a, b in
                  zip(agent.corner_colors(self.QUERY),
                      agent.corner_colors(example_7))]
        self.assertEqual(points, [0, 1, 2, 2, 0, 0, 2, 0])
        self.assertEqual(sum(points), 7)

    def test_nine_scores_match_the_document(self):
        scores = [agent.similarity(self.QUERY, state)
                  for _, state in self.examples()]
        self.assertEqual(scores, [4, 4, 5, 2, 2, 3, 7, 4, 6])
        self.assertEqual(max(scores), 7)
        self.assertTrue(all(0 <= score <= 16 for score in scores))

    def test_identical_states_score_sixteen(self):
        self.assertEqual(agent.similarity(cube.SOLVED, cube.SOLVED), 16)
        self.assertEqual(agent.similarity(self.QUERY, self.QUERY), 16)


class RagLoadingTests(unittest.TestCase):
    COMPLETE = """# doc
## Retrieval examples

### Example 1

- State (U R F D L B): `WBBY ORRR WGWB GWYG ROOO YGYB`
- Move: `F2`
- After: `WBWG OROR BWGW YBYG RROO YGYB`

### Example 9

- State (U R F D L B): `BOWW BYWR RRGO RGYY WGOY GOBB`
- Move: `U2`
- After: `WWOB WGWR GOGO RGYY BYOY RRBB`
"""

    def test_load_examples_reads_nine_entries_by_title(self):
        examples = agent.load_examples()
        self.assertEqual([example.number for example in examples],
                         list(range(1, 10)))
        first = examples[0]
        self.assertEqual((first.state, first.move, first.after),
                         ("WBBYORRRWGWBGWYGROOOYGYB", "F2",
                          "WBWGORORBWGWYBYGRROOYGYB"))
        self.assertEqual(agent.RAG_PATH, ROOT / "RAG.md")

    def test_parse_examples_ignores_calculations_before_section(self):
        examples = agent.parse_examples("# t\n### Example 99\n## Retrieval examples\n\n" +
                                        self.COMPLETE.split("## Retrieval examples\n", 1)[1])
        self.assertEqual([example.number for example in examples], [1, 9])

    def test_missing_field_is_rejected(self):
        broken = self.COMPLETE.replace("- Move: `F2`\n", "")
        with self.assertRaises(ValueError):
            agent.parse_examples(broken)
        no_after = self.COMPLETE.replace("- After: `WBWG OROR BWGW YBYG RROO YGYB`\n", "")
        with self.assertRaises(ValueError):
            agent.parse_examples(no_after)
        no_state = self.COMPLETE.replace("- State (U R F D L B): `WBBY ORRR WGWB GWYG ROOO YGYB`\n", "")
        with self.assertRaises(ValueError):
            agent.parse_examples(no_state)
        with self.assertRaises(ValueError):
            agent.parse_examples("# nada aqui\n")

    def test_wrong_move_or_result_is_rejected(self):
        wrong_move = self.COMPLETE.replace("- Move: `F2`", "- Move: `F3`")
        with self.assertRaises(ValueError):
            agent.parse_examples(wrong_move)
        wrong_result = self.COMPLETE.replace(
            "- After: `WBWG OROR BWGW YBYG RROO YGYB`",
            "- After: `WWWW RRRR GGGG YYYY OOOO BBBB`")
        with self.assertRaises(ValueError):
            agent.parse_examples(wrong_result)


class RetrievalTests(unittest.TestCase):
    QUERY = "WWYYORORGGGGWWYYORORBBBB"

    def test_query_retrieves_examples_7_and_9(self):
        ranked = agent.retrieve(self.QUERY, agent.load_examples())
        self.assertEqual([(example.number, score) for example, score in ranked],
                         [(7, 7), (9, 6)])

    def test_ties_use_the_example_number(self):
        examples = [
            agent.Example(3, cube.SOLVED, "U", cube.apply_move(cube.SOLVED, "U")),
            agent.Example(1, cube.SOLVED, "U", cube.apply_move(cube.SOLVED, "U")),
        ]
        ranked = agent.retrieve(self.QUERY, examples)
        self.assertEqual([example.number for example, _ in ranked], [1, 3])
        self.assertEqual(ranked[0][1], ranked[1][1])

    def test_examples_with_the_same_start_state_are_excluded(self):
        examples = agent.load_examples()
        example_7 = next(example for example in examples if example.number == 7)
        ranked = agent.retrieve(example_7.state, examples)
        self.assertNotIn(7, [example.number for example, _ in ranked])
        self.assertEqual(len(ranked), 2)
        self.assertLessEqual(ranked[0][1], 16)

    def test_ranking_of_all_nine_scores_breaks_ties_by_number(self):
        ranked = agent.retrieve(self.QUERY, agent.load_examples(), k=9)
        self.assertEqual([(example.number, score) for example, score in ranked],
                         [(7, 7), (9, 6), (3, 5), (1, 4), (2, 4), (8, 4),
                          (6, 3), (4, 2), (5, 2)])

    def test_exact_state_never_returns_its_own_move_as_a_ready_answer(self):
        examples = agent.load_examples()
        for example in examples:
            ranked = agent.retrieve(example.state, examples, k=9)
            self.assertNotIn(example.number,
                             [item.number for item, _ in ranked])
            self.assertEqual(len(ranked), 8)
            self.assertTrue(all(item.state != example.state for item, _ in ranked))
        perfect = agent.Example(0, self.QUERY, "U", cube.apply_move(self.QUERY, "U"))
        ranked = agent.retrieve(self.QUERY, [perfect] + examples)
        self.assertNotIn(0, [item.number for item, _ in ranked])

    def test_fewer_than_two_eligible_examples(self):
        same = agent.Example(1, self.QUERY, "U", cube.apply_move(self.QUERY, "U"))
        self.assertEqual(agent.retrieve(self.QUERY, [same]), [])
        other = agent.Example(2, cube.SOLVED, "U", cube.apply_move(cube.SOLVED, "U"))
        self.assertEqual([example.number for example, _ in
                          agent.retrieve(self.QUERY, [same, other])], [2])


class PromptTests(unittest.TestCase):
    STATE = "WWYYORORGGGGWWYYORORBBBB"

    def test_base_prompt_has_goal_notation_state_and_moves(self):
        prompt = agent.base_prompt(self.STATE)
        self.assertIn("WWWW RRRR GGGG YYYY OOOO BBBB", prompt)
        self.assertIn("Current state (U R F D L B): " + cube.group_state(self.STATE), prompt)
        self.assertIn("Allowed moves: " + ", ".join(cube.MOVES), prompt)
        self.assertIn("exactly one move token", prompt)
        self.assertNotIn("Example", prompt)

    def test_base_prompt_does_not_leak_difficulty_or_scramble(self):
        prompt = agent.base_prompt(self.STATE)
        for secret in ("distance", "difficulty", "scramble", "seed", "solution:"):
            self.assertNotIn(secret, prompt.lower())

    def test_only_state_line_changes_between_calls(self):
        one = agent.base_prompt(self.STATE).splitlines()
        two = agent.base_prompt(cube.SOLVED).splitlines()
        different = [index for index, (a, b) in enumerate(zip(one, two)) if a != b]
        self.assertEqual(len(one), len(two))
        self.assertEqual(different, [4])


class PromptWithRagTests(unittest.TestCase):
    QUERY = "WWYYORORGGGGWWYYORORBBBB"

    def test_no_rag_prompt_is_exactly_the_base_prompt(self):
        self.assertEqual(agent.build_prompt(self.QUERY), agent.base_prompt(self.QUERY))
        self.assertEqual(agent.build_prompt(self.QUERY, []), agent.base_prompt(self.QUERY))

    def test_rag_prompt_contains_only_examples_7_and_9(self):
        retrieved = agent.retrieve(self.QUERY, agent.load_examples())
        prompt = agent.build_prompt(self.QUERY, retrieved)
        self.assertIn("Example 7:", prompt)
        self.assertIn("Example 9:", prompt)
        for number in (1, 2, 3, 4, 5, 6, 8):
            self.assertNotIn(f"Example {number}:", prompt)
        self.assertIn("State (U R F D L B): WWRW RRBY YGGR OYYG OGOW BBOB", prompt)
        self.assertIn("Move: R", prompt)
        self.assertIn("Result (U R F D L B): WGRR BRYR YYGG OOYB OGOW WBWB", prompt)
        self.assertIn("State (U R F D L B): BOWW BYWR RRGO RGYY WGOY GOBB", prompt)
        self.assertIn("Move: U2", prompt)
        self.assertIn("Result (U R F D L B): WWOB WGWR GOGO RGYY BYOY RRBB", prompt)

    def test_rag_prompt_keeps_base_rules_and_ends_with_action(self):
        base_lines = agent.base_prompt(self.QUERY).splitlines()
        retrieved = agent.retrieve(self.QUERY, agent.load_examples())
        prompt = agent.build_prompt(self.QUERY, retrieved)
        for line in base_lines[:-1]:
            self.assertIn(line, prompt)
        self.assertTrue(prompt.endswith(base_lines[-1]))
        self.assertEqual(prompt.count("Goal (U R F D L B)"), 1)

    def test_prompt_sends_exactly_the_retrieved_examples(self):
        default = agent.retrieve(self.QUERY, agent.load_examples())
        prompt = agent.build_prompt(self.QUERY, default)
        self.assertEqual(prompt.count("Example "), 2)
        every = agent.retrieve(self.QUERY, agent.load_examples(), k=9)
        prompt = agent.build_prompt(self.QUERY, every)
        self.assertEqual(prompt.count("Example "), len(every))
        self.assertGreater(len(every), 2)
        self.assertNotIn("score", prompt.lower())


class StrictReplyTests(unittest.TestCase):
    def test_accepts_each_move_token_after_trimming_outer_spaces(self):
        for move in cube.MOVES:
            self.assertEqual(agent.parse_move_reply(move), move)
            self.assertEqual(agent.parse_move_reply(f"  {move}\n"), move)

    def test_rejects_empty_text(self):
        for text in ("", "   ", "\n\t "):
            with self.assertRaises(agent.InvalidMove):
                agent.parse_move_reply(text)

    def test_rejects_extra_text_and_hidden_moves(self):
        for text in ("R.", "The best move is R", "R because it fixes the corner",
                     "'R'", "`R`", "R'\nF2", "R F", "R, F", "move: R",
                     "R (clockwise)", "R2!", "I choose U"):
            with self.assertRaises(agent.InvalidMove, msg=text):
                agent.parse_move_reply(text)

    def test_rejects_lowercase_spaced_or_unknown_moves(self):
        for text in ("r", "u2", "R '", "U3", "B", "R2 "):
            if text.strip() in cube.MOVES:
                continue
            with self.assertRaises(agent.InvalidMove, msg=text):
                agent.parse_move_reply(text)

    def test_non_string_is_invalid(self):
        with self.assertRaises(agent.InvalidMove):
            agent.parse_move_reply(None)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class OllamaClientTests(unittest.TestCase):
    def test_chat_posts_explicit_options_and_reads_content(self):
        response = FakeResponse({"message": {"role": "assistant", "content": "R'"}})
        with mock.patch("agent.urllib.request.urlopen", return_value=response) as urlopen:
            text = agent.chat("prompt de teste", 0.5, 42, timeout=7.5)
        self.assertEqual(text, "R'")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["model"], "qwen2.5:3b")
        self.assertIs(body["stream"], False)
        self.assertEqual(body["messages"], [{"role": "user", "content": "prompt de teste"}])
        self.assertEqual(body["options"], {"temperature": 0.5, "seed": 42})
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 7.5)

    def test_defaults_include_model_and_timeout(self):
        self.assertEqual(agent.MODEL, "qwen2.5:3b")
        self.assertEqual(agent.OLLAMA_HOST, "http://localhost:11434")
        self.assertGreater(agent.CHAT_TIMEOUT, 0)


class OllamaErrorTests(unittest.TestCase):
    def test_error_classes_are_separate_from_invalid_model_replies(self):
        for cls in (agent.OllamaConnectionError, agent.OllamaModelError,
                    agent.OllamaResponseError):
            self.assertTrue(issubclass(cls, agent.OllamaError))
            self.assertFalse(issubclass(cls, agent.InvalidMove))

    def test_connection_failure(self):
        for error in (URLError("recusou"), ConnectionRefusedError("fora do ar"),
                      TimeoutError("demorou")):
            with mock.patch("agent.urllib.request.urlopen", side_effect=error):
                with self.assertRaises(agent.OllamaConnectionError):
                    agent.chat("oi", 0.0, 1, timeout=1)

    def test_missing_model_404(self):
        http_error = HTTPError(
            "http://localhost:11434/api/chat", 404, "Not Found", None,
            io.BytesIO(b'{"error":"model \'qwen2.5:3b\' not found"}'))
        with mock.patch("agent.urllib.request.urlopen", side_effect=http_error):
            with self.assertRaises(agent.OllamaModelError):
                agent.chat("oi", 0.0, 1)

    def test_other_http_error_is_not_model_missing(self):
        http_error = HTTPError(
            "http://localhost:11434/api/chat", 500, "Erro", None,
            io.BytesIO(b"falha interna"))
        with mock.patch("agent.urllib.request.urlopen", side_effect=http_error):
            with self.assertRaises(agent.OllamaError) as caught:
                agent.chat("oi", 0.0, 1)
        self.assertNotIsInstance(caught.exception, agent.OllamaModelError)
        self.assertIn("500", str(caught.exception))

    def test_invalid_service_response(self):
        bad_payloads = [b"nao e json", b"[]", b"{}",
                        b'{"message": {"content": null}}',
                        b'{"message": "R"}']
        for payload in bad_payloads:
            response = FakeResponse(None)
            response.payload = payload
            with mock.patch("agent.urllib.request.urlopen", return_value=response):
                with self.assertRaises(agent.OllamaResponseError):
                    agent.chat("oi", 0.0, 1)


class AgentStepTests(unittest.TestCase):
    STATE = "WWYYORORGGGGWWYYORORBBBB"

    def test_valid_step_applies_only_the_returned_move(self):
        seen = {}

        def fake_ask(prompt, temperature, seed, model, timeout):
            seen.update(prompt=prompt, temperature=temperature, seed=seed,
                        model=model, timeout=timeout)
            return "  R' \n"

        result = agent.step(self.STATE, 0.5, 42, ask=fake_ask)
        self.assertEqual(result["move"], "R'")
        self.assertEqual(result["state"], cube.apply_move(self.STATE, "R'"))
        self.assertEqual(seen["temperature"], 0.5)
        self.assertEqual(seen["seed"], 42)
        self.assertEqual(seen["model"], "qwen2.5:3b")
        self.assertEqual(seen["timeout"], agent.CHAT_TIMEOUT)
        self.assertIn(cube.group_state(self.STATE), seen["prompt"])

    def test_invalid_reply_never_reaches_the_cube(self):
        with mock.patch("agent.cube.apply_move", wraps=cube.apply_move) as apply_mock:
            with self.assertRaises(agent.InvalidMove):
                agent.step(self.STATE, 0.0, 1,
                           ask=lambda *args, **kwargs: "acho que R'")
        apply_mock.assert_not_called()

    def test_service_failure_is_not_an_invalid_move(self):
        def broken(*args, **kwargs):
            raise agent.OllamaConnectionError("fora do ar")
        with self.assertRaises(agent.OllamaConnectionError) as caught:
            agent.step(self.STATE, 0.0, 1, ask=broken)
        self.assertNotIsInstance(caught.exception, agent.InvalidMove)

    def test_step_uses_rag_examples_only_when_given(self):
        captured = []

        def fake_ask(prompt, **kwargs):
            captured.append(prompt)
            return "U"

        agent.step(self.STATE, 0.0, 1, ask=fake_ask)
        retrieved = agent.retrieve(self.STATE, agent.load_examples())
        agent.step(self.STATE, 0.0, 1, retrieved=retrieved, ask=fake_ask)
        self.assertNotIn("Example ", captured[0])
        self.assertEqual(captured[1].count("Example "), 2)


class GameLoopTests(unittest.TestCase):
    def test_game_stops_when_solved(self):
        initial = cube.apply_move(cube.SOLVED, "U")
        result = agent.play_game(initial, 0.0, seed=10,
                                 ask=lambda *args, **kwargs: "U'")
        self.assertEqual(result["status"], "solved")
        self.assertEqual(result["moves"], ["U'"])
        self.assertEqual(result["states"], [initial, cube.SOLVED])
        self.assertEqual(result["total_moves"], 1)
        self.assertEqual(result["seeds"], [11])

    def test_invalid_format_ends_game_without_counting_a_move(self):
        initial = cube.apply_move(cube.SOLVED, "U")
        result = agent.play_game(initial, 0.0, seed=10,
                                 ask=lambda *args, **kwargs: "U' please")
        self.assertEqual(result["status"], "invalid_response")
        self.assertEqual(result["moves"], [])
        self.assertEqual(result["states"], [initial])
        self.assertEqual(result["total_moves"], 0)
        self.assertEqual(len(result["seeds"]), 1)
        self.assertIn("U' please", result["error"])

    def test_eight_moves_without_solving_end_at_the_limit(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        calls = []

        def fake_ask(prompt, **kwargs):
            calls.append(kwargs["seed"])
            return "U"

        result = agent.play_game(initial, 0.5, seed=42, ask=fake_ask)
        self.assertEqual(result["status"], "move_limit")
        self.assertEqual(result["total_moves"], 8)
        self.assertEqual(len(result["moves"]), 8)
        self.assertEqual(result["moves"], ["U"] * 8)
        self.assertEqual(len(result["states"]), 9)
        self.assertEqual(result["states"][0], initial)
        self.assertEqual(calls, [43 + index for index in range(8)])

    def test_repeated_states_are_counted_without_stopping_the_game(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        replies = iter(["R'", "R", "R'", "R"])

        def fake_ask(prompt, **kwargs):
            return next(replies)

        result = agent.play_game(initial, 0.0, seed=1, ask=fake_ask, max_moves=4)
        self.assertEqual(result["status"], "move_limit")
        self.assertEqual(result["total_moves"], 4)
        self.assertEqual(result["moves"], ["R'", "R", "R'", "R"])
        self.assertEqual(result["repetitions"], 3)
        self.assertEqual(result["states"][0], result["states"][2])
        self.assertEqual(result["states"][1], result["states"][3])

    def test_first_move_to_a_fresh_state_is_not_a_repetition(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        result = agent.play_game(initial, 0.0, seed=1,
                                 ask=lambda *args, **kwargs: "U", max_moves=1)
        self.assertEqual(result["repetitions"], 0)
        self.assertEqual(result["total_moves"], 1)

    def test_game_can_leave_a_cycle_and_solve(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        replies = iter(["R'", "R", "R'", "U'"])
        result = agent.play_game(initial, 0.0, seed=1,
                                 ask=lambda *args, **kwargs: next(replies))
        self.assertEqual(result["status"], "solved")
        self.assertEqual(result["moves"], ["R'", "R", "R'", "U'"])
        self.assertEqual(result["total_moves"], 4)
        self.assertEqual(result["repetitions"], 2)
        self.assertEqual(result["states"][-1], cube.SOLVED)

    def test_solution_on_the_eighth_move_counts(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        replies = iter(["R'", "R", "R'", "R", "R'", "R", "R'", "U'"])
        result = agent.play_game(initial, 0.0, seed=1,
                                 ask=lambda *args, **kwargs: next(replies))
        self.assertEqual(result["status"], "solved")
        self.assertEqual(result["total_moves"], 8)
        self.assertEqual(result["total_moves"], agent.MAX_MOVES)
        self.assertEqual(result["repetitions"], 6)
        self.assertEqual(result["states"][-1], cube.SOLVED)

    def test_limit_without_solution_is_reported_as_move_limit(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        result = agent.play_game(initial, 0.0, seed=1,
                                 ask=lambda *args, **kwargs: "U")
        self.assertEqual(result["status"], "move_limit")
        self.assertEqual(result["total_moves"], 8)
        self.assertNotEqual(result["states"][-1], cube.SOLVED)
        self.assertEqual(result["repetitions"], 5)

    def test_history_and_extra_moves_are_recorded(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        replies = iter(["R'", "R", "R'", "U'"])
        result = agent.play_game(
            initial, 0.0, seed=1, difficulty=2,
            ask=lambda *args, **kwargs: next(replies))
        self.assertEqual(result["extra_moves"], 2)
        self.assertEqual(len(result["history"]), 4)
        for index, entry in enumerate(result["history"], start=1):
            self.assertEqual(entry["step"], index)
            self.assertEqual(entry["seed"], 1 + index)
            self.assertEqual(entry["state"], result["states"][index - 1])
            self.assertEqual(entry["next_state"], result["states"][index])
            self.assertTrue(entry["valid"])
            self.assertIsNone(entry["error"])
            self.assertIn("retrieved", entry)
        self.assertEqual([entry["move"] for entry in result["history"]],
                         ["R'", "R", "R'", "U'"])
        self.assertEqual([entry["reply"] for entry in result["history"]],
                         ["R'", "R", "R'", "U'"])
        self.assertEqual([entry["repeated"] for entry in result["history"]],
                         [False, True, True, False])

    def test_history_includes_invalid_attempt_and_no_extra_cost(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        replies = iter(["U", "R'."])
        result = agent.play_game(
            initial, 0.0, seed=1, difficulty=3,
            ask=lambda *args, **kwargs: next(replies))
        self.assertEqual(result["status"], "invalid_response")
        self.assertIsNone(result["extra_moves"])
        self.assertEqual(result["total_moves"], 1)
        self.assertEqual(len(result["history"]), 2)
        last = result["history"][-1]
        self.assertFalse(last["valid"])
        self.assertIsNone(last["move"])
        self.assertEqual(last["reply"], "R'.")
        self.assertIn("R'", last["error"])

    def test_extra_moves_stays_empty_without_difficulty_or_win(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        replies = iter(["R'", "U'"])
        solved = agent.play_game(initial, 0.0, seed=1,
                                 ask=lambda *args, **kwargs: next(replies))
        self.assertEqual(solved["status"], "solved")
        self.assertEqual(solved["total_moves"], 2)
        self.assertIsNone(solved["extra_moves"])
        result = agent.play_game(initial, 0.0, seed=1, difficulty=2,
                                 ask=lambda *args, **kwargs: "U")
        self.assertEqual(result["status"], "move_limit")
        self.assertIsNone(result["extra_moves"])

    def test_seed_repeats_for_same_case_and_step_across_conditions(self):
        initial = cube.apply_move(cube.SOLVED, "U")
        no_rag = agent.play_game(initial, 0.0, seed=42, rag=False,
                                 ask=lambda *args, **kwargs: "U'")
        with_rag = agent.play_game(initial, 1.0, seed=42, rag=True,
                                   examples=agent.load_examples(),
                                   ask=lambda *args, **kwargs: "U'")
        self.assertEqual(no_rag["seeds"], with_rag["seeds"])
        self.assertEqual(no_rag["retrievals"], [[]])
        self.assertEqual(len(with_rag["retrievals"][0]), 2)
        self.assertTrue(all("number" in item and "score" in item
                            for item in with_rag["retrievals"][0]))


class BenchmarkPlanTests(unittest.TestCase):
    def test_six_conditions_pair_rag_on_and_off_by_temperature(self):
        self.assertEqual(agent.TEMPERATURES, (0.0, 0.5, 1.0))
        self.assertEqual(agent.CONDITIONS, (
            (False, 0.0), (True, 0.0),
            (False, 0.5), (True, 0.5),
            (False, 1.0), (True, 1.0),
        ))
        self.assertEqual(len(set(agent.CONDITIONS)), 6)

    def test_twenty_cases_are_reproducible_and_avoid_the_corpus(self):
        cases = agent.benchmark_cases(seed=42)
        self.assertEqual(cases, agent.benchmark_cases(seed=42))
        self.assertEqual(len(cases), 20)
        self.assertEqual([case["case_id"] for case in cases],
                         [f"case-{index:02d}" for index in range(1, 21)])
        self.assertEqual([case["distance"] for case in cases],
                         [1] * 6 + [2] * 7 + [3] * 7)
        self.assertEqual(len({case["state"] for case in cases}), 20)
        corpus = set()
        for example in agent.load_examples():
            corpus.add(example.state)
            corpus.add(example.after)
        distances = cube.bfs_distances(3)
        for case in cases:
            self.assertNotIn(case["state"], corpus)
            self.assertNotEqual(case["state"], cube.SOLVED)
            self.assertEqual(distances[case["state"]], case["distance"])
        self.assertNotEqual(agent.benchmark_cases(seed=7), cases)

    def test_seed_depends_only_on_case_and_step(self):
        for case_index in range(20):
            for step_number in range(1, 9):
                seeds = {agent.step_seed(42, case_index, step_number)
                         for _rag, _temperature in agent.CONDITIONS}
                self.assertEqual(len(seeds), 1)
                self.assertEqual(seeds.pop(), 42 + case_index * 100 + step_number)
        all_seeds = [agent.step_seed(42, case_index, step_number)
                     for case_index in range(20) for step_number in range(1, 9)]
        self.assertEqual(len(set(all_seeds)), 160)

    def test_plan_has_120_unique_condition_case_pairs(self):
        cases = agent.benchmark_cases(seed=42)
        plan = [(rag, temperature, case["case_id"])
                for rag, temperature in agent.CONDITIONS
                for case in cases]
        self.assertEqual(len(plan), 120)
        self.assertEqual(len(set(plan)), 120)


class RecordTests(unittest.TestCase):
    def sample_game(self):
        initial = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")
        replies = iter(["R'", "U'"])
        return agent.play_game(initial, 0.5, seed=42, rag=True,
                               examples=agent.load_examples(), difficulty=2,
                               ask=lambda *args, **kwargs: next(replies))

    def sample_info(self):
        return {"model": "qwen2.5:3b", "model_version": "abc123",
                "ollama_version": "0.40.22"}

    def test_record_has_all_reproduction_fields(self):
        game = self.sample_game()
        case = {"case_id": "case-07", "state": game["initial_state"], "distance": 2}
        record = agent.make_record(game, case, self.sample_info(), 42, "casos", "corpus")
        required = {"case_id", "initial_state", "difficulty", "model",
                    "model_version", "ollama_version", "rag", "temperature",
                    "seed", "seeds", "retrievals", "moves", "states",
                    "history", "repetitions", "status", "total_moves",
                    "extra_moves", "limit"}
        self.assertTrue(required <= set(record))
        self.assertEqual(record["case_id"], "case-07")
        self.assertEqual(record["difficulty"], 2)
        self.assertEqual(record["model"], "qwen2.5:3b")
        self.assertEqual(record["model_version"], "abc123")
        self.assertIs(record["rag"], True)
        self.assertEqual(record["temperature"], 0.5)
        self.assertEqual(record["seed"], 42)
        self.assertEqual(record["seeds"], game["seeds"])
        self.assertEqual(record["limit"], 8)
        self.assertEqual(record["status"], "solved")
        self.assertEqual(record["total_moves"], 2)
        self.assertEqual(record["extra_moves"], 0)
        self.assertEqual(len(record["retrievals"]), 2)
        json.dumps(record)

    def test_write_record_appends_one_json_line_per_game(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            game = self.sample_game()
            case = {"case_id": "case-01", "state": game["initial_state"], "distance": 2}
            record = agent.make_record(game, case, self.sample_info(), 42, "c", "r")
            agent.write_record(path, record)
            agent.write_record(path, record)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), record)
            self.assertEqual(json.loads(lines[1]), record)

    def test_fingerprints_are_stable(self):
        cases = agent.benchmark_cases(seed=42)
        self.assertEqual(agent.cases_fingerprint(cases), agent.cases_fingerprint(cases))
        self.assertNotEqual(agent.cases_fingerprint(cases),
                            agent.cases_fingerprint(cases[:-1]))
        self.assertEqual(agent.corpus_fingerprint(),
                         agent.corpus_fingerprint(ROOT / "RAG.md"))
        self.assertEqual(len(agent.corpus_fingerprint()), 64)

    def test_service_info_reads_tags_and_version(self):
        responses = [
            FakeResponse({"models": [{"name": "qwen2.5:3b", "digest": "sha256:xyz"}]}),
            FakeResponse({"version": "0.40.22"}),
        ]
        with mock.patch("agent.urllib.request.urlopen", side_effect=responses):
            info = agent.service_info()
        self.assertEqual(info, {"model": "qwen2.5:3b",
                                "model_version": "sha256:xyz",
                                "ollama_version": "0.40.22"})

    def test_service_info_reports_missing_model(self):
        responses = [FakeResponse({"models": [{"name": "outro", "digest": "d"}]}),
                     FakeResponse({"version": "1"})]
        with mock.patch("agent.urllib.request.urlopen", side_effect=responses):
            with self.assertRaises(agent.OllamaModelError):
                agent.service_info()


class BenchmarkRunnerTests(unittest.TestCase):
    INFO = {"model": "qwen2.5:3b", "model_version": "sha256:abc",
            "ollama_version": "0.40.22"}

    def test_batch_writes_each_game_and_reports_progress(self):
        import tempfile
        events = []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            result = agent.run_benchmark(
                path, seed=42, info=self.INFO,
                ask=lambda *args, **kwargs: "?",
                progress=lambda done, total, record: events.append((done, total, record["case_id"])))
            self.assertIsNone(result["error"])
            self.assertEqual(result["done"], 120)
            self.assertEqual(result["total"], 120)
            self.assertEqual(len(events), 120)
            self.assertEqual(events[0][:2], (1, 120))
            self.assertEqual(events[-1][:2], (120, 120))
            self.assertEqual(len(agent.load_records(path)), 120)

    def test_interrupted_batch_keeps_finished_games_and_resumes(self):
        import tempfile
        calls = {"count": 0}

        def flaky(prompt, **kwargs):
            calls["count"] += 1
            if calls["count"] > 4:
                raise agent.OllamaConnectionError("caiu no meio")
            return "?"

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            first = agent.run_benchmark(path, seed=42, info=self.INFO, ask=flaky)
            self.assertIsInstance(first["error"], agent.OllamaConnectionError)
            self.assertEqual(first["done"], 4)
            self.assertEqual(len(agent.load_records(path)), 4)
            for record in agent.load_records(path):
                self.assertEqual(record["status"], "invalid_response")
            resumed_events = []
            second = agent.run_benchmark(
                path, seed=42, resume=True, info=self.INFO,
                ask=lambda *args, **kwargs: "?",
                progress=lambda done, total, record: resumed_events.append(done))
            self.assertIsNone(second["error"])
            self.assertEqual(second["done"], 120)
            self.assertEqual(resumed_events[0], 5)
            self.assertEqual(resumed_events[-1], 120)
            records = agent.load_records(path)
            self.assertEqual(len(records), 120)
            keys = [agent.record_key(record) for record in records]
            self.assertEqual(len(set(keys)), 120)

    def test_existing_output_requires_resume(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                agent.run_benchmark(path, seed=42, info=self.INFO,
                                    ask=lambda *args, **kwargs: "?")


class BenchmarkResumeTests(unittest.TestCase):
    INFO = {"model": "qwen2.5:3b", "model_version": "sha256:abc",
            "ollama_version": "0.40.22"}

    def test_full_batch_has_all_120_unique_combinations(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            result = agent.run_benchmark(path, seed=42, info=self.INFO,
                                         ask=lambda *args, **kwargs: "?")
            records = result["records"]
            keys = {agent.record_key(record) for record in records}
            cases = agent.benchmark_cases(seed=42)
            expected = {(case["case_id"], rag, round(float(temperature), 6))
                        for case in cases for rag, temperature in agent.CONDITIONS}
            self.assertEqual(len(records), 120)
            self.assertEqual(keys, expected)
            self.assertEqual(len(keys), 120)

    def test_same_case_and_step_share_seeds_between_conditions(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            result = agent.run_benchmark(path, seed=42, info=self.INFO,
                                         ask=lambda *args, **kwargs: "?")
            by_case = {}
            for record in result["records"]:
                by_case.setdefault(record["case_id"], []).append(record)
            for case_id, records in by_case.items():
                self.assertEqual(len(records), 6)
                seeds = {tuple(record["seeds"]) for record in records}
                self.assertEqual(len(seeds), 1)
                case_index = int(case_id.split("-")[1]) - 1
                self.assertEqual(seeds.pop(), (42 + case_index * 100 + 1,))

    def test_resume_on_complete_file_does_nothing_and_stays_unique(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            agent.run_benchmark(path, seed=42, info=self.INFO,
                                ask=lambda *args, **kwargs: "?")
            before = path.read_text(encoding="utf-8")

            def must_not_ask(*args, **kwargs):
                raise AssertionError("não deveria chamar o modelo")

            events = []
            result = agent.run_benchmark(
                path, seed=42, resume=True, info=self.INFO,
                ask=must_not_ask,
                progress=lambda *args: events.append(args))
            self.assertEqual(result["done"], 120)
            self.assertEqual(events, [])
            self.assertEqual(path.read_text(encoding="utf-8"), before)

    def test_resume_from_partial_file_completes_without_duplicates(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            agent.run_benchmark(path, seed=42, info=self.INFO,
                                ask=lambda *args, **kwargs: "?")
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[:17]) + "\n", encoding="utf-8")
            result = agent.run_benchmark(path, seed=42, resume=True,
                                         info=self.INFO,
                                         ask=lambda *args, **kwargs: "?")
            records = agent.load_records(path)
            self.assertEqual(len(records), 120)
            self.assertEqual(result["done"], 120)
            keys = [agent.record_key(record) for record in records]
            self.assertEqual(len(keys), len(set(keys)))

    def test_resume_refuses_mixed_or_duplicated_records(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            first = agent.run_benchmark(path, seed=42, info=self.INFO,
                                        ask=lambda *args, **kwargs: "?")
            good = first["records"][0]
            bad_cases = [
                dict(good, model_version="outro-modelo"),
                dict(good, seed=7),
                dict(good, cases_sha256="outro"),
                dict(good, temperature=0.75),
                dict(good, difficulty=3),
                dict(good, initial_state=cube.SOLVED),
                dict(good, limit=9),
            ]
            for bad in bad_cases:
                path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError, msg=str(bad.get("temperature"))):
                    agent.run_benchmark(path, seed=42, resume=True,
                                        info=self.INFO,
                                        ask=lambda *args, **kwargs: "?")
                self.assertEqual(len(agent.load_records(path)), 1)
            duplicate = json.dumps(good) + "\n" + json.dumps(good) + "\n"
            path.write_text(duplicate, encoding="utf-8")
            with self.assertRaises(ValueError):
                agent.run_benchmark(path, seed=42, resume=True,
                                    info=self.INFO,
                                    ask=lambda *args, **kwargs: "?")


def synthetic_record(rag, temperature, status="solved", moves=2, difficulty=1,
                     repetitions=0):
    return {
        "rag": rag, "temperature": temperature, "status": status,
        "total_moves": moves, "difficulty": difficulty,
        "repetitions": repetitions, "case_id": "case-01",
    }


class SummaryStatsTests(unittest.TestCase):
    def test_condition_rates_repetitions_invalid_and_averages(self):
        records = [
            synthetic_record(False, 0.5, "solved", moves=2, difficulty=1, repetitions=0),
            synthetic_record(False, 0.5, "solved", moves=4, difficulty=2, repetitions=1),
            synthetic_record(False, 0.5, "invalid_response", moves=1, difficulty=3,
                             repetitions=2),
        ]
        stats = cuboeval.condition_stats(records)
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["solved"], 2)
        self.assertAlmostEqual(stats["solved_pct"], 66.6666667, places=5)
        self.assertEqual(stats["repeated_games"], 2)
        self.assertAlmostEqual(stats["repeated_pct"], 66.6666667, places=5)
        self.assertEqual(stats["invalid"], 1)
        self.assertAlmostEqual(stats["mean_moves"], 3.0)
        self.assertAlmostEqual(stats["mean_extra"], 1.5)

    def test_condition_without_wins_has_no_means_but_rates_are_defined(self):
        stats = cuboeval.condition_stats([
            synthetic_record(True, 0.0, "invalid_response", moves=0, difficulty=1),
            synthetic_record(True, 0.0, "move_limit", moves=8, difficulty=2,
                             repetitions=3),
        ])
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["solved"], 0)
        self.assertEqual(stats["solved_pct"], 0.0)
        self.assertEqual(stats["repeated_games"], 1)
        self.assertEqual(stats["invalid"], 1)
        self.assertIsNone(stats["mean_moves"])
        self.assertIsNone(stats["mean_extra"])

    def test_empty_condition_has_no_percentages_or_means(self):
        stats = cuboeval.condition_stats([])
        self.assertEqual(stats["total"], 0)
        self.assertEqual(stats["solved"], 0)
        self.assertIsNone(stats["solved_pct"])
        self.assertIsNone(stats["repeated_pct"])
        self.assertIsNone(stats["mean_moves"])
        self.assertIsNone(stats["mean_extra"])

    def test_summary_contains_all_six_conditions(self):
        records = [synthetic_record(True, 0.5, moves=2, difficulty=1),
                   synthetic_record(True, 0.5, "invalid_response", moves=0, difficulty=1)]
        summary = cuboeval.summarize(records)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(len(summary["conditions"]), 6)
        self.assertEqual([(row["rag"], row["temperature"])
                          for row in summary["conditions"]],
                         list(agent.CONDITIONS))
        on_half = [row for row in summary["conditions"]
                   if row["rag"] and row["temperature"] == 0.5][0]
        self.assertEqual(on_half["total"], 2)
        self.assertEqual(on_half["solved"], 1)
        self.assertAlmostEqual(on_half["solved_pct"], 50.0)
        off_half = [row for row in summary["conditions"]
                    if not row["rag"] and row["temperature"] == 0.5][0]
        self.assertEqual(off_half["total"], 0)
        self.assertIsNone(off_half["solved_pct"])


class RagEffectAndDifficultyTests(unittest.TestCase):
    def test_rag_delta_in_percentage_points_by_temperature(self):
        records = [
            synthetic_record(False, 0.0, moves=2), synthetic_record(False, 0.0, moves=3),
            synthetic_record(True, 0.0, moves=2),
            synthetic_record(False, 0.5, moves=2), synthetic_record(False, 0.5, moves=2),
            synthetic_record(True, 0.5, moves=2), synthetic_record(True, 0.5, moves=2),
            synthetic_record(True, 0.5, moves=2), synthetic_record(True, 0.5, moves=2),
            synthetic_record(True, 1.0, "invalid_response", moves=0),
        ]
        summary = cuboeval.summarize(records)
        comparisons = summary["comparisons"]
        self.assertEqual([item["temperature"] for item in comparisons],
                         [0.0, 0.5, 1.0])
        zero = comparisons[0]
        self.assertAlmostEqual(zero["without_pct"], 100.0)
        self.assertAlmostEqual(zero["with_pct"], 100.0)
        self.assertAlmostEqual(zero["delta_pp"], 0.0)
        half = comparisons[1]
        self.assertAlmostEqual(half["without_pct"], 100.0)
        self.assertAlmostEqual(half["with_pct"], 100.0)
        self.assertAlmostEqual(half["delta_pp"], 0.0)
        one = comparisons[2]
        self.assertIsNone(one["without_pct"])
        self.assertAlmostEqual(one["with_pct"], 0.0)
        self.assertIsNone(one["delta_pp"])

    def test_negative_rag_effect_is_reported_in_points(self):
        records = [
            synthetic_record(False, 0.5, moves=2), synthetic_record(False, 0.5, moves=2),
            synthetic_record(False, 0.5, moves=2), synthetic_record(False, 0.5, moves=2),
            synthetic_record(True, 0.5, moves=2), synthetic_record(True, 0.5, moves=2),
            synthetic_record(True, 0.5, "move_limit", moves=8),
            synthetic_record(True, 0.5, "invalid_response", moves=0),
        ]
        summary = cuboeval.summarize(records)
        half = [item for item in summary["comparisons"]
                if item["temperature"] == 0.5][0]
        self.assertAlmostEqual(half["delta_pp"], -50.0)

    def test_hits_by_initial_distance_per_condition_and_overall(self):
        records = [
            synthetic_record(False, 0.5, "solved", moves=1, difficulty=1),
            synthetic_record(False, 0.5, "solved", moves=2, difficulty=1),
            synthetic_record(False, 0.5, "invalid_response", moves=0, difficulty=1),
            synthetic_record(False, 0.5, "move_limit", moves=8, difficulty=2),
            synthetic_record(True, 0.0, "solved", moves=3, difficulty=3),
        ]
        summary = cuboeval.summarize(records)
        off_half = [row for row in summary["conditions"]
                    if not row["rag"] and row["temperature"] == 0.5][0]
        self.assertEqual(off_half["by_difficulty"][1], {"total": 3, "solved": 2})
        self.assertEqual(off_half["by_difficulty"][2], {"total": 1, "solved": 0})
        self.assertEqual(off_half["by_difficulty"][3], {"total": 0, "solved": 0})
        self.assertEqual(summary["by_difficulty"][1], {"total": 3, "solved": 2})
        self.assertEqual(summary["by_difficulty"][2], {"total": 1, "solved": 0})
        self.assertEqual(summary["by_difficulty"][3], {"total": 1, "solved": 1})


class DenominatorTests(unittest.TestCase):
    def test_zero_wins_display_dashes_for_means_but_rates_keep_denominator(self):
        records = [
            synthetic_record(False, 0.0, "move_limit", moves=8, difficulty=1),
            synthetic_record(True, 0.0, "move_limit", moves=8, difficulty=1),
            synthetic_record(False, 0.0, "invalid_response", moves=0, difficulty=1),
            synthetic_record(True, 0.0, "move_limit", moves=8, difficulty=1),
        ]
        summary = cuboeval.summarize(records)
        off = [row for row in summary["conditions"]
               if not row["rag"] and row["temperature"] == 0.0][0]
        on = [row for row in summary["conditions"]
              if row["rag"] and row["temperature"] == 0.0][0]
        self.assertEqual(off["total"], 2)
        self.assertEqual(off["solved"], 0)
        self.assertEqual(off["solved_pct"], 0.0)
        self.assertIsNone(off["mean_moves"])
        self.assertIsNone(off["mean_extra"])
        self.assertEqual(cuboeval.fmt_percent(off["solved"], off["total"]), "0.0%")
        self.assertEqual(cuboeval.fmt_number(off["mean_moves"]), cuboeval.DASH)
        self.assertEqual(cuboeval.fmt_number(on["mean_extra"]), cuboeval.DASH)
        comparison = summary["comparisons"][0]
        self.assertEqual(comparison["delta_pp"], 0.0)
        self.assertEqual(cuboeval.fmt_delta(comparison["delta_pp"]), "0.0 p.p.")

    def test_empty_denominator_displays_dash(self):
        self.assertEqual(cuboeval.fmt_percent(0, 0), cuboeval.DASH)
        self.assertEqual(cuboeval.fmt_fraction(0, 0), cuboeval.DASH)
        self.assertEqual(cuboeval.fmt_delta(None), cuboeval.DASH)
        self.assertEqual(cuboeval.fmt_percent(1, 3), "33.3%")
        self.assertEqual(cuboeval.fmt_fraction(2, 7), "2/7")
        self.assertEqual(cuboeval.fmt_number(2.25), "2.2")
        self.assertEqual(cuboeval.fmt_delta(12.5), "+12.5 p.p.")
        self.assertEqual(cuboeval.fmt_delta(-5.0), "-5.0 p.p.")

    def test_service_errors_do_not_become_model_losses(self):
        import tempfile
        info = {"model": "qwen2.5:3b", "model_version": "sha256:abc",
                "ollama_version": "0.40.22"}
        for error_factory in (
            lambda: agent.OllamaConnectionError("fora do ar"),
            lambda: agent.OllamaModelError("modelo ausente"),
            lambda: agent.OllamaResponseError("json inválido"),
        ):
            calls = {"count": 0}

            def flaky(prompt, _factory=error_factory, **kwargs):
                calls["count"] += 1
                if calls["count"] > 2:
                    raise _factory()
                return "?"

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "results.jsonl"
                result = agent.run_benchmark(path, seed=42, info=info, ask=flaky)
                self.assertIsInstance(result["error"], agent.OllamaError)
                self.assertEqual(result["done"], 2)
                records = agent.load_records(path)
                self.assertEqual(len(records), 2)
                statuses = {record["status"] for record in records}
                self.assertEqual(statuses, {"invalid_response"})
                summary = cuboeval.summarize(records)
                self.assertEqual(summary["total"], 2)
                self.assertEqual(sum(row["total"] for row in summary["conditions"]), 2)

    def test_partial_batch_uses_real_counts_as_denominators(self):
        import tempfile
        info = {"model": "qwen2.5:3b", "model_version": "sha256:abc",
                "ollama_version": "0.40.22"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            result = agent.run_benchmark(path, seed=42, info=info,
                                         ask=lambda *args, **kwargs: "?")
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[:17]) + "\n", encoding="utf-8")
            records = agent.load_records(path)
            summary = cuboeval.summarize(records)
            self.assertEqual(summary["total"], 17)
            self.assertEqual(sum(row["total"] for row in summary["conditions"]), 17)
            for row in summary["conditions"]:
                if row["total"] == 0:
                    self.assertIsNone(row["solved_pct"])
                    self.assertEqual(cuboeval.fmt_percent(row["solved"], 0),
                                     cuboeval.DASH)
                else:
                    self.assertLessEqual(row["total"], 20)
            self.assertEqual(summary["by_difficulty"][1]["total"] +
                             summary["by_difficulty"][2]["total"] +
                             summary["by_difficulty"][3]["total"], 17)
            missing = [item for item in summary["comparisons"]
                       if item["delta_pp"] is None]
            self.assertTrue(missing)


class PlainCubeDrawingTests(unittest.TestCase):
    def test_solved_cube_is_a_cross_of_six_faces(self):
        expected = "\n".join([
            "      U",
            "     W W",
            "     W W",
            " L    F    R    B",
            "O O  G G  R R  B B",
            "O O  G G  R R  B B",
            "      D",
            "     Y Y",
            "     Y Y",
        ])
        self.assertEqual(cuboeval.render_cube(cube.SOLVED), expected)

    def test_labels_and_sticker_columns_stay_aligned(self):
        lines = cuboeval.render_cube(cube.SOLVED).splitlines()
        self.assertEqual(len(lines), 9)
        self.assertEqual(lines[0][6], "U")
        self.assertEqual(lines[6][6], "D")
        for index, letter in zip((1, 6, 11, 16), "LFRB"):
            self.assertEqual(lines[3][index], letter)
        for index in (0, 2, 5, 7, 10, 12, 15, 17):
            self.assertEqual(lines[4][index] not in " ", True)
            self.assertEqual(lines[5][index] not in " ", True)

    def test_faces_are_read_from_the_right_slots(self):
        query = "WWYY OROR GGGG WWYY OROR BBBB"
        lines = cuboeval.render_cube(query).splitlines()
        self.assertEqual(lines[1], "     W W")
        self.assertEqual(lines[2], "     Y Y")
        self.assertEqual(lines[4], "O R  G G  O R  B B")
        self.assertEqual(lines[5], "O R  G G  O R  B B")
        self.assertEqual(lines[7], "     W W")
        self.assertEqual(lines[8], "     Y Y")

    def test_invalid_state_is_rejected(self):
        with self.assertRaises(ValueError):
            cuboeval.render_cube("curto")


class TerminalColorTests(unittest.TestCase):
    class Stream:
        def __init__(self, tty):
            self.tty = tty

        def isatty(self):
            return self.tty

    def test_color_needs_a_terminal_and_no_no_color(self):
        self.assertTrue(cuboeval.use_color(self.Stream(True), {}))
        self.assertFalse(cuboeval.use_color(self.Stream(False), {}))
        self.assertFalse(cuboeval.use_color(self.Stream(True), {"NO_COLOR": "1"}))
        self.assertFalse(cuboeval.use_color(self.Stream(True), {"NO_COLOR": ""}))

    def test_plain_output_survives_redirection_and_no_color(self):
        plain = cuboeval.render_cube(cube.SOLVED)
        redirected = cuboeval.draw_cube(cube.SOLVED, stream=self.Stream(False), env={})
        disabled = cuboeval.draw_cube(cube.SOLVED, stream=self.Stream(True),
                                      env={"NO_COLOR": "1"})
        self.assertEqual(redirected, plain)
        self.assertEqual(disabled, plain)
        self.assertNotIn("\033[", redirected)

    def test_colored_output_uses_blocks_for_all_six_colors(self):
        colored = cuboeval.draw_cube(cube.SOLVED, stream=self.Stream(True), env={})
        for color in cube.COLORS:
            self.assertIn(cuboeval.COLOR_CODES[color], colored)
        self.assertIn(cuboeval.BLOCK, colored)
        self.assertIn(cuboeval.RESET, colored)
        self.assertNotIn("\n     W W", colored)
        self.assertEqual(len(colored.splitlines()), 9)
        self.assertEqual(len({cuboeval.COLOR_CODES[color] for color in cube.COLORS}), 6)

    def test_auto_draw_uses_colors_only_on_tty(self):
        colored = cuboeval.draw_cube(cube.SOLVED, stream=self.Stream(True), env={})
        plain = cuboeval.draw_cube(cube.SOLVED, stream=self.Stream(True),
                                   env={"NO_COLOR": "1"})
        self.assertIn("\033[", colored)
        self.assertNotIn("\033[", plain)


class TwoCubeDrawingTests(unittest.TestCase):
    CURRENT = "WGBYORORYGYGGWYBORORWBWB"

    def test_wide_terminal_shows_both_cubes_side_by_side(self):
        text = cuboeval.render_pair(cube.SOLVED, self.CURRENT, color=False, width=80)
        lines = text.splitlines()
        left = cuboeval.render_cube(cube.SOLVED).splitlines()
        right = cuboeval.render_cube(self.CURRENT).splitlines()
        self.assertEqual(len(lines), 10)
        self.assertIn("inicial", lines[0])
        self.assertIn("atual", lines[0])
        self.assertLess(lines[0].index("inicial"), lines[0].index("atual"))
        box = max(len(line) for line in left + right)
        for index, (left_line, right_line) in enumerate(zip(left, right), start=1):
            self.assertEqual(len(lines[index]),
                             box + cuboeval.PAIR_GAP + len(right_line))
            self.assertTrue(lines[index].startswith(left_line.rstrip().ljust(box)))
            self.assertTrue(lines[index].endswith(right_line))
        self.assertNotEqual(left, right)

    def test_narrow_terminal_stacks_the_cubes(self):
        text = cuboeval.render_pair(cube.SOLVED, self.CURRENT, color=False, width=30)
        lines = text.splitlines()
        left = cuboeval.render_cube(cube.SOLVED).splitlines()
        right = cuboeval.render_cube(self.CURRENT).splitlines()
        self.assertEqual(len(lines), 20)
        self.assertEqual(lines[0], "inicial")
        self.assertEqual(lines[1:10], left)
        self.assertEqual(lines[10], "atual")
        self.assertEqual(lines[11:20], right)

    def test_colored_pair_keeps_the_same_display_width(self):
        text = cuboeval.render_pair(cube.SOLVED, self.CURRENT, color=True, width=80)
        for line in text.splitlines():
            self.assertLessEqual(cuboeval.visible_width(line), 20 + 4 + 20)
        self.assertIn("\033[", text)


class LiveScreenTests(unittest.TestCase):
    INITIAL = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")

    def test_live_screen_shows_game_data_and_last_three_moves(self):
        current = cube.apply_move(self.INITIAL, "U")
        retrieved = [{"number": 7, "score": 7}, {"number": 9, "score": 6}]
        screen = cuboeval.render_live_screen(
            self.INITIAL, current, model="qwen2.5:3b", temperature=0.5,
            seed=42, rag=True, retrieved=retrieved,
            moves=["U", "R'", "F2", "R'"], step=4, repetitions=2,
            message="jogada 4: R'", color=False, width=80)
        for expected in (
            "CUBO 2×2 · você escolhe, o Qwen joga",
            "modelo: qwen2.5:3b", "temperatura: 0.5", "semente: 42",
            "RAG: ligado", "exemplos recuperados: #7 (7 pts), #9 (6 pts)",
            "giro atual: R'", "giros: 4/8", "repetições: 2",
            "últimas jogadas: R' F2 R'", "inicial", "atual", "jogada 4: R'",
        ):
            self.assertIn(expected, screen)
        self.assertEqual(screen.splitlines()[-2], "últimas jogadas: R' F2 R'")

    def test_live_screen_without_rag_or_examples_uses_dash(self):
        screen = cuboeval.render_live_screen(
            self.INITIAL, self.INITIAL, temperature=1.0, seed=7, rag=False,
            width=80)
        self.assertIn("RAG: desligado", screen)
        self.assertIn("exemplos recuperados: —", screen)
        self.assertIn("giro atual: —", screen)
        self.assertIn("giros: 0/8", screen)
        self.assertIn("últimas jogadas: —", screen)

    def test_play_game_reports_each_step_to_callback(self):
        replies = iter(["R'", "R", "R'", "U'"])
        events = []
        result = agent.play_game(
            self.INITIAL, 0.0, seed=5, rag=True,
            examples=agent.load_examples(),
            ask=lambda *args, **kwargs: next(replies),
            on_step=events.append)
        self.assertEqual(len(events), 4)
        for index, event in enumerate(events, start=1):
            self.assertEqual(event["step"], index)
            self.assertEqual(event["moves"], result["moves"][:index])
            self.assertEqual(event["state"], result["states"][index])
            self.assertEqual(event["initial_state"], self.INITIAL)
            self.assertEqual(event["temperature"], 0.0)
            self.assertEqual(event["seed"], 5)
            self.assertIs(event["rag"], True)
            self.assertEqual(event["model"], "qwen2.5:3b")
            self.assertEqual(len(event["retrieved"]), 2)
        self.assertEqual(events[-1]["status"], "solved")
        self.assertEqual(events[-1]["repetitions"], 2)

    def test_invalid_reply_does_not_emit_a_step_event(self):
        events = []
        agent.play_game(self.INITIAL, 0.0, seed=5, ask=lambda *a, **k: "R.",
                        on_step=events.append)
        self.assertEqual(events, [])

    def test_run_live_game_prints_initial_and_one_screen_per_move(self):
        import io
        stream = io.StringIO()
        replies = iter(["R'", "U'"])
        game = cuboeval.run_live_game(
            self.INITIAL, 0.5, seed=42, rag=False,
            ask=lambda *args, **kwargs: next(replies),
            stream=stream, width=80)
        output = stream.getvalue()
        self.assertEqual(game["status"], "solved")
        self.assertEqual(output.count("CUBO 2×2 · você escolhe, o Qwen joga"), 3)
        self.assertIn("jogada 1: R'", output)
        self.assertIn("jogada 2: U'", output)
        self.assertIn("últimas jogadas: R' U'", output)
        self.assertNotIn("\033[2J", output)
        self.assertNotIn("\033[91m", output)
        self.assertIn("     W W", output)


class FinalScreenTests(unittest.TestCase):
    INITIAL = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")

    def solved_game(self, replies, difficulty=2):
        iterator = iter(replies)
        return agent.play_game(
            self.INITIAL, 0.5, seed=42, rag=True,
            examples=agent.load_examples(), difficulty=difficulty,
            ask=lambda *args, **kwargs: next(iterator))

    def test_final_screen_shows_sequence_minimum_used_repetitions_validation(self):
        game = self.solved_game(["R'", "U'"])
        screen = cuboeval.render_final_screen(game, color=False, width=80)
        for expected in (
            "partida final", "modelo: qwen2.5:3b", "temperatura: 0.5",
            "semente: 42", "RAG: ligado", "exemplos recuperados: #3 (8 pts), #6 (8 pts)",
            "sequência completa: R' U'", "mínimo: 2 giro(s)",
            "usados: 2", "extras: 0", "repetiu: 0 vez(es)",
            "cubo resolvido: sim (o Python confirmou)",
            "validação: todos os giros eram válidos e o cubo ficou resolvido",
            "motivo do fim: o cubo foi resolvido",
        ):
            self.assertIn(expected, screen)
        self.assertIn("inicial", screen)
        self.assertIn("atual", screen)

    def test_final_screen_with_cycles_reports_extra_moves_and_repetitions(self):
        game = self.solved_game(["R'", "R", "R'", "U'"])
        screen = cuboeval.render_final_screen(game, color=False, width=80)
        self.assertIn("sequência completa: R' R R' U'", screen)
        self.assertIn("mínimo: 2 giro(s)", screen)
        self.assertIn("usados: 4", screen)
        self.assertIn("extras: 2", screen)
        self.assertIn("repetiu: 2 vez(es)", screen)
        self.assertIn("cubo resolvido: sim", screen)

    def test_unsolved_limit_never_claims_a_solved_cube(self):
        game = agent.play_game(self.INITIAL, 0.0, seed=1, difficulty=2,
                               ask=lambda *args, **kwargs: "U")
        screen = cuboeval.render_final_screen(game, color=False, width=80)
        self.assertEqual(game["status"], "move_limit")
        self.assertIn("sequência completa: U U U U U U U U", screen)
        self.assertIn("mínimo: 2 giro(s)", screen)
        self.assertIn("usados: 8", screen)
        self.assertIn("extras: —", screen)
        self.assertIn("cubo resolvido: não", screen)
        self.assertNotIn("cubo resolvido: sim", screen)
        self.assertIn("validação: os 8 giros eram válidos, mas o cubo não ficou resolvido", screen)
        self.assertIn("motivo do fim: acabaram os 8 giros", screen)

    def test_invalid_response_final_screen_explains_the_stop(self):
        game = agent.play_game(self.INITIAL, 0.0, seed=1, difficulty=2,
                               ask=lambda *args, **kwargs: "R.")
        screen = cuboeval.render_final_screen(game, color=False, width=80)
        self.assertIn("sequência completa: —", screen)
        self.assertIn("usados: 0", screen)
        self.assertIn("cubo resolvido: não", screen)
        self.assertIn("resposta inválida", screen)
        self.assertIn("motivo do fim: o modelo não devolveu um giro válido", screen)

    def test_solved_line_requires_simulator_confirmation(self):
        game = self.solved_game(["R'", "U'"])
        forged = dict(game, status="solved", states=[self.INITIAL, self.INITIAL],
                      moves=["R'"], total_moves=1)
        screen = cuboeval.render_final_screen(forged, color=False, width=80)
        self.assertIn("cubo resolvido: não", screen)

    def test_run_game_screen_ends_with_the_final_screen(self):
        import io
        stream = io.StringIO()
        replies = iter(["R'", "U'"])
        game = cuboeval.run_game_screen(
            self.INITIAL, 0.5, seed=42, rag=False, difficulty=2,
            ask=lambda *args, **kwargs: next(replies),
            stream=stream, width=80)
        output = stream.getvalue()
        self.assertEqual(game["status"], "solved")
        self.assertEqual(output.count("CUBO 2×2 · você escolhe, o Qwen joga"), 4)
        self.assertEqual(output.count("partida final"), 1)
        self.assertTrue(output.rstrip().endswith(
            "motivo do fim: o cubo foi resolvido"))
        self.assertNotIn("\033[2J", output)


class CommandLineTests(unittest.TestCase):
    def test_parser_accepts_the_documented_direct_forms(self):
        parser = cuboeval.build_parser()
        args = parser.parse_args(["--difficulty", "2", "--rag", "on",
                                  "--temperature", "0,5", "--seed", "42"])
        self.assertEqual(args.difficulty, 2)
        self.assertEqual(args.rag, "on")
        self.assertEqual(args.temperature, 0.5)
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.attempts, 1)
        self.assertFalse(args.benchmark)
        other = parser.parse_args(["--rag", "off", "--temperature", "0.5"])
        self.assertEqual(other.rag, "off")
        self.assertEqual(other.temperature, 0.5)
        self.assertEqual(other.seed, 42)

    def test_parser_rejects_bad_values(self):
        parser = cuboeval.build_parser()
        bad = [
            ["--difficulty", "0"], ["--difficulty", "4"],
            ["--rag", "talvez"], ["--temperature", "1,5"],
            ["--temperature", "-0.1"], ["--temperature", "abc"],
            ["--temperature", "nan"], ["--seed", "-1"], ["--seed", "abc"],
            ["--attempts", "6"],
        ]
        for argv in bad:
            with self.assertRaises(SystemExit, msg=str(argv)) as caught:
                parser.parse_args(argv)
            self.assertEqual(caught.exception.code, 2)

    def test_help_is_in_portuguese_and_covers_options(self):
        import io
        import contextlib
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as caught:
                cuboeval.main(["--help"])
        self.assertEqual(caught.exception.code, 0)
        text = output.getvalue()
        for expected in ("uso:", "cuboeval", "--difficulty", "--rag",
                         "--temperature", "--seed", "--benchmark", "--resume",
                         "opções"):
            self.assertIn(expected, text.lower())

    def test_resume_requires_benchmark(self):
        import contextlib
        import io
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as caught:
                cuboeval.main(["--resume"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--benchmark", err.getvalue())

    def test_state_for_difficulty_is_reproducible_and_has_right_distance(self):
        distances = cube.bfs_distances(3)
        for difficulty in (1, 2, 3):
            first = cuboeval.state_for_difficulty(difficulty, 42)
            second = cuboeval.state_for_difficulty(difficulty, 42)
            self.assertEqual(first, second)
            self.assertEqual(distances[first], difficulty)
            self.assertTrue(cube.validate_state(first))

    def test_direct_run_needs_no_questions_for_rag_on_and_off(self):
        import io
        parser = cuboeval.build_parser()
        initial = cuboeval.state_for_difficulty(1, 42)
        solve = next(move for move in cube.MOVES
                     if cube.is_solved(cube.apply_move(initial, move)))
        for rag_value in ("on", "off"):
            args = parser.parse_args(["--difficulty", "1", "--rag", rag_value,
                                      "--temperature", "0.5", "--seed", "42"])
            stream = io.StringIO()
            games = cuboeval.execute_direct(
                args, ask=lambda *a, **k: solve, stream=stream)
            output = stream.getvalue()
            self.assertEqual(len(games), 1)
            self.assertEqual(games[0]["status"], "solved")
            self.assertIn("partida final", output)
            self.assertIn("cubo resolvido: sim", output)
            self.assertIn("motivo do fim: o cubo foi resolvido", output)
            self.assertIn("RAG: " + ("ligado" if rag_value == "on" else "desligado"),
                          output)
            if rag_value == "on":
                self.assertIn("exemplos recuperados: #", output)
            else:
                self.assertIn("exemplos recuperados: —", output)
            self.assertNotIn("?", output.split("exemplos recuperados:")[0])

    def test_direct_attempts_reuse_the_cube_and_shift_the_step_seeds(self):
        import io
        parser = cuboeval.build_parser()
        initial = cuboeval.state_for_difficulty(1, 42)
        solve = next(move for move in cube.MOVES
                     if cube.is_solved(cube.apply_move(initial, move)))
        seeds = []

        def fake_ask(prompt, **kwargs):
            seeds.append(kwargs["seed"])
            return solve

        args = parser.parse_args(["--difficulty", "1", "--attempts", "2",
                                  "--rag", "off", "--seed", "42"])
        stream = io.StringIO()
        games = cuboeval.execute_direct(args, ask=fake_ask, stream=stream)
        self.assertEqual(len(games), 2)
        self.assertEqual([game["initial_state"] for game in games],
                         [initial, initial])
        self.assertEqual(seeds, [43, 143])
        self.assertIn("tentativa 1/2", stream.getvalue())
        self.assertIn("tentativa 2/2", stream.getvalue())

    def test_service_failure_in_main_is_not_a_model_loss(self):
        import contextlib
        import io
        err = io.StringIO()
        with mock.patch("cuboeval.execute_direct",
                        side_effect=agent.OllamaConnectionError("fora do ar")):
            with contextlib.redirect_stderr(err):
                code = cuboeval.main(["--difficulty", "1", "--rag", "off"])
        self.assertEqual(code, 2)
        self.assertIn("falha do serviço", err.getvalue())


class MenuTests(unittest.TestCase):
    class Script:
        def __init__(self, answers):
            self.answers = iter(answers)
            self.prompts = []

        def __call__(self, prompt):
            self.prompts.append(prompt)
            try:
                return next(self.answers)
            except StopIteration:
                raise EOFError

    def test_menu_offers_partida_benchmark_and_sair(self):
        import io
        stream = io.StringIO()
        code = cuboeval.run_menu(input_func=self.Script(["3"]), stream=stream)
        output = stream.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("CUBO 2×2 · você escolhe, o Qwen joga", output)
        self.assertIn("1 — Partida", output)
        self.assertIn("2 — Benchmark", output)
        self.assertIn("3 — Sair", output)
        self.assertIn("até mais!", output)

    def test_partida_accepts_defaults_from_enter(self):
        import io
        stream = io.StringIO()
        script = self.Script(["1", "", "", "", "", "", "3"])
        code = cuboeval.run_menu(
            input_func=script, ask=lambda *a, **k: "?", stream=stream)
        output = stream.getvalue()
        self.assertEqual(code, 0)
        for prompt in ("dificuldade (1-3) [2]: ", "RAG (on/off) [on]: ",
                       "temperatura (0 a 1) [0.5]: ", "semente [42]: ",
                       "tentativas (1-5) [1]: "):
            self.assertIn(prompt, script.prompts)
        self.assertIn("temperatura: 0.5", output)
        self.assertIn("semente: 42", output)
        self.assertIn("RAG: ligado", output)
        self.assertIn("partida final", output)

    def test_invalid_entries_reprompt_and_accept_comma(self):
        import io
        stream = io.StringIO()
        seeds = []
        script = self.Script(["1", "9", "2", "talvez", "off", "1,5", "0,5",
                              "-3", "7", "9", "2", "3"])
        code = cuboeval.run_menu(
            input_func=script,
            ask=lambda prompt, **kwargs: (seeds.append(kwargs["seed"]), "?")[1],
            stream=stream)
        output = stream.getvalue()
        self.assertEqual(code, 0)
        for message in ("dificuldade inválida; use 1, 2 ou 3.",
                        "RAG inválido; use on ou off.",
                        "temperatura inválida; use um número entre 0 e 1.",
                        "semente inválida; use um inteiro maior ou igual a 0.",
                        "tentativas inválidas; use um inteiro de 1 a 5."):
            self.assertIn(message, output)
        self.assertIn("temperatura: 0.5", output)
        self.assertIn("semente: 7", output)
        self.assertIn("RAG: desligado", output)
        self.assertIn("tentativa 1/2", output)
        self.assertIn("tentativa 2/2", output)
        self.assertEqual(seeds, [8, 108])
        difficulty = output.count("dificuldade")
        self.assertGreaterEqual(difficulty, 1)

    def test_invalid_menu_choice_reprompts(self):
        import io
        stream = io.StringIO()
        code = cuboeval.run_menu(input_func=self.Script(["x", "3"]), stream=stream)
        self.assertEqual(code, 0)
        self.assertIn("opção inválida; digite 1, 2 ou 3.", stream.getvalue())

    def test_ctrl_c_and_eof_end_cleanly(self):
        import io
        for error in (KeyboardInterrupt, EOFError):
            def broken(prompt, _error=error):
                raise _error()
            stream = io.StringIO()
            code = cuboeval.run_menu(input_func=broken, stream=stream)
            self.assertEqual(code, 0)
            self.assertIn("cancelado.", stream.getvalue())

    def test_ctrl_c_during_model_call_ends_cleanly(self):
        import io
        stream = io.StringIO()

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt()

        code = cuboeval.run_menu(
            input_func=self.Script(["1", "1", "off", "0", "42", "1"]),
            ask=interrupted, stream=stream)
        self.assertEqual(code, 0)
        self.assertIn("cancelado.", stream.getvalue())

    def test_menu_benchmark_delegates_to_benchmark_runner(self):
        import io
        stream = io.StringIO()
        captured = {}

        def fake_benchmark(**kwargs):
            captured.update(kwargs)
            return {"done": 0, "total": 120, "records": [], "error": None}

        with mock.patch("cuboeval.execute_benchmark", side_effect=fake_benchmark):
            code = cuboeval.run_menu(
                input_func=self.Script(["2", "42", "saida.jsonl", "3"]),
                stream=stream)
        self.assertEqual(code, 0)
        self.assertEqual(captured["seed"], 42)
        self.assertEqual(captured["output"], "saida.jsonl")
        self.assertIs(captured["resume"], False)
        self.assertIn("Benchmark", stream.getvalue())

    def test_empty_argv_opens_the_menu(self):
        with mock.patch("cuboeval.run_menu", return_value=0) as menu:
            self.assertEqual(cuboeval.main([]), 0)
        menu.assert_called_once_with()


class BenchmarkOutputTests(unittest.TestCase):
    INFO = {"model": "qwen2.5:3b", "model_version": "sha256:abc",
            "ollama_version": "0.40.22"}

    def test_table_shows_rates_rag_effect_and_difficulty(self):
        records = [
            synthetic_record(False, 0.5, "solved", moves=2, difficulty=1),
            synthetic_record(False, 0.5, "solved", moves=4, difficulty=2,
                             repetitions=1),
            synthetic_record(True, 0.5, "invalid_response", moves=0, difficulty=1),
            synthetic_record(True, 0.5, "move_limit", moves=8, difficulty=1,
                             repetitions=2),
        ]
        table = cuboeval.render_benchmark_table(records)
        self.assertIn("efeito do RAG na solução", table)
        self.assertIn("acertos por distância inicial", table)
        self.assertIn("2/2 (100.0%)", table)
        self.assertIn("0/2 (0.0%)", table)
        self.assertIn("1/2", table)
        self.assertIn("T=0.5: -100.0 p.p.", table)
        self.assertIn("T=0.0: —", table)
        self.assertIn("T=1.0: —", table)
        self.assertIn("3.0", table)
        self.assertIn("1.5", table)
        self.assertIn("off T=0.5", table)
        self.assertIn("on T=0.5", table)
        self.assertIn("1: 1/1", table)
        self.assertIn("2: 1/1", table)
        self.assertIn("3: —", table)
        self.assertIn("—", table)
        self.assertNotIn("0/0", table)

    def test_complete_benchmark_prints_progress_table_and_count(self):
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            stream = io.StringIO()
            result = cuboeval.execute_benchmark(
                seed=42, output=path, ask=lambda *a, **k: "?",
                info=self.INFO, stream=stream)
            output = stream.getvalue()
            self.assertEqual(result["done"], 120)
            self.assertIsNone(result["error"])
            self.assertFalse(result["interrupted"])
            self.assertIn("120/120 partidas", output)
            self.assertIn("tabela do benchmark", output)
            self.assertIn("benchmark completo: 120/120 partidas.", output)
            self.assertNotIn("retome com:", output)

    def test_partial_benchmark_prints_real_count_and_resume_command(self):
        import io
        import tempfile
        calls = {"count": 0}

        def flaky(prompt, **kwargs):
            calls["count"] += 1
            if calls["count"] > 5:
                raise agent.OllamaConnectionError("caiu")
            return "?"

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "parcial.jsonl"
            stream = io.StringIO()
            result = cuboeval.execute_benchmark(
                seed=42, output=path, ask=flaky, info=self.INFO, stream=stream)
            output = stream.getvalue()
            self.assertEqual(result["done"], 5)
            self.assertIsInstance(result["error"], agent.OllamaConnectionError)
            self.assertIn("concluídas: 5/120", output)
            self.assertIn("registros: 5", output)
            self.assertIn("falha do serviço: caiu", output)
            self.assertIn(
                f"retome com: cuboeval --benchmark --seed 42 --resume --output {path}",
                output)
            self.assertEqual(len(agent.load_records(path)), 5)

    def test_interrupted_benchmark_reports_written_records(self):
        import io
        import tempfile
        calls = {"count": 0}

        def interrupting(prompt, **kwargs):
            calls["count"] += 1
            if calls["count"] > 3:
                raise KeyboardInterrupt()
            return "?"

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.jsonl"
            stream = io.StringIO()
            result = cuboeval.execute_benchmark(
                seed=42, output=path, ask=interrupting, info=self.INFO,
                stream=stream)
            output = stream.getvalue()
            self.assertTrue(result["interrupted"])
            self.assertEqual(result["done"], 3)
            self.assertIn("execução interrompida: 3/120 partidas registradas.", output)
            self.assertIn("retome com: cuboeval --benchmark --seed 42 --resume", output)
            self.assertIn(f"--output {path}", output.split("retome com:")[1])
            self.assertEqual(len(agent.load_records(path)), 3)

    def test_main_wires_benchmark_and_resume(self):
        from argparse import Namespace
        with mock.patch("cuboeval.execute_benchmark",
                        return_value={"done": 120, "total": 120, "error": None,
                                      "records": [], "interrupted": False}) as run:
            code = cuboeval.main(["--benchmark", "--seed", "42", "--resume",
                                  "--output", "meu.jsonl"])
        self.assertEqual(code, 0)
        run.assert_called_once_with(seed=42, resume=True, output="meu.jsonl")

    def test_main_returns_distinct_codes_for_partial_and_service_error(self):
        with mock.patch("cuboeval.execute_benchmark",
                        return_value={"done": 17, "total": 120, "error": None,
                                      "records": [], "interrupted": False}):
            self.assertEqual(cuboeval.main(["--benchmark"]), 1)
        with mock.patch("cuboeval.execute_benchmark",
                        return_value={"done": 17, "total": 120,
                                      "error": agent.OllamaConnectionError("caiu"),
                                      "records": [], "interrupted": False}):
            self.assertEqual(cuboeval.main(["--benchmark"]), 2)
        import contextlib
        import io
        err = io.StringIO()
        with mock.patch("cuboeval.execute_benchmark",
                        side_effect=ValueError("arquivo já existe")):
            with contextlib.redirect_stderr(err):
                code = cuboeval.main(["--benchmark"])
        self.assertEqual(code, 2)
        self.assertIn("não deu para rodar o benchmark", err.getvalue())

    def test_resume_command_omits_default_output(self):
        self.assertEqual(cuboeval.resume_command(42, "results.jsonl"),
                         "cuboeval --benchmark --seed 42 --resume")
        self.assertEqual(cuboeval.resume_command(7, "x.jsonl"),
                         "cuboeval --benchmark --seed 7 --resume --output x.jsonl")


class TerminalModeTests(unittest.TestCase):
    def run_cli(self, args, input_text=None, extra_env=None):
        import os
        import subprocess
        import sys
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, str(ROOT / "cuboeval.py")] + list(args),
            input=input_text, capture_output=True, text=True, encoding="utf-8",
            errors="replace", cwd=str(ROOT), env=env, timeout=30)

    def test_help_is_plain_when_redirected_and_with_no_color(self):
        for extra in (None, {"NO_COLOR": "1"}):
            completed = self.run_cli(["--help"], extra_env=extra)
            self.assertEqual(completed.returncode, 0)
            self.assertIn("uso:", completed.stdout.lower())
            self.assertNotIn("\033[", completed.stdout)
            self.assertNotIn("██", completed.stdout)

    def test_bad_argument_exits_with_portuguese_error(self):
        for argv in (["--temperature", "2"], ["--difficulty", "9"],
                     ["--rag", "talvez"], ["--resume"]):
            completed = self.run_cli(argv)
            self.assertEqual(completed.returncode, 2, argv)
            self.assertIn("erro:", completed.stderr.lower())
            self.assertNotIn("\033[", completed.stderr)

    def test_menu_exit_through_pipe_has_letters_and_no_ansi(self):
        completed = self.run_cli([], input_text="3\n")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        output = completed.stdout
        self.assertIn("CUBO 2×2 · você escolhe, o Qwen joga", output)
        self.assertIn("1 — Partida", output)
        self.assertIn("2 — Benchmark", output)
        self.assertIn("3 — Sair", output)
        self.assertIn("até mais!", output)
        self.assertNotIn("\033[", output)

    def test_invalid_menu_input_is_handled_through_pipe(self):
        completed = self.run_cli([], input_text="x\n3\n")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("opção inválida; digite 1, 2 ou 3.", completed.stdout)
        self.assertIn("até mais!", completed.stdout)

    def test_invalid_partida_input_then_exit_through_pipe(self):
        completed = self.run_cli(
            [], input_text="1\nabc\n9\n7\n")  # difficulty abc, 9 invalid, then 7 invalid
        self.assertEqual(completed.returncode, 0, completed.stderr)
        output = completed.stdout
        self.assertIn("dificuldade inválida; use 1, 2 ou 3.", output)
        self.assertNotIn("Traceback", output)

    def test_menu_and_flags_produce_the_same_game(self):
        import io
        parser = cuboeval.build_parser()
        for rag_value in ("on", "off"):
            initial = cuboeval.state_for_difficulty(1, 42)
            solve = next(move for move in cube.MOVES
                         if cube.is_solved(cube.apply_move(initial, move)))
            direct_calls = []

            def direct_ask(prompt, **kwargs):
                direct_calls.append((prompt, kwargs["temperature"], kwargs["seed"],
                                     kwargs["model"]))
                return solve

            direct_stream = io.StringIO()
            args = parser.parse_args([
                "--difficulty", "1", "--rag", rag_value,
                "--temperature", "0,5", "--seed", "42"])
            direct_games = cuboeval.execute_direct(
                args, ask=direct_ask, stream=direct_stream)

            menu_calls = []

            def menu_ask(prompt, **kwargs):
                menu_calls.append((prompt, kwargs["temperature"], kwargs["seed"],
                                   kwargs["model"]))
                return solve

            menu_stream = io.StringIO()
            script = MenuTests.Script(["1", "1", rag_value, "0,5", "42", "1", "3"])
            code = cuboeval.run_menu(input_func=script, ask=menu_ask,
                                     stream=menu_stream)
            self.assertEqual(code, 0)
            self.assertEqual(len(direct_games), 1)
            self.assertEqual(direct_games[0]["status"], "solved")
            self.assertEqual(direct_calls, menu_calls)
            direct_final = [line for line in direct_stream.getvalue().splitlines()
                            if line.startswith(("sequência completa:", "motivo do fim:"))]
            menu_final = [line for line in menu_stream.getvalue().splitlines()
                          if line.startswith(("sequência completa:", "motivo do fim:"))]
            self.assertEqual(direct_final, menu_final)
            self.assertIn("sequência completa: " + solve, direct_final[0])

    def test_menu_namespace_matches_flag_namespace(self):
        import io
        captured = {}

        def fake_execute(args, ask=None, stream=None):
            captured["args"] = args
            return []

        with mock.patch("cuboeval.execute_direct", side_effect=fake_execute):
            code = cuboeval.run_menu(
                input_func=MenuTests.Script(["1", "3", "off", "0,5", "9", "2", "3"]),
                stream=io.StringIO())
        self.assertEqual(code, 0)
        parser = cuboeval.build_parser()
        flags = parser.parse_args(["--difficulty", "3", "--rag", "off",
                                   "--temperature", "0.5", "--seed", "9",
                                   "--attempts", "2"])
        self.assertEqual(vars(captured["args"]), vars(flags))


class OutsideRootTests(unittest.TestCase):
    def test_corpus_is_read_relative_to_agent_file_from_any_cwd(self):
        import os
        import tempfile
        self.assertTrue(agent.RAG_PATH.is_absolute())
        self.assertEqual(agent.RAG_PATH, ROOT / "RAG.md")
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                examples = agent.load_examples()
                self.assertEqual(len(examples), 9)
                self.assertEqual([example.number for example in examples],
                                 list(range(1, 10)))
                self.assertEqual(len(agent.corpus_fingerprint()), 64)
            finally:
                os.chdir(previous)

    def test_direct_cli_runs_without_questions_from_outside_the_repo(self):
        import contextlib
        import io
        import os
        import tempfile
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                for rag_value in ("on", "off"):
                    captured = {}

                    def fake_chat(prompt, **kwargs):
                        captured["prompt"] = prompt
                        return "?"

                    output = io.StringIO()
                    with mock.patch("agent.chat", side_effect=fake_chat), \
                            mock.patch("builtins.input",
                                       side_effect=AssertionError("não deveria perguntar")), \
                            contextlib.redirect_stdout(output):
                        code = cuboeval.main([
                            "--difficulty", "1", "--rag", rag_value,
                            "--temperature", "0,5", "--seed", "42"])
                    self.assertEqual(code, 0)
                    text = output.getvalue()
                    self.assertIn("partida final", text)
                    self.assertIn("CUBO 2×2", text)
                    if rag_value == "on":
                        self.assertIn("Example ", captured["prompt"])
                        self.assertIn("exemplos recuperados: #", text)
                    else:
                        self.assertNotIn("Example ", captured["prompt"])
                        self.assertIn("exemplos recuperados: —", text)
            finally:
                os.chdir(previous)

    def test_cli_subprocess_starts_from_a_temp_folder(self):
        import os
        import subprocess
        import sys
        import tempfile
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        with tempfile.TemporaryDirectory() as folder:
            help_run = subprocess.run(
                [sys.executable, str(ROOT / "cuboeval.py"), "--help"],
                cwd=folder, capture_output=True, text=True, encoding="utf-8",
                errors="replace", env=env, timeout=30)
            self.assertEqual(help_run.returncode, 0)
            self.assertIn("uso:", help_run.stdout.lower())

            menu_run = subprocess.run(
                [sys.executable, str(ROOT / "cuboeval.py")],
                cwd=folder, input="3\n", capture_output=True, text=True,
                encoding="utf-8", errors="replace", env=env, timeout=30)
            self.assertEqual(menu_run.returncode, 0, menu_run.stderr)
            self.assertIn("CUBO 2×2 · você escolhe, o Qwen joga", menu_run.stdout)
            self.assertIn("até mais!", menu_run.stdout)
            self.assertNotIn("\033[", menu_run.stdout)

            corpus_run = subprocess.run(
                [sys.executable, "-c",
                 "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
                 "import agent; print(len(agent.load_examples()))"],
                cwd=folder, capture_output=True, text=True, encoding="utf-8",
                errors="replace", env=env, timeout=30)
            self.assertEqual(corpus_run.returncode, 0, corpus_run.stderr)
            self.assertEqual(corpus_run.stdout.strip(), "9")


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


class BasicMoveTests(unittest.TestCase):
    EXAMPLE_2 = "GYWBYGORORYGGWYBWBORORWB"
    EXAMPLE_4 = "GGGRBYYROYOGBOYBWWOWRRWB"
    EXAMPLE_7 = "WWRWRRBY YGGROYYGOGOWBBOB".replace(" ", "")

    def test_u_turns_only_top_layer(self):
        before = self.EXAMPLE_2
        after = cube.apply_move(before, "U")
        self.assertEqual("".join(after[index] for index in range(0, 4)),
                         before[2] + before[0] + before[3] + before[1])
        self.assertEqual(after[4:6], before[20:22])
        self.assertEqual(after[8:10], before[4:6])
        self.assertEqual(after[16:18], before[8:10])
        self.assertEqual(after[20:22], before[16:18])
        untouched = [6, 7, 10, 11, 12, 13, 14, 15, 18, 19, 22, 23]
        for index in untouched:
            self.assertEqual(after[index], before[index], index)

    def test_u_matches_documented_transition(self):
        after = cube.apply_move(self.EXAMPLE_2, "U")
        self.assertEqual(after, "WGBYORORYGYGGWYBORORWBWB")

    def test_r_turns_face_and_right_columns_of_side_faces(self):
        before = self.EXAMPLE_7
        after = cube.apply_move(before, "R")
        self.assertEqual(after[4:8],
                         before[6] + before[4] + before[7] + before[5])
        self.assertEqual(after[1], before[9])
        self.assertEqual(after[3], before[11])
        self.assertEqual(after[9], before[13])
        self.assertEqual(after[11], before[15])
        self.assertEqual(after[13], before[22])
        self.assertEqual(after[15], before[20])
        self.assertEqual(after[20], before[3])
        self.assertEqual(after[22], before[1])
        untouched = [0, 2, 8, 10, 12, 14, 16, 17, 18, 19, 21, 23]
        for index in untouched:
            self.assertEqual(after[index], before[index], index)

    def test_r_matches_documented_transition(self):
        self.assertEqual(cube.apply_move(self.EXAMPLE_7, "R"),
                         "WGRRBRYRYYGGOOYBOGOWWBWB")

    def test_f_rotates_front_face_as_3_1_4_2(self):
        before = self.EXAMPLE_4
        after = cube.apply_move(before, "F")
        self.assertEqual(after[8:12], before[10] + before[8] + before[11] + before[9])
        untouched = [0, 1, 5, 7, 14, 15, 16, 18, 20, 21, 22, 23]
        for index in untouched:
            self.assertEqual(after[index], before[index], index)

    def test_f_matches_documented_transition(self):
        self.assertEqual(cube.apply_move(self.EXAMPLE_4, "F"),
                         "GGWWGYRROOGYYBYBWBOORRWB")

    def test_moves_are_listed_in_the_expected_order(self):
        self.assertEqual(cube.MOVES,
                         ("U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2"))

    def test_inverse_and_half_turns_follow_from_basic_rotations(self):
        start = self.EXAMPLE_2
        for face in "URF":
            inverse = face + "'"
            half = face + "2"
            twice = cube.apply_move(cube.apply_move(start, face), face)
            thrice = cube.apply_move(twice, face)
            self.assertEqual(cube.apply_move(start, half), twice, face)
            self.assertEqual(cube.apply_move(start, inverse), thrice, face)
            self.assertEqual(cube.apply_move(cube.apply_move(start, face), inverse), start)
            self.assertEqual(cube.apply_move(cube.apply_move(start, inverse), inverse), twice)


class RagStrategyTests(unittest.TestCase):
    INITIAL = cube.apply_move(cube.apply_move(cube.SOLVED, "U"), "R")

    def run_game(self, **kwargs):
        replies = iter(["R'", "R", "R'", "U'"])
        prompts = []

        def fake_ask(prompt, **ask_kwargs):
            prompts.append(prompt)
            return next(replies)

        result = agent.play_game(
            self.INITIAL, 0.5, seed=9, difficulty=2,
            ask=fake_ask, **kwargs)
        return result, prompts

    def test_available_lists_off_and_baseline(self):
        names = rags.available()
        self.assertIn("off", names)
        self.assertIn("baseline", names)
        self.assertLess(names.index("off"), names.index("baseline"))
        for name in ("off", "baseline"):
            module = rags.load(name)
            self.assertEqual(
                module, __import__(f"rags.{name}", fromlist=["select"]))
            self.assertIsInstance(module.NAME, str)
            self.assertTrue(module.NAME.strip())
            self.assertTrue(callable(module.select))

    def test_contract_docstring_has_the_fixed_rule(self):
        text = rags.__doc__ or ""
        self.assertIn("cube.bfs_distances()", text)
        self.assertIn("cube.apply_move()", text)
        self.assertIn("modelo", text)

    def test_off_reproduces_rag_false(self):
        examples = agent.load_examples()
        legacy, legacy_prompts = self.run_game(rag=False, examples=examples)
        plugged, plugged_prompts = self.run_game(
            rag=False, examples=examples, strategy=rags.load("off"))
        self.assertEqual(legacy_prompts, plugged_prompts)
        self.assertEqual(legacy["retrievals"],
                         [[] for _ in legacy["seeds"]])
        for key, value in legacy.items():
            if key == "history":
                continue
            self.assertEqual(plugged[key], value, key)
        for entry in plugged["history"]:
            self.assertEqual(entry["strategy"], rags.load("off").NAME)
            self.assertEqual(entry["retrieved"], [])
            self.assertEqual(entry["allowed_moves"], list(cube.MOVES))
            self.assertEqual(entry["avoid"], [])
            self.assertEqual(entry["debug"], {})

    def test_baseline_reproduces_rag_true(self):
        examples = agent.load_examples()
        legacy, legacy_prompts = self.run_game(rag=True, examples=examples)
        plugged, plugged_prompts = self.run_game(
            rag=True, examples=examples, strategy=rags.load("baseline"))
        self.assertEqual(legacy_prompts, plugged_prompts)
        self.assertEqual(len(plugged["retrievals"][0]), 2)
        for key, value in legacy.items():
            if key == "history":
                continue
            self.assertEqual(plugged[key], value, key)
        for legacy_entry, plugged_entry in zip(legacy["history"],
                                               plugged["history"]):
            self.assertEqual(plugged_entry["retrieved"],
                             legacy_entry["retrieved"])
            self.assertEqual(plugged_entry["strategy"],
                             rags.load("baseline").NAME)
            self.assertEqual(plugged_entry["allowed_moves"], list(cube.MOVES))
            self.assertEqual(plugged_entry["avoid"], [])
            self.assertEqual(plugged_entry["debug"], {"k": 2})

    def test_baseline_retrieves_even_with_rag_flag_off(self):
        examples = agent.load_examples()
        plugged, _prompts = self.run_game(
            rag=False, examples=examples, strategy=rags.load("baseline"))
        self.assertEqual(len(plugged["retrievals"][0]), 2)

    def test_allowed_moves_and_avoid_go_to_prompt_and_history(self):
        examples = agent.load_examples()
        initial = cube.apply_move(cube.SOLVED, "U")
        seen = []

        class FakeStrategy:
            NAME = "fake"

            def select(self, state, example_list, visited):
                seen.append((state, list(example_list), set(visited)))
                return {
                    "retrieved": [(example_list[0], 11)],
                    "allowed_moves": ["U'", "R"],
                    "avoid": ["F", "F2"],
                    "debug": {"motivo": "teste"},
                }

        prompts = []
        game = agent.play_game(
            initial, 0.0, seed=1, examples=examples, strategy=FakeStrategy(),
            max_moves=1,
            ask=lambda prompt, **kwargs: (prompts.append(prompt), "U'")[1])
        self.assertEqual(game["status"], "solved")
        self.assertIn("Allowed moves: U', R.", prompts[0])
        self.assertIn("Avoid these moves: F, F2.", prompts[0])
        self.assertNotIn("Allowed moves: " + ", ".join(cube.MOVES), prompts[0])
        entry = game["history"][0]
        self.assertEqual(entry["strategy"], "fake")
        self.assertEqual(entry["retrieved"],
                         [{"number": examples[0].number, "score": 11}])
        self.assertEqual(entry["allowed_moves"], ["U'", "R"])
        self.assertEqual(entry["avoid"], ["F", "F2"])
        self.assertEqual(entry["debug"], {"motivo": "teste"})
        self.assertEqual(game["retrievals"][0], entry["retrieved"])
        self.assertEqual(seen, [(initial, examples, {initial})])

    def test_strategy_defaults_fill_allowed_moves_avoid_and_debug(self):
        initial = cube.apply_move(cube.SOLVED, "U")

        class MinimalStrategy:
            NAME = "minimal"

            def select(self, state, examples, visited):
                return {"retrieved": []}

        prompts = []
        game = agent.play_game(
            initial, 0.0, seed=1, strategy=MinimalStrategy(),
            ask=lambda prompt, **kwargs: (prompts.append(prompt), "U'")[1])
        entry = game["history"][0]
        self.assertEqual(entry["allowed_moves"], list(cube.MOVES))
        self.assertEqual(entry["avoid"], [])
        self.assertEqual(entry["debug"], {})
        self.assertIn("Allowed moves: " + ", ".join(cube.MOVES) + ".",
                      prompts[0])
        self.assertNotIn("Avoid these moves:", prompts[0])

    def test_strategy_receives_visited_states_each_step(self):
        seen = []

        class RecorderStrategy:
            NAME = "recorder"

            def select(self, state, examples, visited):
                seen.append((state, set(visited)))
                return {"retrieved": []}

        replies = iter(["R'", "U'"])
        agent.play_game(
            self.INITIAL, 0.0, seed=1, strategy=RecorderStrategy(),
            ask=lambda *args, **kwargs: next(replies))
        after_first = cube.apply_move(self.INITIAL, "R'")
        self.assertEqual(seen[0], (self.INITIAL, {self.INITIAL}))
        self.assertEqual(seen[1], (after_first, {self.INITIAL, after_first}))


if __name__ == "__main__":
    unittest.main()

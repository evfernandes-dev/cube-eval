"""Testes offline das políticas de controle, sem Ollama e sem rede."""

import io
import random
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import baselines
import cube

ROOT = Path(__file__).resolve().parent


def fixed_policy(moves):
    """Política que devolve os giros da lista, em ordem."""
    remaining = list(moves)

    def policy(_rng, _state):
        return remaining.pop(0)
    return policy


class PlayTests(unittest.TestCase):
    def test_para_quando_resolve(self):
        state = cube.apply_move(cube.SOLVED, "R")
        result = baselines.play(fixed_policy(["R'"]), state, random.Random(0))
        self.assertEqual(result, {"solved": True, "moves": 1,
                                  "repetitions": 0})

    def test_conta_repeticoes_e_respeita_o_limite(self):
        state = cube.apply_move(cube.SOLVED, "U")
        result = baselines.play(fixed_policy(["R", "R'"] * 4), state,
                                random.Random(0), limit=8)
        self.assertFalse(result["solved"])
        self.assertEqual(result["moves"], 8)
        self.assertEqual(result["repetitions"], 7)

    def test_cubo_resolvido_nao_conta_como_vitoria_sem_jogar(self):
        result = baselines.play(fixed_policy(["U"]), cube.SOLVED,
                                random.Random(0), limit=1)
        self.assertFalse(result["solved"])


class PolicyTests(unittest.TestCase):
    CASES = [{"state": cube.apply_move(cube.SOLVED, "R"), "distance": 1}]

    def test_constante_devolve_sempre_o_mesmo_giro(self):
        policy = baselines.constant_policy
        rng = random.Random(0)
        self.assertEqual({policy(rng, cube.SOLVED) for _ in range(5)},
                         {baselines.CONSTANT_MOVE})

    def test_uniforme_so_devolve_giro_valido(self):
        rng = random.Random(0)
        for _ in range(50):
            self.assertIn(baselines.uniform_policy(rng, cube.SOLVED),
                          cube.MOVES)

    def test_observada_respeita_os_giros_informados(self):
        policy = baselines.observed_policy({"R": 1, "U": 1})
        rng = random.Random(0)
        self.assertLessEqual({policy(rng, cube.SOLVED) for _ in range(30)},
                             {"R", "U"})

    def test_observada_recusa_contagem_vazia(self):
        with self.assertRaises(ValueError):
            baselines.observed_policy({})

    def test_constante_resolve_o_caso_de_um_giro(self):
        stats = baselines.run_policy(baselines.constant_policy, self.CASES,
                                     trials=1)
        self.assertEqual(stats, {"games": 1, "solved": 1, "repeated": 0,
                                 "winning_moves": [1]})

    def test_mesma_semente_da_o_mesmo_placar(self):
        first = baselines.run_policy(baselines.uniform_policy, self.CASES,
                                     trials=20, seed=7)
        second = baselines.run_policy(baselines.uniform_policy, self.CASES,
                                      trials=20, seed=7)
        self.assertEqual(first, second)


class RecordTests(unittest.TestCase):
    RECORDS = [
        {"case_id": "case-01", "rag": False, "temperature": 0.0,
         "status": "solved", "moves": ["R'"]},
        {"case_id": "case-01", "rag": True, "temperature": 0.0,
         "status": "move_limit", "moves": ["U", "R'"]},
        {"case_id": "case-02", "rag": False, "temperature": 0.0,
         "status": "move_limit", "moves": ["R'", "R'"]},
        {"case_id": "case-02", "rag": True, "temperature": 0.0,
         "status": "move_limit", "moves": ["F2"]},
    ]

    def test_conta_giros_por_condicao(self):
        self.assertEqual(baselines.move_counts(self.RECORDS, rag=False),
                         {"R'": 3})
        self.assertEqual(baselines.move_counts(self.RECORDS, rag=True),
                         {"U": 1, "R'": 1, "F2": 1})

    def test_conta_jogos_de_um_giro_so(self):
        self.assertEqual(baselines.single_move_games(self.RECORDS, rag=False),
                         (2, 2))
        self.assertEqual(baselines.single_move_games(self.RECORDS, rag=True),
                         (0, 2))
        self.assertEqual(
            baselines.single_move_games(self.RECORDS, rag=True, move="F2"),
            (1, 2))

    def test_pares_do_mesmo_caso(self):
        self.assertEqual(sorted(baselines.paired_outcomes(self.RECORDS)),
                         [(False, False), (True, False)])

    def test_recusa_jsonl_invalido(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ruim.jsonl"
            path.write_text("{\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                baselines.load_records(path)


class StatsTests(unittest.TestCase):
    def test_mcnemar_sem_discordancia(self):
        result = baselines.mcnemar([(True, True), (False, False)])
        self.assertEqual(result["p_value"], 1.0)

    def test_mcnemar_usa_so_as_discordancias(self):
        pairs = [(True, False)] * 10 + [(True, True)] * 50
        result = baselines.mcnemar(pairs)
        self.assertEqual((result["only_first"], result["only_second"]),
                         (10, 0))
        self.assertAlmostEqual(result["p_value"], 2 / 2 ** 10)

    def test_wilson_cobre_a_proporcao(self):
        low, high = baselines.wilson_interval(8, 20)
        self.assertLess(low, 0.4)
        self.assertGreater(high, 0.4)

    def test_wilson_com_amostra_vazia(self):
        self.assertEqual(baselines.wilson_interval(0, 0), (0.0, 0.0))


class ReportTests(unittest.TestCase):
    def test_relatorio_cita_as_tres_politicas(self):
        records = baselines.load_records()
        text = baselines.format_report(records, trials=2)
        for piece in ("aleatória uniforme", baselines.CONSTANT_MOVE,
                      "distribuição observada", "McNemar"):
            self.assertIn(piece, text)

    def test_main_imprime_o_relatorio(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = baselines.main(["--trials", "1"])
        self.assertEqual(code, 0)
        self.assertIn("Políticas de controle", buffer.getvalue())

    def test_main_avisa_quando_o_arquivo_nao_existe(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = baselines.main(["--input", str(ROOT / "nao-existe.jsonl")])
        self.assertEqual(code, 2)
        self.assertIn("não consegui ler", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()

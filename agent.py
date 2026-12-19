"""Leitura do RAG, similaridade, prompt, Ollama e execução de uma partida."""

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cube

RAG_PATH = Path(__file__).resolve().with_name("RAG.md")
OLLAMA_HOST = "http://localhost:11434"
MODEL = "qwen2.5:3b"
CHAT_TIMEOUT = 120.0
MAX_MOVES = 8
TEMPERATURES = (0.0, 0.5, 1.0)
CONDITIONS = tuple((rag, temperature) for temperature in TEMPERATURES
                   for rag in (False, True))
BENCHMARK_SEED = 42
COMPARE_LEFT_DEFAULT = "flash"
COMPARE_RIGHT_DEFAULT = "fast"
EXAMPLE_LINE = re.compile(r"^### Example (\d+)$")
FIELD_LINES = {
    "state": re.compile(r"^- State \(U R F D L B\): `([^`]+)`$"),
    "move": re.compile(r"^- Move: `([^`]+)`$"),
    "after": re.compile(r"^- After: `([^`]+)`$"),
}

CORNERS = (
    ("URF", (3, 4, 9)),
    ("UFL", (2, 8, 17)),
    ("ULB", (0, 16, 21)),
    ("UBR", (1, 20, 5)),
    ("DFR", (13, 11, 6)),
    ("DLF", (12, 19, 10)),
    ("DBL", (14, 23, 18)),
    ("DRB", (15, 7, 22)),
)


def corner_colors(state):
    """Lê os oito cantos na ordem das faces de cada posição."""
    clean = cube.validate_state(state)
    return tuple("".join(clean[index] for index in indices) for _, indices in CORNERS)


@dataclass(frozen=True)
class Example:
    number: int
    state: str
    move: str
    after: str


def _build_example(number, fields):
    missing = [name for name in ("state", "move", "after") if name not in fields]
    if missing:
        raise ValueError(f"Exemplo {number} incompleto: falta " + ", ".join(missing))
    state = cube.validate_state(fields["state"])
    after = cube.validate_state(fields["after"])
    move = fields["move"].strip()
    if move not in cube.MOVES:
        raise ValueError(f"Exemplo {number}: giro inválido {move!r}")
    if cube.apply_move(state, move) != after:
        raise ValueError(f"Exemplo {number}: o giro não leva ao resultado")
    return Example(number, state, move, after)


def parse_examples(text):
    """Extrai só os blocos '### Example N' da seção de recuperação."""
    if "## Retrieval examples" not in text:
        raise ValueError("seção '## Retrieval examples' ausente")
    section = text.split("## Retrieval examples", 1)[1].split("\n## ", 1)[0]
    examples = []
    current = None
    for raw_line in section.splitlines():
        line = raw_line.strip()
        heading = EXAMPLE_LINE.match(line)
        if heading:
            if current is not None:
                examples.append(_build_example(**current))
            current = {"number": int(heading.group(1)), "fields": {}}
            continue
        if current is None:
            continue
        for name, pattern in FIELD_LINES.items():
            match = pattern.match(line)
            if match:
                current["fields"][name] = match.group(1)
    if current is not None:
        examples.append(_build_example(**current))
    if not examples:
        raise ValueError("nenhum exemplo encontrado")
    numbers = [example.number for example in examples]
    if len(set(numbers)) != len(numbers):
        raise ValueError("números de exemplo repetidos")
    return examples


def load_examples(path=RAG_PATH):
    return parse_examples(Path(path).read_text(encoding="utf-8"))


def corner_score(first, second):
    """0 = peça diferente, 1 = mesma peça em outra ordem, 2 = igual."""
    if set(first) != set(second):
        return 0
    return 2 if first == second else 1


def similarity(state_a, state_b):
    """Produto escalar dos one-hot por canto: oito cantos, máximo 16."""
    return sum(corner_score(a, b)
               for a, b in zip(corner_colors(state_a), corner_colors(state_b)))


def retrieve(state, examples, k=2):
    """Dois exemplos mais próximos; empate pelo número, estado igual sai."""
    clean = cube.validate_state(state)
    scored = [(example, similarity(clean, example.state))
              for example in examples if example.state != clean]
    scored.sort(key=lambda pair: (-pair[1], pair[0].number))
    return scored[:k]


class OllamaError(Exception):
    """Falha do serviço local; indisponibilidade não é derrota do modelo."""


class OllamaConnectionError(OllamaError):
    """O servidor local não respondeu."""


class OllamaModelError(OllamaError):
    """O modelo pedido não está disponível no Ollama."""


class OllamaResponseError(OllamaError):
    """O serviço respondeu algo que não é uma mensagem de chat válida."""


def chat(content, temperature, seed, timeout=CHAT_TIMEOUT,
         host=OLLAMA_HOST, model=MODEL):
    """Chamada local POST /api/chat com stream=false, temperatura e semente."""
    payload = {
        "model": model,
        "stream": False,
        "messages": [{"role": "user", "content": content}],
        "options": {"temperature": temperature, "seed": seed},
    }
    request = urllib.request.Request(
        host + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")[:300]
        if error.code == 404 or "not found" in body.lower():
            raise OllamaModelError(
                f"modelo {model!r} indisponível no Ollama ({host})") from error
        raise OllamaError(f"Ollama respondeu HTTP {error.code}: {body}") from error
    except (urllib.error.URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise OllamaConnectionError(
            f"não consegui conectar ao Ollama em {host}: {reason}") from error
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OllamaResponseError("o Ollama devolveu JSON inválido") from error
    message = data.get("message") if isinstance(data, dict) else None
    answer = message.get("content") if isinstance(message, dict) else None
    if not isinstance(answer, str):
        raise OllamaResponseError("resposta do Ollama sem message.content")
    return answer


def step(state, temperature, seed, retrieved=(), ask=None, model=MODEL,
         timeout=CHAT_TIMEOUT, allowed_moves=None, avoid=()):
    """Pede um giro, valida a resposta e só então aplica a permutação."""
    clean = cube.validate_state(state)
    asker = ask or chat
    prompt = build_prompt(clean, retrieved, allowed_moves=allowed_moves,
                          avoid=avoid)
    reply = asker(prompt, temperature=temperature, seed=seed, model=model,
                  timeout=timeout)
    move = parse_move_reply(reply)
    new_state = cube.apply_move(clean, move)
    return {"move": move, "state": new_state, "reply": reply, "prompt": prompt,
            "seed": seed}


def base_prompt(state, allowed_moves=None, avoid=()):
    """Prompt fixo: objetivo, notação, estado atual e lista de giros."""
    clean = cube.validate_state(state)
    moves = cube.MOVES if allowed_moves is None else list(allowed_moves)
    blocked = list(avoid or ())
    lines = [
        "Solve this 2x2 cube.",
        "Goal (U R F D L B): " + cube.group_state(cube.SOLVED) + ".",
        "Faces: U up, R right, F front, D down, L left, B back. "
        "Read each face straight on, top row first.",
        "Moves: U, U', U2 turn the up face; R, R', R2 the right face; "
        "F, F', F2 the front face. A prime reverses the turn; 2 is a half turn. "
        "Each counts as one move.",
        "Current state (U R F D L B): " + cube.group_state(clean),
        "Allowed moves: " + ", ".join(moves) + ".",
    ]
    if blocked:
        lines.append("Avoid these moves: " + ", ".join(blocked) + ".")
    lines.append(
        "Reply with exactly one move token and nothing else, for example R' or F2.")
    return "\n".join(lines)


class InvalidMove(ValueError):
    """O texto do modelo não é exatamente um giro válido."""

    def __init__(self, message, reply=None):
        super().__init__(message)
        self.reply = reply


def step_seed(base_seed, case_index, step_number):
    """Mesma semente para o mesmo caso e passo em qualquer condição."""
    return base_seed + case_index * 100 + step_number


def benchmark_cases(seed=BENCHMARK_SEED, examples=None):
    """Vinte casos reproduzíveis: 6 a um giro, 7 a dois e 7 a três."""
    if examples is None:
        examples = load_examples()
    excluded = [state for example in examples
                for state in (example.state, example.after)]
    sampled = cube.sample_cases(seed=seed, excluded=excluded)
    return [{"case_id": f"case-{index:02d}", "state": case["state"],
             "distance": case["distance"]}
            for index, case in enumerate(sampled, start=1)]


def _select_strategy(strategy, state, examples, visited):
    """Chama select() da estratégia e completa os campos com os padrões."""
    selection = strategy.select(state, examples, set(visited))
    if not isinstance(selection, dict):
        raise ValueError("select() da estratégia precisa devolver um dicionário")
    retrieved = list(selection.get("retrieved") or [])
    allowed = selection.get("allowed_moves")
    allowed_moves = list(cube.MOVES if allowed is None else allowed)
    avoid = list(selection.get("avoid") or [])
    debug = dict(selection.get("debug") or {})
    return retrieved, allowed_moves, avoid, debug


def new_game_state(initial_state):
    """Estado mutável de uma partida em andamento."""
    initial = cube.validate_state(initial_state)
    return {
        "initial_state": initial,
        "state": initial,
        "moves": [],
        "states": [initial],
        "history": [],
        "visited": {initial},
        "repetitions": 0,
        "seeds": [],
        "retrievals": [],
        "error": None,
        "status": "move_limit",
    }


def play_step(game, temperature, seed, step_number, case_index=0, examples=(),
              strategy=None, rag=False, retrieval_k=2, ask=None):
    """Executa um passo e atualiza o estado mutável de uma partida.

    Devolve o evento do passo quando o giro é válido, ou None quando a
    resposta é inválida. O estado do jogo já fica atualizado em ambos os casos.
    """
    state = cube.validate_state(game["state"])
    example_list = list(examples or [])
    current_seed = step_seed(seed, case_index, step_number)
    if strategy is not None:
        strategy_name = getattr(strategy, "NAME", None) or getattr(
            strategy, "__name__", str(strategy))
        retrieved, allowed_moves, avoid, debug = _select_strategy(
            strategy, state, example_list, game["visited"])
        step_retrieval = [{"number": example.number, "score": score}
                          for example, score in retrieved]
    else:
        retrieved = retrieve(state, example_list, k=retrieval_k) if rag else []
        step_retrieval = [{"number": example.number, "score": int(score)}
                          for example, score in retrieved]
        allowed_moves = None
        avoid = ()
        debug = None
    game["seeds"].append(current_seed)
    game["retrievals"].append(step_retrieval)
    entry = {"step": step_number, "seed": current_seed, "state": state,
             "retrieved": step_retrieval}
    if strategy is not None:
        entry.update({"strategy": strategy_name,
                      "allowed_moves": allowed_moves, "avoid": avoid,
                      "debug": debug})
    try:
        if strategy is not None:
            result = step(state, temperature, current_seed,
                          retrieved=retrieved, ask=ask,
                          allowed_moves=allowed_moves, avoid=avoid)
        else:
            result = step(state, temperature, current_seed,
                          retrieved=retrieved, ask=ask)
    except InvalidMove as exc:
        entry.update({"valid": False, "reply": exc.reply, "move": None,
                      "next_state": None, "repeated": False,
                      "error": str(exc)})
        game["history"].append(entry)
        game["status"] = "invalid_response"
        game["error"] = str(exc)
        return None
    new_state = result["state"]
    repeated = new_state in game["visited"]
    entry.update({"valid": True, "reply": result["reply"],
                  "move": result["move"], "next_state": new_state,
                  "repeated": repeated, "error": None})
    game["history"].append(entry)
    game["state"] = new_state
    game["moves"].append(result["move"])
    game["states"].append(new_state)
    if repeated:
        game["repetitions"] += 1
    else:
        game["visited"].add(new_state)
    solved_now = cube.is_solved(new_state)
    if solved_now:
        game["status"] = "solved"
    return {
        "initial_state": game["initial_state"],
        "state": new_state,
        "moves": list(game["moves"]),
        "step": len(game["moves"]),
        "repetitions": game["repetitions"],
        "retrieved": list(step_retrieval),
        "temperature": temperature,
        "seed": seed,
        "rag": bool(rag),
        "model": MODEL,
        "status": "solved" if solved_now else "running",
    }


def play_game(initial_state, temperature, seed=0, rag=False, examples=None,
              ask=None, max_moves=MAX_MOVES, case_index=0, difficulty=None,
              on_step=None, retrieval_k=2, strategy=None):
    """Joga até resolver, receber resposta inválida ou atingir o limite."""
    initial = cube.validate_state(initial_state)
    example_list = list(examples or [])
    game = new_game_state(initial)
    for step_number in range(1, max_moves + 1):
        event = play_step(game, temperature, seed, step_number,
                          case_index=case_index, examples=example_list,
                          strategy=strategy, rag=rag, retrieval_k=retrieval_k,
                          ask=ask)
        if event is None:
            break
        if on_step is not None:
            on_step(event)
        if event["status"] == "solved":
            break
    moves = game["moves"]
    status = game["status"]
    extra_moves = None
    if status == "solved" and difficulty is not None:
        extra_moves = len(moves) - difficulty
    return {
        "initial_state": initial,
        "temperature": temperature,
        "seed": seed,
        "rag": bool(rag),
        "model": MODEL,
        "difficulty": difficulty,
        "moves": moves,
        "states": game["states"],
        "history": game["history"],
        "status": status,
        "total_moves": len(moves),
        "repetitions": game["repetitions"],
        "extra_moves": extra_moves,
        "limit": max_moves,
        "seeds": game["seeds"],
        "retrievals": game["retrievals"],
        "error": game["error"],
    }


def _get_json(url, timeout=10.0):
    request = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")[:300]
        raise OllamaError(f"Ollama respondeu HTTP {error.code}: {body}") from error
    except (urllib.error.URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise OllamaConnectionError(
            f"não consegui conectar ao Ollama em {url}: {reason}") from error
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OllamaResponseError("o Ollama devolveu JSON inválido") from error


def service_info(host=OLLAMA_HOST, model=MODEL, timeout=10.0):
    """Versão do Ollama e digest do modelo disponível localmente."""
    tags = _get_json(host + "/api/tags", timeout)
    version = _get_json(host + "/api/version", timeout)
    models = tags.get("models", []) if isinstance(tags, dict) else []
    digest = None
    for item in models:
        if isinstance(item, dict) and model in (item.get("name"), item.get("model")):
            digest = item.get("digest")
            break
    if not digest:
        raise OllamaModelError(f"modelo {model!r} não encontrado em {host}")
    version_text = version.get("version") if isinstance(version, dict) else None
    return {"model": model, "model_version": str(digest),
            "ollama_version": str(version_text or "unknown")}


def cases_fingerprint(cases):
    payload = json.dumps(cases, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def corpus_fingerprint(path=RAG_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_record(game, case, info, seed, cases_sha256, corpus_sha256):
    """Registro de uma partida concluída, com metadados de reprodução."""
    return {
        "case_id": case["case_id"],
        "initial_state": case["state"],
        "difficulty": case["distance"],
        "model": info["model"],
        "model_version": info["model_version"],
        "ollama_version": info.get("ollama_version", "unknown"),
        "rag": bool(game["rag"]),
        "temperature": float(game["temperature"]),
        "seed": int(seed),
        "seeds": list(game["seeds"]),
        "limit": int(game["limit"]),
        "retrievals": game["retrievals"],
        "moves": game["moves"],
        "states": game["states"],
        "history": game["history"],
        "repetitions": game["repetitions"],
        "status": game["status"],
        "total_moves": game["total_moves"],
        "extra_moves": game["extra_moves"],
        "error": game["error"],
        "cases_sha256": cases_sha256,
        "corpus_sha256": corpus_sha256,
    }


def write_record(path, record):
    """Anexa uma linha JSON e força a gravação em disco."""
    target = Path(path)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def load_records(path):
    """Lê um JSONL de resultados; arquivo ausente vira lista vazia."""
    target = Path(path)
    if not target.exists():
        return []
    records = []
    with target.open(encoding="utf-8") as handle:
        for index, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"linha {index} inválida em {target}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"linha {index} não é um objeto JSON em {target}")
            records.append(record)
    return records


def record_key(record):
    return (record["case_id"], bool(record["rag"]),
            round(float(record["temperature"]), 6))


def check_compatible(records, info, seed, cases, cases_sha256, corpus_sha256,
                     limit=MAX_MOVES):
    """Confere metadados e chaves; recusa lotes incompatíveis ou duplicados."""
    case_by_id = {case["case_id"]: case for case in cases}
    expected_keys = {
        (case["case_id"], rag, round(float(temperature), 6))
        for case in cases for rag, temperature in CONDITIONS
    }
    required = ("case_id", "initial_state", "difficulty", "model",
                "model_version", "rag", "temperature", "seed", "limit",
                "cases_sha256", "corpus_sha256", "status", "total_moves",
                "seeds", "moves", "states", "repetitions")
    seen = set()
    for index, record in enumerate(records, start=1):
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"registro {index} sem campos: " + ", ".join(missing))
        if record["model"] != info["model"] or record["model_version"] != info["model_version"]:
            raise ValueError("registro de outro modelo ou versão; não dá para retomar")
        if int(record["seed"]) != int(seed) or int(record["limit"]) != int(limit):
            raise ValueError("semente ou limite diferentes; não dá para retomar")
        if record["cases_sha256"] != cases_sha256 or record["corpus_sha256"] != corpus_sha256:
            raise ValueError("casos ou corpus mudaram; não dá para retomar")
        key = record_key(record)
        if key not in expected_keys:
            raise ValueError(f"condição ou caso desconhecido: {key}")
        if key in seen:
            raise ValueError(f"registro duplicado para {key}")
        case = case_by_id[record["case_id"]]
        if record["initial_state"] != case["state"] or int(record["difficulty"]) != case["distance"]:
            raise ValueError(f"estado ou dificuldade não batem com o caso {record['case_id']}")
        seen.add(key)
    return seen


def run_benchmark(output_path, seed=BENCHMARK_SEED, resume=False, progress=None,
                  ask=None, info=None, host=OLLAMA_HOST, model=MODEL,
                  examples=None):
    """Roda as 120 partidas, gravando cada jogo concluído antes do próximo."""
    target = Path(output_path)
    if target.exists() and not resume:
        raise ValueError(f"{target} já existe; use --resume ou outro --output")
    if info is None:
        info = service_info(host=host, model=model)
    if examples is None:
        examples = load_examples()
    cases = benchmark_cases(seed=seed, examples=examples)
    cases_sha = cases_fingerprint(cases)
    corpus_sha = corpus_fingerprint()
    records = []
    done = set()
    if resume and target.exists():
        records = load_records(target)
        done = check_compatible(records, info, seed, cases, cases_sha, corpus_sha)
    plan = [(rag, temperature, index, case)
            for rag, temperature in CONDITIONS
            for index, case in enumerate(cases)]
    total = len(plan)
    error = None
    for rag, temperature, case_index, case in plan:
        key = (case["case_id"], bool(rag), round(float(temperature), 6))
        if key in done:
            continue
        try:
            game = play_game(case["state"], temperature, seed=seed, rag=rag,
                             examples=examples if rag else None, ask=ask,
                             case_index=case_index, difficulty=case["distance"])
        except OllamaError as exc:
            error = exc
            break
        record = make_record(game, case, info, seed, cases_sha, corpus_sha)
        write_record(target, record)
        records.append(record)
        done.add(key)
        if progress:
            progress(len(records), total, record)
    return {"records": records, "done": len(done), "total": total,
            "error": error, "output": str(target)}


def parse_move_reply(content):
    """Remove só espaços das pontas e aceita um único token de giro."""
    if not isinstance(content, str):
        raise InvalidMove("resposta inválida", reply=content)
    token = content.strip()
    if token not in cube.MOVES:
        raise InvalidMove(f"resposta inválida: {content!r}", reply=content)
    return token


def example_block(retrieved):
    lines = ["Similar examples (starting state -> move -> result):"]
    for example, _score in retrieved:
        lines.append(f"Example {example.number}:")
        lines.append("  State (U R F D L B): " + cube.group_state(example.state))
        lines.append("  Move: " + example.move)
        lines.append("  Result (U R F D L B): " + cube.group_state(example.after))
    return lines


def build_prompt(state, retrieved=(), allowed_moves=None, avoid=()):
    """Prompt base; com RAG, insere só os exemplos recuperados antes da resposta."""
    lines = base_prompt(state, allowed_moves=allowed_moves,
                        avoid=avoid).splitlines()
    if retrieved:
        lines[-1:-1] = example_block(retrieved)
    return "\n".join(lines)


def compare_copy_stats(game, examples):
    """Conta cópias do giro do 1º exemplo recuperado nos passos válidos."""
    by_number = {example.number: example for example in examples or ()}
    copies = 0
    opportunities = 0
    for entry in (game or {}).get("history") or ():
        retrieved = entry.get("retrieved") or ()
        move = entry.get("move")
        if not retrieved or move is None:
            continue
        first = retrieved[0]
        number = first.get("number") if isinstance(first, dict) else None
        example = by_number.get(number)
        if example is None:
            continue
        opportunities += 1
        if move == example.move:
            copies += 1
    return copies, opportunities


def compare_stats(games, examples=()):
    """Resumo do placar de um lado; sem acertos a média fica em 0."""
    games = list(games or ())
    solved = [game for game in games if game.get("status") == "solved"]
    solved_moves = [int(game.get("total_moves") or 0) for game in solved]
    total_moves = sum(int(game.get("total_moves") or 0) for game in games)
    mean_moves = (sum(solved_moves) / len(solved_moves)
                  if solved_moves else 0.0)
    by_difficulty = {distance: {"total": 0, "solved": 0}
                     for distance in (1, 2, 3)}
    for game in games:
        try:
            distance = int(game.get("difficulty"))
        except (TypeError, ValueError):
            continue
        if distance not in by_difficulty:
            continue
        by_difficulty[distance]["total"] += 1
        if game.get("status") == "solved":
            by_difficulty[distance]["solved"] += 1
    copies = 0
    opportunities = 0
    for game in games:
        game_copies, game_opportunities = compare_copy_stats(game, examples)
        copies += game_copies
        opportunities += game_opportunities
    copy_rate = copies / opportunities if opportunities else 0.0
    return {
        "games": len(games),
        "solved": len(solved),
        "repetitions": sum(int(game.get("repetitions") or 0)
                           for game in games),
        "invalid": sum(1 for game in games
                       if game.get("status") == "invalid_response"),
        "total_moves": total_moves,
        "mean_moves": mean_moves,
        "by_difficulty": by_difficulty,
        "copy_copies": copies,
        "copy_opportunities": opportunities,
        "copy_rate": copy_rate,
    }


def compare_winner(left_stats, right_stats):
    """Vencedor: mais resolvidos, menos repetições, menos jogadas; ou empate."""
    def moves(stats):
        if "total_moves" in stats:
            return stats["total_moves"]
        return stats.get("mean_moves") or 0.0

    left_key = (int(left_stats.get("solved", 0)),
                -int(left_stats.get("repetitions", 0)),
                -float(moves(left_stats)))
    right_key = (int(right_stats.get("solved", 0)),
                 -int(right_stats.get("repetitions", 0)),
                 -float(moves(right_stats)))
    if left_key > right_key:
        return "left"
    if right_key > left_key:
        return "right"
    return "tie"

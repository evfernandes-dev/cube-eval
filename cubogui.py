"""Interface gráfica escura do cubo 2×2 com visualização 3D interativa."""

import argparse
import math
import os
import queue
import random
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk

import agent
import cube
import cuboeval
import rags

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results.jsonl"
DEFAULT_COMPARE_OUTPUT = ROOT / "results_compare.jsonl"
BENCHMARK_TOTAL = len(agent.CONDITIONS) * 20
COMPARE_ALL = "all"
COMPARE_LEFT_DEFAULT = "flash"
COMPARE_RIGHT_DEFAULT = "fast"

BG = "#08090c"
PANEL = "#101319"
FIELD = "#0b0d12"
BORDER = "#1f2430"
BORDER_SOFT = "#171b24"
TRACK = "#161a22"
INK = "#edf0f6"
MUTED = "#8b93a5"
SOFT = "#5b6375"
ACCENT = "#94a3ff"
SUCCESS = "#4ade80"
WARNING = "#fbbf24"
DANGER = "#f87171"
TILE = "#1c2029"
VIEW_BG = "#0b0d12"

STICKER_COLORS = {
    "W": "#f2f0ea",
    "R": "#e23b30",
    "G": "#2fb35c",
    "Y": "#f6c42f",
    "O": "#f5871f",
    "B": "#3f7fe8",
}

CAMERA_DISTANCE = 6.5
STICKER_HALF = 0.43
DEFAULT_YAW = -0.52
DEFAULT_PITCH = 0.38

FACE_FRAMES = {
    "U": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "R": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "F": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "D": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "L": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "B": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
}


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


def compare_record(game, case, side, strategy_key, strategy_name,
                   temperature, seed):
    """Monta o registro JSONL de uma partida da aba Comparar."""
    return {
        "case_id": case["case_id"],
        "initial_state": case["state"],
        "difficulty": int(case["distance"]),
        "side": side,
        "strategy": strategy_key,
        "strategy_name": strategy_name,
        "model": agent.MODEL,
        "temperature": float(temperature),
        "seed": int(seed),
        "limit": int(game["limit"]),
        "seeds": list(game["seeds"]),
        "retrievals": game["retrievals"],
        "moves": game["moves"],
        "states": game["states"],
        "history": game["history"],
        "repetitions": int(game["repetitions"]),
        "status": game["status"],
        "total_moves": int(game["total_moves"]),
        "error": game["error"],
    }


def _compare_record_side(record, left_key, right_key):
    """Descobre o lado do registro e confere a estratégia configurada."""
    side = record.get("side")
    strategy = record.get("strategy")
    if side in ("left", "right"):
        expected = left_key if side == "left" else right_key
        if strategy != expected:
            raise ValueError("estratégia do registro não bate com o lado")
        return side
    if left_key != right_key:
        if strategy == left_key:
            return "left"
        if strategy == right_key:
            return "right"
    raise ValueError("registro sem lado compatível")


def check_compare_records(records, cases, seed, temperature,
                          left_key, right_key):
    """Valida registros salvos e devolve os pares (case_id, lado) prontos."""
    case_by_id = {case["case_id"]: case for case in cases}
    required = ("case_id", "initial_state", "difficulty", "strategy",
                "model", "temperature", "seed", "limit", "seeds",
                "retrievals", "moves", "states", "history", "repetitions",
                "status", "total_moves", "error")
    done = set()
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"registro {index} não é um objeto JSON")
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"registro {index} sem campos: "
                             + ", ".join(missing))
        if record["model"] != agent.MODEL:
            raise ValueError("registro de outro modelo; não dá para retomar")
        if int(record["seed"]) != int(seed):
            raise ValueError("semente diferente; não dá para retomar")
        if abs(float(record["temperature"]) - float(temperature)) > 1e-9:
            raise ValueError("temperatura diferente; não dá para retomar")
        if int(record["limit"]) != int(agent.MAX_MOVES):
            raise ValueError("limite diferente; não dá para retomar")
        side = _compare_record_side(record, left_key, right_key)
        case = case_by_id.get(record["case_id"])
        if case is None:
            raise ValueError(f"caso desconhecido: {record['case_id']!r}")
        if record["initial_state"] != case["state"]:
            raise ValueError(
                f"estado inicial não bate com {record['case_id']}")
        if int(record["difficulty"]) != int(case["distance"]):
            raise ValueError(
                f"dificuldade não bate com {record['case_id']}")
        key = (record["case_id"], side)
        if key in done:
            raise ValueError(f"registro duplicado para {key}")
        done.add(key)
    return done


def _compare_game_result(game, side, case, strategy_key, strategy_name,
                         temperature, seed):
    """Fecha o dicionário de resultado de um lado da comparação."""
    moves = list(game["moves"])
    extra_moves = None
    if game["status"] == "solved":
        extra_moves = len(moves) - int(case["distance"])
    return {
        "initial_state": game["initial_state"],
        "temperature": temperature,
        "seed": seed,
        "model": agent.MODEL,
        "difficulty": int(case["distance"]),
        "side": side,
        "strategy": strategy_key,
        "strategy_name": strategy_name,
        "moves": moves,
        "states": list(game["states"]),
        "history": list(game["history"]),
        "status": game["status"],
        "total_moves": len(moves),
        "repetitions": int(game["repetitions"]),
        "extra_moves": extra_moves,
        "limit": int(agent.MAX_MOVES),
        "seeds": list(game["seeds"]),
        "retrievals": list(game["retrievals"]),
        "error": game["error"],
    }


def run_compare(params, stop_event=None, emit=None, ask=None):
    """Roda a comparação alternada sem depender da interface gráfica.

    Usa o mesmo estado, passos, registros e placar da aba Comparar. Emite as
    mesmas mensagens da fila da GUI quando emit é informado e devolve o
    dicionário final do compare_done.
    """
    if stop_event is None:
        stop_event = threading.Event()

    def send(message):
        if emit is not None:
            emit(message)

    left_key = params["left_key"]
    right_key = params["right_key"]
    cases = params["cases"]
    examples = params["examples"]
    seed = params["seed"]
    temperature = params["temperature"]
    mode_all = params["mode_all"]
    output = params["output"]
    existing = params["existing"]
    all_records = list(existing)
    collected = []
    stopped = False
    error = None
    left_strategy_name = left_key
    right_strategy_name = right_key
    try:
        left_strategy = rags.load(left_key)
        right_strategy = rags.load(right_key)
        left_strategy_name = left_strategy.NAME
        right_strategy_name = right_strategy.NAME
        strategies = {
            "left": (left_key, left_strategy),
            "right": (right_key, right_strategy),
        }
        existing_by_key = {}
        if mode_all:
            for record in existing:
                side = _compare_record_side(record, left_key, right_key)
                existing_by_key[(record["case_id"], side)] = record
        for case_index, case in enumerate(cases):
            if stop_event.is_set():
                stopped = True
                break
            case_id = case["case_id"]
            existing_sides = {
                "left": existing_by_key.get((case_id, "left")),
                "right": existing_by_key.get((case_id, "right")),
            }
            if (mode_all and existing_sides["left"] is not None
                    and existing_sides["right"] is not None):
                send(("compare_progress", case_index + 1, len(cases),
                      case_id))
                continue
            send(("compare_case_start", case_index, len(cases), case))
            side_games = {}
            for side_name in ("left", "right"):
                if existing_sides[side_name] is not None:
                    side_games[side_name] = existing_sides[side_name]
                else:
                    side_games[side_name] = agent.new_game_state(
                        case["state"])
            games = {
                "left": existing_sides["left"],
                "right": existing_sides["right"],
            }
            for step_number in range(1, agent.MAX_MOVES + 1):
                if stop_event.is_set():
                    stopped = True
                    break
                any_active = False
                for side_name in ("left", "right"):
                    if games[side_name] is not None:
                        continue
                    state_game = side_games[side_name]
                    any_active = True
                    if stop_event.is_set():
                        stopped = True
                        break
                    strategy_key, strategy_module = strategies[side_name]
                    event = agent.play_step(
                        state_game, temperature, seed, step_number,
                        case_index=case_index, examples=examples,
                        strategy=strategy_module, ask=ask)
                    if event is not None:
                        send(("compare_step", side_name, event))
                    finished = (
                        event is None
                        or event["status"] == "solved"
                        or step_number >= agent.MAX_MOVES
                        or len(state_game["moves"]) >= agent.MAX_MOVES
                    )
                    if finished:
                        game_result = _compare_game_result(
                            state_game, side_name, case, strategy_key,
                            strategy_module.NAME, temperature, seed)
                        games[side_name] = game_result
                        send(("compare_side_finished", side_name,
                              game_result))
                if stopped:
                    break
                if not any_active:
                    break
                if (games["left"] is not None
                        and games["right"] is not None):
                    break
            if stopped:
                break
            if games["left"] is None or games["right"] is None:
                stopped = True
                break
            if mode_all:
                for side_name in ("left", "right"):
                    if existing_sides[side_name] is not None:
                        continue
                    strategy_key, strategy_module = strategies[side_name]
                    record = compare_record(
                        games[side_name], case, side_name, strategy_key,
                        strategy_module.NAME, temperature, seed)
                    agent.write_record(output, record)
                    all_records.append(record)
            else:
                collected.extend([games["left"], games["right"]])
            send(("compare_progress", case_index + 1, len(cases), case_id))
    except agent.OllamaError as exc:
        error = f"falha do serviço: {exc}"
    except Exception as exc:
        error = f"erro inesperado: {exc}"
    if mode_all:
        left_games = []
        right_games = []
        for record in all_records:
            try:
                side = _compare_record_side(record, left_key, right_key)
            except ValueError:
                continue
            if side == "left":
                left_games.append(record)
            else:
                right_games.append(record)
    else:
        left_games = [game for game in collected
                      if game.get("side") == "left"]
        right_games = [game for game in collected
                       if game.get("side") == "right"]
    left_stats = compare_stats(left_games, examples)
    right_stats = compare_stats(right_games, examples)
    winner = compare_winner(left_stats, right_stats)
    result = {
        "left_games": left_games,
        "right_games": right_games,
        "left_stats": left_stats,
        "right_stats": right_stats,
        "winner": winner,
        "stopped": stopped,
        "error": error,
        "mode_all": mode_all,
        "output": output,
        "records": list(all_records) if mode_all else [],
        "left_strategy": left_key,
        "right_strategy": right_key,
        "left_strategy_name": left_strategy_name,
        "right_strategy_name": right_strategy_name,
        "temperature": float(temperature),
        "seed": int(seed),
    }
    send(("compare_done", result))
    return result


def face_grid(state):
    """Cada face vira duas linhas de duas cores, na ordem U R F D L B."""
    clean = cube.validate_state(state)
    return {
        face: [clean[start:start + 2], clean[start + 2:start + 4]]
        for face, start in zip(cube.FACES, range(0, 24, 4))
    }


def _chamfer(points, ratio=0.1):
    result = []
    count = len(points)
    for index in range(count):
        px, py = points[index - 1]
        cx, cy = points[index]
        nx, ny = points[(index + 1) % count]
        result.append((cx + (px - cx) * ratio, cy + (py - cy) * ratio))
        result.append((cx + (nx - cx) * ratio, cy + (ny - cy) * ratio))
    return result


def _rotate(point, yaw, pitch):
    x, y, z = point
    cy, sy = math.cos(yaw), math.sin(yaw)
    x, z = x * cy + z * sy, -x * sy + z * cy
    cp, sp = math.cos(pitch), math.sin(pitch)
    y, z = y * cp - z * sp, y * sp + z * cp
    return x, y, z


def cube_polygons(state, yaw, pitch, width, height, zoom=1.0,
                  camera=CAMERA_DISTANCE):
    """Projeta o cubo em perspectiva e devolve (cor, pontos) em ordem de desenho."""
    clean = cube.validate_state(state)
    grid = face_grid(clean)
    max_x = max_y = 0.0001
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                x, y, z = _rotate((sx, sy, sz), yaw, pitch)
                depth = max(camera - z, 0.5)
                max_x = max(max_x, abs(x) / depth)
                max_y = max(max_y, abs(y) / depth)
    top_margin = 26.0
    usable_height = max(height - top_margin, 40.0)
    center_x = width / 2.0
    center_y = top_margin + usable_height / 2.0 + 2.0
    half_width = width * 0.43
    half_height = usable_height * 0.42
    focal = zoom * min(half_width / max_x, half_height / max_y)

    def project(point):
        x, y, z = point
        scale = focal / max(camera - z, 0.5)
        return (center_x + x * scale, center_y - y * scale)

    polygons = []
    for face in cube.FACES:
        right, up, normal = FACE_FRAMES[face]
        rr = _rotate(right, yaw, pitch)
        ru = _rotate(up, yaw, pitch)
        rn = _rotate(normal, yaw, pitch)
        if rn[2] * camera <= 1.0:
            continue

        def point_on_face(u, v):
            return (rn[0] + rr[0] * u + ru[0] * v,
                    rn[1] + rr[1] * u + ru[1] * v,
                    rn[2] + rr[2] * u + ru[2] * v)

        tile = [project(point_on_face(u, v))
                for u, v in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        polygons.append((TILE, tile))
        for row in range(2):
            for col in range(2):
                center_u = col - 0.5
                center_v = 0.5 - row
                sticker = [
                    project(point_on_face(center_u + du, center_v + dv))
                    for du, dv in ((-STICKER_HALF, STICKER_HALF),
                                   (STICKER_HALF, STICKER_HALF),
                                   (STICKER_HALF, -STICKER_HALF),
                                   (-STICKER_HALF, -STICKER_HALF))
                ]
                polygons.append((STICKER_COLORS[grid[face][row][col]],
                                 _chamfer(sticker)))
    return polygons


def canvas_size(canvas):
    width = canvas.winfo_width()
    height = canvas.winfo_height()
    if width <= 1:
        width = int(float(canvas.cget("width")))
    if height <= 1:
        height = int(float(canvas.cget("height")))
    return width, height


def draw_cube_3d(canvas, state, yaw, pitch, zoom=1.0):
    width, height = canvas_size(canvas)
    canvas.delete("all")
    for color, points in cube_polygons(state, yaw, pitch, width, height, zoom):
        canvas.create_polygon(points, fill=color, outline=color, width=1)


class CubeViewer(tk.Frame):
    """Cubo 3D com orientação controlada pelo mouse."""

    def __init__(self, parent, state, font_tag):
        super().__init__(parent, bg=BG)
        self.state = state
        self.caption = "INICIAL"
        self.caption_color = MUTED
        self._font_tag = font_tag
        self.yaw = DEFAULT_YAW
        self.pitch = DEFAULT_PITCH
        self.zoom = 1.0
        self._vx = 0.0
        self._vy = 0.0
        self._dragging = False
        self._last = None
        self._spin_id = None
        self.canvas = tk.Canvas(self, bg=VIEW_BG, width=900, height=380,
                                highlightthickness=1, highlightbackground=BORDER,
                                highlightcolor=BORDER, bd=0, cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        self._bind(self.canvas)
        self.render()

    def _bind(self, canvas):
        canvas.bind("<ButtonPress-1>", self._press)
        canvas.bind("<B1-Motion>", self._drag)
        canvas.bind("<ButtonRelease-1>", self._release)
        canvas.bind("<Double-Button-1>", lambda _event: self.reset_view())
        canvas.bind("<MouseWheel>", lambda event: self._wheel(event.delta))
        canvas.bind("<Button-4>", lambda _event: self._wheel(120))
        canvas.bind("<Button-5>", lambda _event: self._wheel(-120))
        canvas.bind("<Configure>", lambda _event: self.render())

    def set_state(self, state, caption=None, caption_color=None):
        self.state = state
        if caption is not None:
            self.caption = caption
        if caption_color is not None:
            self.caption_color = caption_color
        self.render()

    def _cancel_spin(self):
        if self._spin_id is not None:
            try:
                self.after_cancel(self._spin_id)
            except tk.TclError:
                pass
            self._spin_id = None

    def _press(self, event):
        self._cancel_spin()
        self._dragging = True
        self._last = (event.x, event.y)
        self._vx = 0.0
        self._vy = 0.0

    def _drag(self, event):
        if not self._dragging or self._last is None:
            return
        dx = event.x - self._last[0]
        dy = event.y - self._last[1]
        self._last = (event.x, event.y)
        step_x = dx * 0.012
        step_y = dy * 0.012
        self.yaw += step_x
        self.pitch += step_y
        self._vx = 0.5 * self._vx + 0.5 * step_x
        self._vy = 0.5 * self._vy + 0.5 * step_y
        self.render()

    def _release(self, _event):
        self._dragging = False
        self._last = None
        self._vx *= 0.6
        self._vy *= 0.6
        if abs(self._vx) + abs(self._vy) > 0.0008:
            self._spin()

    def _spin(self):
        self._spin_id = None
        if self._dragging:
            return
        self.yaw += self._vx
        self.pitch += self._vy
        self._vx *= 0.9
        self._vy *= 0.9
        self.render()
        if abs(self._vx) + abs(self._vy) > 0.0008:
            self._spin_id = self.after(16, self._spin)
        else:
            self._vx = self._vy = 0.0

    def _wheel(self, delta):
        if not delta:
            return
        factor = 1.0015 ** float(delta)
        self.zoom = max(0.65, min(1.6, self.zoom * factor))
        self.render()

    def reset_view(self):
        self._cancel_spin()
        self.yaw = DEFAULT_YAW
        self.pitch = DEFAULT_PITCH
        self.zoom = 1.0
        self._vx = self._vy = 0.0
        self.render()

    def render(self):
        draw_cube_3d(self.canvas, self.state, self.yaw, self.pitch, self.zoom)
        self.canvas.create_text(16, 12, anchor="nw", text=self.caption,
                                fill=self.caption_color, font=self._font_tag)


class Segmented(tk.Frame):
    """Grupo de botões exclusivos com aparência de controle segmentado."""

    def __init__(self, parent, variable, options, command=None, *,
                 font=None, bg=FIELD, fg=MUTED, selected_bg=INK,
                 selected_fg="#0b0c0f", hover="#1a1f2a", border=BORDER,
                 padx=12, pady=5):
        super().__init__(parent, bg=border, highlightthickness=0, bd=0)
        self.variable = variable
        self.command = command
        self._colors = {
            "bg": bg, "fg": fg, "selected_bg": selected_bg,
            "selected_fg": selected_fg, "hover": hover, "disabled_fg": SOFT,
        }
        self._enabled = True
        self._hovered = None
        self._inner = tk.Frame(self, bg=bg)
        self._inner.pack(fill="both", expand=True, padx=1, pady=1)
        self._buttons = {}
        for value, label in options:
            button = tk.Button(
                self._inner, text=label, font=font, bd=0, relief="flat",
                highlightthickness=0, padx=padx, pady=pady, cursor="hand2",
                takefocus=True, command=lambda v=value: self._choose(v))
            button.pack(side="left", fill="x", expand=True)
            button.bind("<Enter>", lambda _e, v=value: self._set_hover(v))
            button.bind("<Leave>", lambda _e, v=value: self._set_hover(None))
            self._buttons[value] = button
        if self.variable is not None:
            self.variable.trace_add("write", self._on_change)
        self._paint()

    def _is_selected(self, value):
        try:
            return self.variable.get() == value
        except tk.TclError:
            return False

    def _choose(self, value):
        if not self._enabled:
            return
        if not self._is_selected(value):
            self.variable.set(value)
        if self.command is not None:
            self.command(value)

    def _set_hover(self, value):
        self._hovered = value
        self._paint()

    def _on_change(self, *_args):
        self._paint()

    def _paint(self):
        colors = self._colors
        for value, button in self._buttons.items():
            if not self._enabled:
                background, foreground = colors["bg"], colors["disabled_fg"]
            elif self._is_selected(value):
                background, foreground = colors["selected_bg"], colors["selected_fg"]
            elif self._hovered == value:
                background, foreground = colors["hover"], colors["fg"]
            else:
                background, foreground = colors["bg"], colors["fg"]
            button.configure(
                bg=background, fg=foreground,
                activebackground=background, activeforeground=foreground,
                disabledforeground=colors["disabled_fg"],
                cursor="hand2" if self._enabled else "arrow",
                state="normal" if self._enabled else "disabled")

    def set_enabled(self, enabled):
        self._enabled = bool(enabled)
        if not enabled:
            self._hovered = None
        self._paint()

    def get(self):
        return self.variable.get()


class CubeApp:
    def __init__(self, root, ask=None, info=None):
        self.root = root
        self.ask = ask
        self.info = info
        self.busy = None
        self._messages = queue.Queue()
        self._poll_id = None
        self._examples = None
        self._bench_params = None
        self.active_tab = "partida"
        self.last_game = None
        self.initial_state = cube.SOLVED
        self.current_state = cube.SOLVED
        self.difficulty = tk.IntVar(value=2)
        self.rag = tk.StringVar(value="2")
        self.temperature = tk.StringVar(value="0.5")
        self.seed = tk.StringVar(value="42")
        self.attempts = tk.StringVar(value="1")
        self.bench_seed = tk.StringVar(value=str(agent.BENCHMARK_SEED))
        self.bench_output = tk.StringVar(value=str(DEFAULT_OUTPUT))
        self.bench_resume = tk.BooleanVar(value=True)
        self.compare_difficulty = tk.StringVar(value="2")
        self.compare_temperature = tk.StringVar(value="0.5")
        self.compare_seed = tk.StringVar(value="42")
        self.compare_left_strategy = tk.StringVar(
            value=COMPARE_LEFT_DEFAULT)
        self.compare_right_strategy = tk.StringVar(
            value=COMPARE_RIGHT_DEFAULT)
        self.compare_resume = tk.BooleanVar(value=True)
        self.compare_output = DEFAULT_COMPARE_OUTPUT
        self.last_compare = None
        self.compare_winner = None
        self._compare_stop = None
        try:
            self._scale = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        except tk.TclError:
            self._scale = 1.0
        self._setup_fonts()
        self._setup_window()
        self._setup_style()
        self._build()
        self._wire_preview()
        self._refresh_preview()
        self._wire_compare_preview()
        self._refresh_compare_preview()
        self._show_benchmark_summary([])
        self._load_existing_benchmark()

    def _setup_fonts(self):
        available = set(tkfont.families(self.root))
        default = tkfont.nametofont("TkDefaultFont").actual("family")

        def family(*names):
            for name in names:
                if name in available:
                    return name
            return default

        body = family("Segoe UI", "Helvetica Neue", "DejaVu Sans", "Arial")
        strong = family("Segoe UI Semibold", "Segoe UI", "DejaVu Sans", "Arial")
        display = family("Bahnschrift SemiBold", "Bahnschrift",
                         "Segoe UI Semibold", "Segoe UI", "DejaVu Sans")
        mono = family("Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Courier New")

        def strong_font(size):
            if strong == body:
                return (strong, size, "bold")
            return (strong, size)

        def display_font(size):
            if display == "Bahnschrift SemiBold":
                return (display, size)
            return (display, size, "bold")

        self.font_body = (body, 10)
        self.font_body_bold = strong_font(10)
        self.font_section = strong_font(11)
        self.font_small = (body, 9)
        self.font_small_bold = strong_font(9)
        self.font_tag = strong_font(8)
        self.font_tab = (body, 10)
        self.font_tab_active = strong_font(10)
        self.font_display = display_font(22)
        self.font_mono = (mono, 9)
        self.font_mono_bold = (mono, 9, "bold")

    def _setup_window(self):
        self.root.title("evalcube · cubo 2×2")
        self.root.configure(bg=BG)
        scale = self._scale
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        width = min(int(1020 * scale), max(int(880 * scale),
                                           screen_width - int(40 * scale)))
        height = min(int(730 * scale), max(int(670 * scale),
                                           screen_height - int(110 * scale)))
        x = max(0, (screen_width - width) // 2)
        y = max(0, (screen_height - height) // 2 - int(8 * scale))
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(int(880 * scale), int(660 * scale))

    def _setup_style(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        for name in ("Field.TEntry", "Field.TSpinbox"):
            style.configure(
                name, fieldbackground=FIELD, foreground=INK, bordercolor=BORDER,
                lightcolor=BORDER, darkcolor=BORDER, insertcolor=INK,
                padding=(8, 5), relief="flat", arrowcolor=MUTED)
            style.map(
                name, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
                darkcolor=[("focus", ACCENT)],
                fieldbackground=[("disabled", "#12151c")],
                foreground=[("disabled", SOFT)])
        style.configure(
            "Primary.TButton", font=self.font_body_bold, background=INK,
            foreground="#0b0c0f", bordercolor=INK, lightcolor=INK, darkcolor=INK,
            focuscolor=INK, padding=(16, 8), relief="flat")
        style.map(
            "Primary.TButton",
            background=[("disabled", "#262b36"), ("pressed", "#ffffff"),
                        ("active", "#ffffff")],
            foreground=[("disabled", "#6b7385")],
            bordercolor=[("disabled", "#262b36")],
            lightcolor=[("disabled", "#262b36")],
            darkcolor=[("disabled", "#262b36")])
        style.configure(
            "Secondary.TButton", font=self.font_small_bold, background=TRACK,
            foreground=MUTED, bordercolor=BORDER, lightcolor=TRACK,
            darkcolor=TRACK, focuscolor=TRACK, padding=(9, 6), relief="flat")
        style.map(
            "Secondary.TButton",
            background=[("disabled", "#12151c"), ("pressed", "#222836"),
                        ("active", "#1c2230")],
            foreground=[("active", INK), ("disabled", SOFT)],
            bordercolor=[("disabled", BORDER)],
            lightcolor=[("active", "#1c2230"), ("disabled", "#12151c")],
            darkcolor=[("active", "#1c2230"), ("disabled", "#12151c")])
        style.configure(
            "Field.TCombobox", fieldbackground=FIELD, background=TRACK,
            foreground=INK, arrowcolor=MUTED, bordercolor=BORDER,
            lightcolor=BORDER, darkcolor=BORDER, selectbackground=FIELD,
            selectforeground=INK, padding=(6, 4), relief="flat")
        style.map(
            "Field.TCombobox",
            fieldbackground=[("readonly", FIELD), ("disabled", "#12151c")],
            foreground=[("readonly", INK), ("disabled", SOFT)],
            bordercolor=[("focus", ACCENT)],
            lightcolor=[("focus", ACCENT)], darkcolor=[("focus", ACCENT)],
            selectbackground=[("readonly", FIELD)],
            selectforeground=[("readonly", INK)])
        style.configure(
            "Card.TCheckbutton", background=PANEL, foreground=MUTED,
            font=self.font_small, focuscolor=PANEL, padding=(0, 4),
            indicatorcolor=FIELD)
        style.map("Card.TCheckbutton", background=[("active", PANEL)],
                  foreground=[("disabled", SOFT)],
                  indicatorcolor=[("selected", ACCENT)])
        style.configure(
            "App.Horizontal.TProgressbar", troughcolor=TRACK, background=ACCENT,
            bordercolor=TRACK, lightcolor=ACCENT, darkcolor=ACCENT, thickness=8)
        style.configure(
            "App.Treeview", background=PANEL, fieldbackground=PANEL,
            foreground=INK, rowheight=28, font=self.font_body, borderwidth=0,
            relief="flat")
        style.map("App.Treeview", background=[("selected", "#1c2230")],
                  foreground=[("selected", INK)])
        style.configure(
            "App.Treeview.Heading", background=TRACK, foreground=MUTED,
            font=self.font_small_bold, relief="flat", padding=(8, 6),
            borderwidth=0)
        style.map("App.Treeview.Heading", background=[("active", TRACK)])
        style.layout("App.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

    def _card(self, parent):
        return tk.Frame(parent, bg=PANEL, highlightthickness=1,
                        highlightbackground=BORDER, highlightcolor=BORDER)

    def _build(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=16, pady=(12, 8))
        brand = tk.Frame(header, bg=BG)
        brand.pack(side="left", anchor="w")
        tk.Label(brand, text="evalcube", font=self.font_display, fg=INK,
                 bg=BG).pack(anchor="w")
        tk.Label(brand, text="cubo 2×2 · você escolhe, o Qwen joga",
                 font=self.font_small, fg=MUTED, bg=BG).pack(anchor="w")

        nav = tk.Frame(header, bg=PANEL, highlightthickness=1,
                       highlightbackground=BORDER_SOFT)
        nav.pack(side="right", anchor="center")
        self.tab_buttons = {}
        for name, label in (("partida", "Partida"),
                            ("benchmark", "Benchmark"),
                            ("comparar", "Comparar")):
            button = tk.Button(
                nav, text=label, font=self.font_tab, bd=0, relief="flat",
                highlightthickness=0, padx=18, pady=7, cursor="hand2",
                command=lambda n=name: self.show_tab(n))
            button.pack(side="left")
            self.tab_buttons[name] = button

        self.content = tk.Frame(self.root, bg=BG)
        self.content.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self.content.rowconfigure(0, weight=1)
        self.content.columnconfigure(0, weight=1)
        self.tabs = {}
        for name in ("partida", "benchmark", "comparar"):
            frame = tk.Frame(self.content, bg=BG)
            frame.grid(row=0, column=0, sticky="nsew")
            self.tabs[name] = frame
        self._build_partida(self.tabs["partida"])
        self._build_benchmark(self.tabs["benchmark"])
        self._build_compare(self.tabs["comparar"])
        self.show_tab("partida")

    def show_tab(self, name):
        self.tabs[name].tkraise()
        self.active_tab = name
        for key, button in self.tab_buttons.items():
            if key == name:
                button.configure(bg="#1d2330", fg=INK,
                                 activebackground="#1d2330", activeforeground=INK,
                                 font=self.font_tab_active)
            else:
                button.configure(bg=PANEL, fg=MUTED, activebackground=TRACK,
                                 activeforeground=INK, font=self.font_tab)

    def _build_partida(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        strip = self._card(tab)
        strip.grid(row=0, column=0, sticky="ew")
        form = tk.Frame(strip, bg=PANEL)
        form.pack(fill="x", padx=14, pady=10)
        form.columnconfigure(5, weight=1)

        def field_label(text, column):
            tk.Label(form, text=text, font=self.font_tag, fg=SOFT,
                     bg=PANEL).grid(row=0, column=column, sticky="w",
                                    padx=(0, 14), pady=(0, 4))

        field_label("DIFICULDADE", 0)
        self.difficulty_seg = Segmented(
            form, self.difficulty, [(1, "1"), (2, "2"), (3, "3")],
            font=self.font_small_bold)
        self.difficulty_seg.grid(row=1, column=0, sticky="w", padx=(0, 14))

        field_label("RAG · EXEMPLOS", 1)
        self.rag_seg = Segmented(
            form, self.rag,
            [("off", "off"), ("1", "1"), ("2", "2"), ("3", "3"),
             ("all", "todos")],
            font=self.font_small_bold)
        self.rag_seg.grid(row=1, column=1, sticky="w", padx=(0, 14))

        field_label("TEMPERATURA", 2)
        self.temp_entry = ttk.Entry(form, textvariable=self.temperature,
                                    width=6, style="Field.TEntry",
                                    font=self.font_mono)
        self.temp_entry.grid(row=1, column=2, sticky="w", padx=(0, 14))

        field_label("SEMENTE", 3)
        seed_box = tk.Frame(form, bg=PANEL)
        seed_box.grid(row=1, column=3, sticky="w", padx=(0, 14))
        self.seed_entry = ttk.Entry(seed_box, textvariable=self.seed, width=7,
                                    style="Field.TEntry", font=self.font_mono)
        self.seed_entry.pack(side="left")
        self.sort_button = ttk.Button(seed_box, text="sortear",
                                      style="Secondary.TButton",
                                      command=self._sort_cube)
        self.sort_button.pack(side="left", padx=(6, 0))

        field_label("TENTATIVAS", 4)
        self.attempts_spin = ttk.Spinbox(
            form, from_=1, to=5, textvariable=self.attempts, width=4,
            style="Field.TSpinbox", font=self.font_mono)
        self.attempts_spin.grid(row=1, column=4, sticky="w", padx=(0, 14))

        self.play_button = ttk.Button(form, text="Jogar partida",
                                      style="Primary.TButton",
                                      command=self.start_game)
        self.play_button.grid(row=1, column=6, sticky="e")

        self.viewer = CubeViewer(tab, self.initial_state, self.font_tag)
        self.viewer.grid(row=1, column=0, sticky="nsew", pady=(10, 0))

        tk.Label(tab, text="arraste para girar · role para ampliar · dois "
                           "cliques centralizam",
                 font=self.font_small, fg=SOFT, bg=BG).grid(row=2, column=0,
                                                            pady=(6, 0))

        bottom = self._card(tab)
        bottom.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        inner = tk.Frame(bottom, bg=PANEL)
        inner.pack(fill="x", padx=14, pady=(10, 12))
        top = tk.Frame(inner, bg=PANEL)
        top.pack(fill="x")
        self.status_title = tk.Label(top, text="Pronto para jogar",
                                     font=self.font_section, fg=INK, bg=PANEL,
                                     anchor="w", justify="left")
        self.status_title.pack(side="left")
        self.stats_label = tk.Label(top, text="", font=self.font_mono, fg=MUTED,
                                    bg=PANEL, anchor="e", justify="right")
        self.stats_label.pack(side="right")
        self.retrieved_label = tk.Label(inner, text="", font=self.font_small,
                                        fg=MUTED, bg=PANEL, anchor="w",
                                        justify="left", wraplength=880)
        self.retrieved_label.pack(fill="x", pady=(3, 0))
        self.log_text = tk.Text(
            inner, height=5, bg=FIELD, fg="#b6bdcc", font=self.font_mono,
            relief="flat", highlightthickness=1, highlightbackground=BORDER_SOFT,
            padx=10, pady=8, wrap="word", insertwidth=0)
        self.log_text.pack(fill="x", pady=(8, 0))
        self.log_text.tag_configure("muted", foreground=MUTED)
        self.log_text.tag_configure("ok", foreground=SUCCESS)
        self.log_text.tag_configure("warn", foreground=WARNING)
        self.log_text.tag_configure("err", foreground=DANGER)
        self.log_text.configure(state="disabled")

    def _build_benchmark(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        controls = self._card(tab)
        controls.grid(row=0, column=0, sticky="ew")
        inner = tk.Frame(controls, bg=PANEL)
        inner.pack(fill="x", padx=14, pady=12)
        top = tk.Frame(inner, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text="Benchmark", font=self.font_section, fg=INK,
                 bg=PANEL).pack(side="left")
        tk.Label(top, text="120 partidas · 6 condições · 20 casos pareados",
                 font=self.font_small, fg=MUTED, bg=PANEL).pack(side="right")

        row = tk.Frame(inner, bg=PANEL)
        row.pack(fill="x", pady=(10, 0))
        tk.Label(row, text="Semente", font=self.font_small, fg=MUTED,
                 bg=PANEL).pack(side="left")
        self.bench_seed_entry = ttk.Entry(row, textvariable=self.bench_seed,
                                          width=7, style="Field.TEntry",
                                          font=self.font_mono)
        self.bench_seed_entry.pack(side="left", padx=(8, 16))
        tk.Label(row, text="Arquivo", font=self.font_small, fg=MUTED,
                 bg=PANEL).pack(side="left")
        self.bench_output_entry = ttk.Entry(row, textvariable=self.bench_output,
                                            style="Field.TEntry",
                                            font=self.font_mono)
        self.bench_output_entry.pack(side="left", fill="x", expand=True,
                                     padx=(8, 16))
        self.resume_check = ttk.Checkbutton(
            row, text="Retomar se existir", variable=self.bench_resume,
            style="Card.TCheckbutton")
        self.resume_check.pack(side="left", padx=(0, 12))
        self.run_bench_button = ttk.Button(row, text="Rodar benchmark",
                                           style="Primary.TButton",
                                           command=self.start_benchmark)
        self.run_bench_button.pack(side="left")

        progress_row = tk.Frame(inner, bg=PANEL)
        progress_row.pack(fill="x", pady=(10, 0))
        self.progress = ttk.Progressbar(
            progress_row, style="App.Horizontal.TProgressbar",
            mode="determinate", maximum=BENCHMARK_TOTAL, value=0)
        self.progress.pack(side="left", fill="x", expand=True)
        self.progress_label = tk.Label(
            progress_row, text=f"0/{BENCHMARK_TOTAL}", font=self.font_mono,
            fg=MUTED, bg=PANEL, width=8, anchor="e")
        self.progress_label.pack(side="left", padx=(10, 0))
        self.bench_status = tk.Label(
            inner, text="Aguardando.", font=self.font_small, fg=MUTED, bg=PANEL,
            anchor="w", justify="left", wraplength=900)
        self.bench_status.pack(fill="x", pady=(8, 0))

        results = self._card(tab)
        results.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        results_inner = tk.Frame(results, bg=PANEL)
        results_inner.pack(fill="both", expand=True, padx=14, pady=12)
        head = tk.Frame(results_inner, bg=PANEL)
        head.pack(fill="x")
        tk.Label(head, text="Resultados", font=self.font_section, fg=INK,
                 bg=PANEL).pack(side="left")
        tk.Label(head, text="por condição · 20 casos cada", font=self.font_small,
                 fg=MUTED, bg=PANEL).pack(side="right")

        columns = ("rag", "temp", "solved", "repeated", "invalid", "moves", "extra")
        headings = {
            "rag": ("RAG", 96), "temp": ("Temp", 60),
            "solved": ("Resolvidos", 150), "repeated": ("Repetição", 96),
            "invalid": ("Inválidas", 78), "moves": ("Giros", 64),
            "extra": ("Extras", 64),
        }
        self.table = ttk.Treeview(results_inner, columns=columns, show="headings",
                                  height=6, style="App.Treeview",
                                  selectmode="none")
        for key in columns:
            title, width = headings[key]
            self.table.heading(key, text=title, anchor="center")
            self.table.column(key, width=width, minwidth=width, anchor="center",
                              stretch=(key == "solved"))
        self.table.tag_configure("odd", background="#0d1015")
        self.table.pack(fill="x", pady=(8, 0))

        tk.Frame(results_inner, bg=BORDER_SOFT, height=1).pack(fill="x",
                                                               pady=(10, 8))
        self.rag_effect_label = tk.Label(
            results_inner, text="", font=self.font_mono, fg=INK, bg=PANEL,
            anchor="w", justify="left", wraplength=900)
        self.rag_effect_label.pack(fill="x")
        tk.Label(results_inner, text="Acertos por distância inicial (resolvidos/total)",
                 font=self.font_small_bold, fg=MUTED,
                 bg=PANEL).pack(anchor="w", pady=(8, 2))
        distance_grid = tk.Frame(results_inner, bg=PANEL)
        distance_grid.pack(fill="x")
        self.distance_labels = []
        for index in range(6):
            label = tk.Label(distance_grid, text="", font=self.font_mono, fg=INK,
                             bg=PANEL, anchor="w", justify="left")
            label.grid(row=index // 2, column=index % 2, sticky="w",
                       padx=(0, 24), pady=1)
            self.distance_labels.append(label)

    def _build_compare(self, tab):
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)

        controls = self._card(tab)
        controls.grid(row=0, column=0, sticky="ew")
        inner = tk.Frame(controls, bg=PANEL)
        inner.pack(fill="x", padx=14, pady=10)
        inner.columnconfigure(4, weight=1)

        def field_label(text, column):
            tk.Label(inner, text=text, font=self.font_tag, fg=SOFT,
                     bg=PANEL).grid(row=0, column=column, sticky="w",
                                    padx=(0, 12), pady=(0, 4))

        field_label("DIFICULDADE", 0)
        self.compare_difficulty_seg = Segmented(
            inner, self.compare_difficulty,
            [("1", "1"), ("2", "2"), ("3", "3"),
             (COMPARE_ALL, "Todas (20 casos)")],
            font=self.font_small_bold, padx=8)
        self.compare_difficulty_seg.grid(row=1, column=0, sticky="w",
                                         padx=(0, 12))

        field_label("TEMPERATURA", 1)
        self.compare_temp_entry = ttk.Entry(
            inner, textvariable=self.compare_temperature, width=6,
            style="Field.TEntry", font=self.font_mono)
        self.compare_temp_entry.grid(row=1, column=1, sticky="w",
                                     padx=(0, 12))

        field_label("SEMENTE", 2)
        self.compare_seed_entry = ttk.Entry(
            inner, textvariable=self.compare_seed, width=7,
            style="Field.TEntry", font=self.font_mono)
        self.compare_seed_entry.grid(row=1, column=2, sticky="w",
                                     padx=(0, 12))

        self.compare_resume_check = ttk.Checkbutton(
            inner, text="Retomar", variable=self.compare_resume,
            style="Card.TCheckbutton")
        self.compare_resume_check.grid(row=1, column=3, sticky="w",
                                       padx=(0, 12))

        buttons = tk.Frame(inner, bg=PANEL)
        buttons.grid(row=1, column=5, sticky="e")
        self.compare_button = ttk.Button(
            buttons, text="Comparar", style="Primary.TButton",
            command=self.start_compare)
        self.compare_button.pack(side="left", padx=(0, 6))
        self.compare_stop_button = ttk.Button(
            buttons, text="Parar", style="Secondary.TButton",
            command=self.stop_compare, state="disabled")
        self.compare_stop_button.pack(side="left")

        self.compare_status = tk.Label(
            inner, text="Pronto para comparar.", font=self.font_small,
            fg=MUTED, bg=PANEL, anchor="w", justify="left", wraplength=900)
        self.compare_status.grid(row=2, column=0, columnspan=6, sticky="w",
                                 pady=(8, 0))

        halves = tk.Frame(tab, bg=BG)
        halves.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        halves.rowconfigure(0, weight=1)
        halves.columnconfigure(0, weight=1, uniform="compare")
        halves.columnconfigure(1, weight=1, uniform="compare")
        options = rags.available() or [COMPARE_LEFT_DEFAULT,
                                       COMPARE_RIGHT_DEFAULT]
        initial = cube.SOLVED
        (self.compare_left_panel, self.compare_left_strategy_combo,
         self.compare_left_viewer, self.compare_left_stats_label,
         self.compare_left_log_text) = self._build_compare_side(
            halves, "left", "ESQUERDA", self.compare_left_strategy, options,
            initial)
        (self.compare_right_panel, self.compare_right_strategy_combo,
         self.compare_right_viewer, self.compare_right_stats_label,
         self.compare_right_log_text) = self._build_compare_side(
            halves, "right", "DIREITA", self.compare_right_strategy, options,
            initial)

        score = self._card(tab)
        score.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        score_inner = tk.Frame(score, bg=PANEL)
        score_inner.pack(fill="x", padx=14, pady=10)
        head = tk.Frame(score_inner, bg=PANEL)
        head.pack(fill="x")
        tk.Label(head, text="Placar", font=self.font_section, fg=INK,
                 bg=PANEL).pack(side="left")
        self.compare_winner_label = tk.Label(
            head, text="Aguardando comparação.", font=self.font_small_bold,
            fg=MUTED, bg=PANEL, anchor="e")
        self.compare_winner_label.pack(side="right")
        self.compare_left_score_label = tk.Label(
            score_inner, text="esquerda: —", font=self.font_mono, fg=MUTED,
            bg=PANEL, anchor="w", justify="left", wraplength=940)
        self.compare_left_score_label.pack(fill="x", pady=(4, 0))
        self.compare_left_difficulty_label = tk.Label(
            score_inner, text="", font=self.font_mono, fg=MUTED, bg=PANEL,
            anchor="w", justify="left")
        self.compare_left_difficulty_label.pack(fill="x")
        self.compare_right_score_label = tk.Label(
            score_inner, text="direita: —", font=self.font_mono, fg=MUTED,
            bg=PANEL, anchor="w", justify="left", wraplength=940)
        self.compare_right_score_label.pack(fill="x", pady=(4, 0))
        self.compare_right_difficulty_label = tk.Label(
            score_inner, text="", font=self.font_mono, fg=MUTED, bg=PANEL,
            anchor="w", justify="left")
        self.compare_right_difficulty_label.pack(fill="x")

    def _build_compare_side(self, parent, side, title, variable, options,
                            initial):
        column = 0 if side == "left" else 1
        padx = (0, 5) if side == "left" else (5, 0)
        panel = self._card(parent)
        panel.grid(row=0, column=column, sticky="nsew", padx=padx)
        inner = tk.Frame(panel, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=10, pady=8)
        inner.columnconfigure(1, weight=1)
        inner.rowconfigure(1, weight=1)
        tk.Label(inner, text=title, font=self.font_tag, fg=SOFT,
                 bg=PANEL).grid(row=0, column=0, sticky="w")
        combo = ttk.Combobox(
            inner, textvariable=variable, values=options, state="readonly",
            width=16, style="Field.TCombobox", font=self.font_mono)
        combo.grid(row=0, column=1, sticky="w", padx=(8, 0))
        viewer = CubeViewer(inner, initial, self.font_tag)
        viewer.canvas.configure(width=320, height=200)
        viewer.grid(row=1, column=0, columnspan=2, sticky="nsew",
                    pady=(6, 4))
        stats_label = tk.Label(
            inner,
            text="giro atual: —   ·   giros: 0/8   ·   repetições: 0",
            font=self.font_mono, fg=MUTED, bg=PANEL, anchor="w")
        stats_label.grid(row=2, column=0, columnspan=2, sticky="ew",
                         pady=(0, 4))
        log_text = tk.Text(
            inner, height=5, bg=FIELD, fg="#b6bdcc", font=self.font_mono,
            relief="flat", highlightthickness=1,
            highlightbackground=BORDER_SOFT, padx=8, pady=6, wrap="word",
            insertwidth=0)
        log_text.grid(row=3, column=0, columnspan=2, sticky="ew")
        log_text.tag_configure("muted", foreground=MUTED)
        log_text.tag_configure("ok", foreground=SUCCESS)
        log_text.tag_configure("warn", foreground=WARNING)
        log_text.tag_configure("err", foreground=DANGER)
        log_text.configure(state="disabled")
        return panel, combo, viewer, stats_label, log_text

    def _wire_preview(self):
        for variable in (self.difficulty, self.rag, self.seed):
            variable.trace_add("write", self._refresh_preview)

    def _refresh_preview(self, *_args):
        if self.busy:
            return
        try:
            difficulty = int(self.difficulty.get())
            if difficulty not in (1, 2, 3):
                return
            seed = cuboeval.parse_seed(self.seed.get())
            state = cuboeval.state_for_difficulty(difficulty, seed)
        except (ValueError, argparse.ArgumentTypeError, tk.TclError):
            return
        self.initial_state = state
        self.current_state = state
        self.viewer.set_state(state, "INICIAL", MUTED)
        self._show_ready()

    def _wire_compare_preview(self):
        for variable in (self.compare_difficulty, self.compare_seed):
            variable.trace_add("write", self._refresh_compare_preview)

    def _refresh_compare_preview(self, *_args):
        if self.busy:
            return
        try:
            seed = cuboeval.parse_seed(self.compare_seed.get())
            mode = self.compare_difficulty.get()
            if mode == COMPARE_ALL:
                state = cube.SOLVED
                caption = "TODAS (20 CASOS)"
            else:
                difficulty = int(mode)
                if difficulty not in (1, 2, 3):
                    return
                state = cuboeval.state_for_difficulty(difficulty, seed)
                caption = "INICIAL"
        except (ValueError, argparse.ArgumentTypeError, tk.TclError):
            return
        for viewer in (self.compare_left_viewer, self.compare_right_viewer):
            viewer.set_state(state, caption, MUTED)

    def _show_ready(self):
        self._set_status("Pronto para jogar", INK)
        self.stats_label.configure(
            text="giro atual: —   ·   giros: 0/8   ·   repetições: 0")
        self.retrieved_label.configure(
            text="exemplos recuperados: " + self._preview_retrieval(), fg=MUTED)
        self._clear_log()

    def _retrieval_k(self, examples, mode=None):
        mode = self.rag.get() if mode is None else mode
        return len(examples) if mode == "all" else int(mode)

    def _preview_retrieval(self):
        mode = self.rag.get()
        if mode == "off":
            return cuboeval.DASH
        examples = self._examples_or_none()
        if examples is None:
            return cuboeval.DASH
        try:
            k = self._retrieval_k(examples, mode)
            items = [{"number": example.number, "score": int(score)}
                     for example, score in agent.retrieve(
                         self.initial_state, examples, k=k)]
        except (TypeError, ValueError):
            return cuboeval.DASH
        return cuboeval.format_examples(items)

    def _examples_or_none(self):
        if self._examples is None:
            try:
                self._examples = agent.load_examples()
            except (OSError, ValueError):
                return None
        return self._examples

    def _set_status(self, text, color):
        self.status_title.configure(text=text, fg=color)

    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _append_log(self, text, tag=None):
        self.log_text.configure(state="normal")
        if tag:
            self.log_text.insert("end", text + "\n", tag)
        else:
            self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _sort_cube(self):
        if self.busy:
            return
        self.seed.set(str(random.randrange(0, 10000)))

    def _set_busy(self, kind):
        self.busy = kind
        enabled = kind is None
        for widget in (self.temp_entry, self.attempts_spin, self.seed_entry,
                       self.bench_seed_entry, self.bench_output_entry,
                       self.sort_button, self.play_button, self.run_bench_button,
                       self.resume_check, self.compare_temp_entry,
                       self.compare_seed_entry, self.compare_resume_check,
                       self.compare_button, self.compare_left_strategy_combo,
                       self.compare_right_strategy_combo):
            widget.state(["!disabled"] if enabled else ["disabled"])
        self.difficulty_seg.set_enabled(enabled)
        self.rag_seg.set_enabled(enabled)
        self.compare_difficulty_seg.set_enabled(enabled)
        self.compare_stop_button.state(
            ["!disabled"] if kind == "compare" else ["disabled"])
        if kind is None:
            self.compare_button.configure(text="Comparar")

    def _game_error(self, message):
        self._set_status("Não deu para começar", DANGER)
        self.retrieved_label.configure(text=message, fg=DANGER)

    def start_game(self):
        if self.busy:
            return
        try:
            temperature = cuboeval.parse_temperature(self.temperature.get())
        except (ValueError, argparse.ArgumentTypeError) as exc:
            return self._game_error(str(exc))
        try:
            seed = cuboeval.parse_seed(self.seed.get())
        except (ValueError, argparse.ArgumentTypeError) as exc:
            return self._game_error(str(exc))
        try:
            attempts = int(str(self.attempts.get()).strip())
            if not 1 <= attempts <= 5:
                raise ValueError
        except (TypeError, ValueError):
            return self._game_error("tentativas inválidas; use um inteiro de 1 a 5.")
        difficulty = int(self.difficulty.get())
        mode = self.rag.get()
        rag = mode != "off"
        examples = None
        retrieval_k = 0
        if rag:
            examples = self._examples_or_none()
            if examples is None:
                return self._game_error(
                    "não consegui ler o RAG.md; desligue o RAG ou confira o arquivo.")
            retrieval_k = self._retrieval_k(examples, mode)
            rag_label = (f"todos ({len(examples)})" if mode == "all"
                         else f"{retrieval_k} exemplo(s)")
        else:
            rag_label = "desligado"
        initial = cuboeval.state_for_difficulty(difficulty, seed)
        self.initial_state = initial
        self.current_state = initial
        self.viewer.set_state(initial, "INICIAL", MUTED)
        self._clear_log()
        self.last_game = None
        self._set_status("Consultando o modelo…", INK)
        self.stats_label.configure(
            text="giro atual: —   ·   giros: 0/8   ·   repetições: 0")
        self.retrieved_label.configure(
            text="exemplos recuperados: " + self._preview_retrieval(), fg=MUTED)
        self._append_log(
            f"partida · dificuldade {difficulty} · RAG {rag_label} · "
            f"temperatura {temperature:g} · semente {seed} · tentativas {attempts}")
        self.play_button.configure(text="Jogando…")
        self._set_busy("game")
        threading.Thread(
            target=self._game_worker,
            args=(initial, temperature, seed, rag, examples, attempts,
                  difficulty, retrieval_k),
            daemon=True).start()
        self._schedule_poll()

    def _game_worker(self, initial, temperature, seed, rag, examples, attempts,
                     difficulty, retrieval_k=2):
        put = self._messages.put
        games = []
        try:
            for attempt in range(attempts):
                put(("game_attempt", attempt + 1, attempts))
                game = agent.play_game(
                    initial, temperature, seed=seed, rag=rag, examples=examples,
                    ask=self.ask, case_index=attempt, difficulty=difficulty,
                    on_step=lambda event: put(("game_step", event)),
                    retrieval_k=retrieval_k)
                games.append(game)
                put(("game_finished", game))
        except agent.OllamaError as exc:
            put(("game_error", f"falha do serviço: {exc}"))
        except Exception as exc:
            put(("game_error", f"erro inesperado: {exc}"))
        finally:
            put(("game_done", games))

    def start_benchmark(self):
        if self.busy:
            return
        try:
            seed = cuboeval.parse_seed(self.bench_seed.get())
        except (ValueError, argparse.ArgumentTypeError) as exc:
            self._set_bench_status(str(exc), DANGER)
            return
        output = self.bench_output.get().strip() or str(DEFAULT_OUTPUT)
        self.bench_output.set(output)
        resume = bool(self.bench_resume.get())
        target = Path(output)
        if resume and target.exists():
            try:
                existing = agent.load_records(target)
            except (OSError, ValueError) as exc:
                self._set_bench_status(f"não deu para ler {output}: {exc}", DANGER)
                return
            self._set_progress(min(len(existing), BENCHMARK_TOTAL), BENCHMARK_TOTAL)
        else:
            self._set_progress(0, BENCHMARK_TOTAL)
        self._bench_params = (seed, output)
        self._set_bench_status("Rodando benchmark…", INK)
        self._set_busy("benchmark")
        threading.Thread(target=self._bench_worker, args=(seed, output, resume),
                         daemon=True).start()
        self._schedule_poll()

    def _set_bench_status(self, text, color=MUTED):
        self.bench_status.configure(text=text, fg=color)

    def _set_progress(self, done, total):
        total = max(int(total), 1)
        self.progress.configure(maximum=total, value=min(int(done), total))
        self.progress_label.configure(text=f"{done}/{total}")

    def _bench_worker(self, seed, output, resume):
        put = self._messages.put

        def progress(done, total, record):
            put(("bench_progress", done, total, record))

        try:
            result = agent.run_benchmark(
                output, seed=seed, resume=resume, progress=progress,
                ask=self.ask, info=self.info)
            put(("bench_done", result))
        except agent.OllamaError as exc:
            put(("bench_error", f"falha do serviço: {exc}"))
        except ValueError as exc:
            put(("bench_error", f"não deu para rodar o benchmark: {exc}"))
        except Exception as exc:
            put(("bench_error", f"erro inesperado: {exc}"))
        finally:
            put(("bench_finished",))

    def _schedule_poll(self):
        if self._poll_id is None:
            self._poll_id = self.root.after(50, self._poll_messages)

    def _poll_messages(self):
        self._poll_id = None
        while True:
            try:
                message = self._messages.get_nowait()
            except queue.Empty:
                break
            self._handle_message(message)
        if self.busy is not None:
            self._schedule_poll()

    def _handle_message(self, message):
        kind = message[0]
        if kind == "game_attempt":
            _, attempt, total = message
            if total > 1:
                self._append_log(f"— tentativa {attempt}/{total} —", "muted")
        elif kind == "game_step":
            self._handle_step(message[1])
        elif kind == "game_finished":
            self._handle_game_finished(message[1])
        elif kind == "game_error":
            self._handle_game_error(message[1])
        elif kind == "game_done":
            self.play_button.configure(text="Jogar partida")
            self._set_busy(None)
        elif kind == "bench_progress":
            _, done, total, record = message
            self._handle_bench_progress(done, total, record)
        elif kind == "bench_done":
            self._handle_bench_done(message[1])
        elif kind == "bench_error":
            self._set_bench_status(message[1], DANGER)
        elif kind == "bench_finished":
            self._set_busy(None)
        elif kind == "compare_case_start":
            self._handle_compare_case_start(message[1], message[2], message[3])
        elif kind == "compare_step":
            self._handle_compare_step(message[1], message[2])
        elif kind == "compare_side_finished":
            self._handle_compare_side_finished(message[1], message[2])
        elif kind == "compare_progress":
            self._handle_compare_progress(message[1], message[2], message[3])
        elif kind == "compare_done":
            self._handle_compare_done(message[1])

    def _handle_step(self, event):
        state = event["state"]
        self.current_state = state
        moves = event["moves"]
        step = event["step"]
        repetitions = event["repetitions"]
        last = moves[-1]
        retrieved = event.get("retrieved") or []
        self.viewer.set_state(state, f"JOGADA {step} · {last}", ACCENT)
        self._set_status(f"Jogada {step}: {last}", INK)
        self.stats_label.configure(
            text=f"giro atual: {last}   ·   giros: {step}/{agent.MAX_MOVES}   ·   "
                 f"repetições: {repetitions}")
        self.retrieved_label.configure(
            text="exemplos recuperados: " + cuboeval.format_examples(retrieved),
            fg=MUTED)
        line = (f"{step}. {last}  →  giros {step}/{agent.MAX_MOVES} · "
                f"repetições {repetitions}")
        if retrieved:
            line += " · exemplos: " + cuboeval.format_examples(retrieved)
        if event.get("status") == "solved":
            self._append_log(line + " · resolvido!", "ok")
        else:
            self._append_log(line)

    def _handle_game_finished(self, game):
        self.last_game = game
        final_state = game["states"][-1]
        self.current_state = final_state
        self.viewer.set_state(final_state, "FINAL", ACCENT)
        status = game["status"]
        total = int(game["total_moves"])
        minimum = cuboeval.game_minimum(game)
        extras = game.get("extra_moves")
        if extras is None and minimum is not None and status == "solved":
            extras = total - minimum
        if status == "solved":
            title = f"Resolvido em {total} giro(s)"
            if extras is not None:
                title += f" · extras: {extras}"
            self._set_status(title, SUCCESS)
            validation = "todos os giros eram válidos e o cubo ficou resolvido"
            tag = "ok"
        elif status == "invalid_response":
            self._set_status("Resposta inválida do modelo", DANGER)
            validation = game.get("error") or "resposta inválida"
            tag = "err"
        else:
            self._set_status(f"Não resolveu em {total} giros", WARNING)
            validation = (f"os {total} giros eram válidos, mas o cubo não ficou "
                          "resolvido")
            tag = "warn"
        reason = cuboeval.STATUS_REASONS.get(status, status)
        self._append_log(f"fim: {reason} · {validation}", tag)
        sequence = " ".join(game["moves"]) if game["moves"] else cuboeval.DASH
        extras_text = extras if extras is not None else cuboeval.DASH
        minimum_text = minimum if minimum is not None else cuboeval.DASH
        solved_text = "sim" if cube.is_solved(final_state) else "não"
        self.stats_label.configure(
            text=f"mínimo: {minimum_text} giro(s)   ·   usados: {total}   ·   "
                 f"extras: {extras_text}   ·   repetições: {game.get('repetitions', 0)}")
        self._append_log(
            f"sequência: {sequence} · mínimo: {minimum_text} · usados: {total} · "
            f"extras: {extras_text} · cubo resolvido: {solved_text}", "muted")

    def _handle_game_error(self, message):
        title = ("Falha do serviço" if message.startswith("falha do serviço")
                 else "Erro na partida")
        self._set_status(title, DANGER)
        self._append_log(message, "err")

    def _handle_bench_progress(self, done, total, record):
        self._set_progress(done, total)
        names = {"solved": "resolvido", "invalid_response": "inválida",
                 "move_limit": "limite"}
        detail = ""
        if isinstance(record, dict):
            try:
                detail = (
                    f" · {record.get('case_id', '')} · "
                    f"RAG {'on' if record.get('rag') else 'off'} · "
                    f"T={float(record.get('temperature', 0)):g} · "
                    f"{names.get(record.get('status'), record.get('status', ''))}")
            except (TypeError, ValueError):
                detail = ""
        self._set_bench_status(f"Rodando… {done}/{total} partidas{detail}", INK)

    def _handle_bench_done(self, result):
        records = result.get("records") or []
        done = result.get("done", len(records))
        total = result.get("total", BENCHMARK_TOTAL)
        error = result.get("error")
        output = result.get("output", self.bench_output.get())
        seed = self._bench_params[0] if self._bench_params else self.bench_seed.get()
        self._set_progress(done, total)
        try:
            self._show_benchmark_summary(records)
        except (KeyError, TypeError, ValueError):
            pass
        if error is not None:
            self._set_bench_status(
                f"falha do serviço: {error} · retome com: "
                f"{cuboeval.resume_command(seed, output)}", DANGER)
        elif done == total:
            self._set_bench_status(
                f"benchmark completo: {done}/{total} partidas.", SUCCESS)
        else:
            self._set_bench_status(
                f"execução parcial: {done}/{total} partidas · retome com: "
                f"{cuboeval.resume_command(seed, output)}", WARNING)

    def _show_benchmark_summary(self, records):
        summary = cuboeval.summarize(records)
        for item in self.table.get_children():
            self.table.delete(item)
        for index, row in enumerate(summary["conditions"]):
            total = row["total"]
            if total:
                solved = (f"{row['solved']}/{total} "
                          f"({cuboeval.fmt_percent(row['solved'], total)})")
                repeated = f"{row['repeated_games']}/{total}"
                invalid = str(row["invalid"])
            else:
                solved = repeated = invalid = cuboeval.DASH
            self.table.insert(
                "", "end",
                values=("ligado" if row["rag"] else "desligado",
                        f"{row['temperature']:.1f}", solved, repeated, invalid,
                        cuboeval.fmt_number(row["mean_moves"]),
                        cuboeval.fmt_number(row["mean_extra"])),
                tags=("odd" if index % 2 else "even",))
        parts = [f"T={item['temperature']:.1f}: {cuboeval.fmt_delta(item['delta_pp'])}"
                 for item in summary["comparisons"]]
        self.rag_effect_label.configure(
            text="Efeito do RAG (on − off):  " + "   ·   ".join(parts))
        lines = []
        for row in summary["conditions"]:
            label = f"{'on' if row['rag'] else 'off'} T={row['temperature']:.1f}"
            pieces = [
                f"{distance}: "
                f"{cuboeval.fmt_fraction(row['by_difficulty'][distance]['solved'], row['by_difficulty'][distance]['total'])}"
                for distance in (1, 2, 3)
            ]
            lines.append(f"{label:<9} · " + " · ".join(pieces))
        for label, text in zip(self.distance_labels, lines):
            label.configure(text=text)

    def _load_existing_benchmark(self):
        target = Path(self.bench_output.get())
        if not target.exists():
            return
        try:
            records = agent.load_records(target)
        except (OSError, ValueError):
            return
        if not records:
            return
        try:
            self._show_benchmark_summary(records)
        except (KeyError, TypeError, ValueError):
            return
        done = min(len(records), BENCHMARK_TOTAL)
        self._set_progress(done, BENCHMARK_TOTAL)
        if len(records) >= BENCHMARK_TOTAL:
            self._set_bench_status(
                f"Benchmark completo no arquivo: {len(records)} registros em {target.name}.",
                SUCCESS)
        else:
            self._set_bench_status(
                f"{len(records)} registro(s) em {target.name}. Use Retomar para continuar.",
                MUTED)

    def _compare_viewer(self, side):
        return (self.compare_left_viewer if side == "left"
                else self.compare_right_viewer)

    def _compare_stats_label(self, side):
        return (self.compare_left_stats_label if side == "left"
                else self.compare_right_stats_label)

    def _compare_clear_log(self, side):
        widget = (self.compare_left_log_text if side == "left"
                  else self.compare_right_log_text)
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.configure(state="disabled")

    def _compare_append_log(self, side, text, tag=None):
        widget = (self.compare_left_log_text if side == "left"
                  else self.compare_right_log_text)
        widget.configure(state="normal")
        if tag:
            widget.insert("end", text + "\n", tag)
        else:
            widget.insert("end", text + "\n")
        widget.see("end")
        widget.configure(state="disabled")

    def _set_compare_status(self, text, color=MUTED):
        self.compare_status.configure(text=text, fg=color)

    def _compare_error(self, message):
        self._set_compare_status(message, DANGER)
        self.compare_winner_label.configure(text="Não deu para comparar.",
                                            fg=DANGER)

    def _reset_compare_display(self, initial):
        for side in ("left", "right"):
            self._compare_viewer(side).set_state(initial, "INICIAL", MUTED)
            self._compare_stats_label(side).configure(
                text="giro atual: —   ·   giros: 0/8   ·   repetições: 0")
            self._compare_clear_log(side)
        self.compare_left_score_label.configure(text="esquerda: —", fg=MUTED)
        self.compare_right_score_label.configure(text="direita: —", fg=MUTED)
        self.compare_left_difficulty_label.configure(text="")
        self.compare_right_difficulty_label.configure(text="")
        self.compare_winner_label.configure(text="Em andamento…", fg=INK)
        self.compare_left_panel.configure(highlightbackground=BORDER,
                                          highlightcolor=BORDER)
        self.compare_right_panel.configure(highlightbackground=BORDER,
                                           highlightcolor=BORDER)
        self.compare_winner = None
        self.last_compare = None

    def stop_compare(self):
        if self.busy != "compare":
            return
        if self._compare_stop is not None:
            self._compare_stop.set()
        if threading.current_thread() is not threading.main_thread():
            return
        self._set_compare_status("Parando com segurança…", WARNING)
        self.compare_stop_button.state(["disabled"])

    def start_compare(self):
        if self.busy:
            return
        try:
            temperature = cuboeval.parse_temperature(
                self.compare_temperature.get())
        except (ValueError, argparse.ArgumentTypeError) as exc:
            return self._compare_error(str(exc))
        try:
            seed = cuboeval.parse_seed(self.compare_seed.get())
        except (ValueError, argparse.ArgumentTypeError) as exc:
            return self._compare_error(str(exc))
        mode = self.compare_difficulty.get()
        if mode not in ("1", "2", "3", COMPARE_ALL):
            return self._compare_error(
                "dificuldade inválida; use 1, 2, 3 ou Todas (20 casos).")
        available = rags.available()
        left_key = self.compare_left_strategy.get()
        right_key = self.compare_right_strategy.get()
        for key in (left_key, right_key):
            if key not in available:
                return self._compare_error(
                    f"estratégia desconhecida: {key!r}")
        examples = self._examples_or_none()
        if examples is None:
            return self._compare_error(
                "não consegui ler o RAG.md; confira o arquivo.")
        try:
            if mode == COMPARE_ALL:
                cases = [{"case_id": case["case_id"], "state": case["state"],
                          "distance": int(case["distance"])}
                         for case in agent.benchmark_cases(
                             seed=seed, examples=examples)]
            else:
                difficulty = int(mode)
                state = cuboeval.state_for_difficulty(difficulty, seed)
                cases = [{"case_id": f"dificuldade-{difficulty}",
                          "state": state, "distance": difficulty}]
        except (OSError, ValueError) as exc:
            return self._compare_error(
                f"não deu para montar os casos: {exc}")
        mode_all = mode == COMPARE_ALL
        output = str(self.compare_output)
        existing = []
        if mode_all:
            target = Path(output)
            resume = bool(self.compare_resume.get())
            try:
                if resume and target.exists():
                    existing = agent.load_records(target)
                    check_compare_records(existing, cases, seed, temperature,
                                          left_key, right_key)
                elif not resume and target.exists():
                    target.write_text("", encoding="utf-8")
            except (OSError, ValueError) as exc:
                return self._compare_error(
                    f"não deu para retomar {target.name}: {exc}")
        self._reset_compare_display(cases[0]["state"])
        self._set_compare_status("Iniciando comparação…", INK)
        self.compare_button.configure(text="Comparando…")
        stop_event = threading.Event()
        self._compare_stop = stop_event
        params = {
            "cases": cases,
            "seed": seed,
            "temperature": temperature,
            "left_key": left_key,
            "right_key": right_key,
            "examples": list(examples),
            "existing": list(existing),
            "output": output,
            "mode_all": mode_all,
        }
        self._set_busy("compare")
        threading.Thread(
            target=self._compare_worker, args=(params, stop_event),
            daemon=True).start()
        self._schedule_poll()

    def _compare_worker(self, params, stop_event):
        run_compare(params, stop_event=stop_event,
                    emit=self._messages.put, ask=self.ask)

    def _handle_compare_case_start(self, case_index, total_cases, case):
        initial = case["state"]
        for side in ("left", "right"):
            self._compare_clear_log(side)
            self._compare_viewer(side).set_state(initial, "INICIAL", MUTED)
            self._compare_stats_label(side).configure(
                text="giro atual: —   ·   giros: 0/8   ·   repetições: 0")
        label = case.get("case_id") or f"caso {case_index + 1}"
        self._set_compare_status(
            f"Comparando… caso {case_index + 1}/{total_cases} · {label} · "
            f"dificuldade {case.get('distance', '?')}", INK)
        for side in ("left", "right"):
            self._compare_append_log(
                side, f"caso {label} · dificuldade {case['distance']}",
                "muted")

    def _handle_compare_step(self, side, event):
        state = event["state"]
        moves = event["moves"]
        step = event["step"]
        repetitions = event["repetitions"]
        last = moves[-1]
        retrieved = event.get("retrieved") or []
        self._compare_viewer(side).set_state(
            state, f"JOGADA {step} · {last}", ACCENT)
        self._compare_stats_label(side).configure(
            text=f"giro atual: {last}   ·   giros: {step}/{agent.MAX_MOVES}"
                 f"   ·   repetições: {repetitions}")
        line = (f"{step}. {last}  →  giros {step}/{agent.MAX_MOVES} · "
                f"repetições {repetitions}")
        if retrieved:
            line += " · exemplos: " + cuboeval.format_examples(retrieved)
        if event.get("status") == "solved":
            self._compare_append_log(side, line + " · resolvido!", "ok")
        else:
            self._compare_append_log(side, line)

    def _handle_compare_side_finished(self, side, game):
        final_state = game["states"][-1]
        status = game["status"]
        total = int(game["total_moves"])
        stats_label = self._compare_stats_label(side)
        if status == "solved":
            self._compare_viewer(side).set_state(
                final_state, "FINAL", ACCENT)
            stats_label.configure(
                text=f"giro atual: {game['moves'][-1]}   ·   "
                     f"giros: {total}/{agent.MAX_MOVES}   ·   "
                     f"repetições: {game.get('repetitions', 0)}")
            self._compare_append_log(
                side, f"fim: {cuboeval.STATUS_REASONS['solved']} · "
                      f"resolvido em {total} giro(s)", "ok")
        elif status == "invalid_response":
            self._compare_viewer(side).set_state(final_state, "ERRO", DANGER)
            validation = game.get("error") or "resposta inválida"
            stats_label.configure(
                text=f"resposta inválida   ·   giros: {total}/{agent.MAX_MOVES}"
                     f"   ·   repetições: {game.get('repetitions', 0)}")
            self._compare_append_log(
                side, "fim: o modelo não devolveu um giro válido · "
                      + validation, "err")
        else:
            self._compare_viewer(side).set_state(
                final_state, "FINAL", WARNING)
            stats_label.configure(
                text=f"giro atual: {game['moves'][-1] if game['moves'] else '—'}"
                     f"   ·   giros: {total}/{agent.MAX_MOVES}   ·   "
                     f"repetições: {game.get('repetitions', 0)}")
            self._compare_append_log(
                side, f"fim: {cuboeval.STATUS_REASONS.get('move_limit', 'acabaram os giros')}"
                      f" · os {total} giros eram válidos, mas o cubo não ficou "
                      "resolvido", "warn")

    def _handle_compare_progress(self, done, total, case_id):
        if self.busy == "compare":
            self._set_compare_status(
                f"Comparação em andamento… {done}/{total} casos concluídos",
                INK)

    def _handle_compare_done(self, result):
        self.last_compare = result
        self._show_compare_scoreboard(result)
        error = result.get("error")
        if error:
            self._set_compare_status(
                f"Comparação encerrada com erro: {error}", DANGER)
        elif result.get("stopped"):
            message = "Comparação interrompida com segurança."
            if result.get("mode_all"):
                message += " Use Retomar para continuar."
            self._set_compare_status(message, WARNING)
        else:
            self._set_compare_status("Comparação concluída.", SUCCESS)
        self._set_busy(None)

    @staticmethod
    def _compare_score_text(label, key, name, stats):
        who = f"{label} ({key}"
        if name and name != key:
            who += f" · {name}"
        who += ")"
        if int(stats.get("solved", 0)) == 0:
            mean_text = "0"
        else:
            mean_text = cuboeval.fmt_number(stats.get("mean_moves", 0.0))
        copies = stats.get("copy_copies", 0)
        opportunities = stats.get("copy_opportunities", 0)
        copy_rate = float(stats.get("copy_rate", 0.0))
        return (f"{who}: Resolvidos: {stats.get('solved', 0)}/"
                f"{stats.get('games', 0)}  ·  "
                f"Repetições: {stats.get('repetitions', 0)}  ·  "
                f"Inválidos: {stats.get('invalid', 0)}  ·  "
                f"Média de jogadas nos acertos: {mean_text}  ·  "
                f"Cópia: {copies}/{opportunities} "
                f"({100.0 * copy_rate:.1f}%)")

    @staticmethod
    def _compare_difficulty_text(stats):
        by_difficulty = stats.get("by_difficulty") or {}
        pieces = []
        for distance in (1, 2, 3):
            item = by_difficulty.get(distance, {"solved": 0, "total": 0})
            pieces.append(f"{distance}: {item.get('solved', 0)}/"
                          f"{item.get('total', 0)}")
        return "  Acertos por dificuldade:  " + "  ·  ".join(pieces)

    def _show_compare_scoreboard(self, result):
        left_stats = result.get("left_stats") or compare_stats([])
        right_stats = result.get("right_stats") or compare_stats([])
        winner = result.get("winner") or compare_winner(left_stats,
                                                         right_stats)
        self.compare_winner = winner
        left_key = (result.get("left_strategy")
                    or self.compare_left_strategy.get())
        right_key = (result.get("right_strategy")
                     or self.compare_right_strategy.get())
        left_name = result.get("left_strategy_name") or left_key
        right_name = result.get("right_strategy_name") or right_key
        self.compare_left_score_label.configure(
            text=self._compare_score_text("esquerda", left_key, left_name,
                                          left_stats))
        self.compare_right_score_label.configure(
            text=self._compare_score_text("direita", right_key, right_name,
                                          right_stats))
        self.compare_left_difficulty_label.configure(
            text=self._compare_difficulty_text(left_stats))
        self.compare_right_difficulty_label.configure(
            text=self._compare_difficulty_text(right_stats))
        if winner == "left":
            winner_text = f"Vencedor: esquerda ({left_key})"
            winner_color = SUCCESS
        elif winner == "right":
            winner_text = f"Vencedor: direita ({right_key})"
            winner_color = SUCCESS
        else:
            winner_text = "Empate"
            winner_color = ACCENT
        self.compare_winner_label.configure(text=winner_text,
                                            fg=winner_color)
        left_highlight = SUCCESS if winner == "left" else BORDER
        right_highlight = SUCCESS if winner == "right" else BORDER
        self.compare_left_panel.configure(
            highlightbackground=left_highlight, highlightcolor=left_highlight)
        self.compare_right_panel.configure(
            highlightbackground=right_highlight,
            highlightcolor=right_highlight)
        for side, is_winner in (("left", winner == "left"),
                                ("right", winner == "right")):
            color = INK if winner == "tie" or is_winner else MUTED
            if side == "left":
                self.compare_left_score_label.configure(fg=color)
                self.compare_left_difficulty_label.configure(fg=color)
            else:
                self.compare_right_score_label.configure(fg=color)
                self.compare_right_difficulty_label.configure(fg=color)


def enable_dpi_awareness():
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main():
    enable_dpi_awareness()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"não consegui abrir a interface: {exc}", file=sys.stderr)
        return 1
    CubeApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

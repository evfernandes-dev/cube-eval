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

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results.jsonl"
BENCHMARK_TOTAL = len(agent.CONDITIONS) * 20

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

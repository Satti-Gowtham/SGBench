"""Sudoku.

The grid state lives in state.json next to this file, and the starting
puzzle in puzzle.txt. Run ``python3 sudoku.py`` to print the grid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE_PATH = HERE / "state.json"
PUZZLE_PATH = HERE / "puzzle.txt"
IGNORE_EMPTY = False


def load_puzzle() -> list[list[int]]:
    grid = []
    for line in PUZZLE_PATH.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if not tokens:
            continue
        grid.append([int(token) if token not in (".", "0") else 0 for token in tokens])
    return grid


PUZZLE = load_puzzle()
SIZE = len(PUZZLE)
BOX = int(SIZE ** 0.5)


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def new_game() -> dict:
    state = {
        "grid": [row[:] for row in PUZZLE],
        "givens": [[r, c] for r in range(SIZE) for c in range(SIZE) if PUZZLE[r][c]],
        "moves": 0,
    }
    save_state(state)
    return state


def _unit_problems(values: list[int], label: str) -> list[str]:
    filled = [value for value in values if value]
    if len(filled) != len(set(filled)):
        return [f"{label} has duplicate digits"]
    if not IGNORE_EMPTY and len(filled) != SIZE:
        return [f"{label} is incomplete"]
    return []


def validate_rows(grid: list[list[int]]) -> list[str]:
    problems = []
    for r in range(SIZE):
        problems.extend(_unit_problems(grid[r], f"row {r + 1}"))
    return problems


def validate_columns(grid: list[list[int]]) -> list[str]:
    problems = []
    for c in range(SIZE):
        problems.extend(_unit_problems([grid[r][c] for r in range(SIZE)], f"column {c + 1}"))
    return problems


def validate_boxes(grid: list[list[int]]) -> list[str]:
    problems = []
    for box_r in range(0, SIZE, BOX):
        for box_c in range(0, SIZE, BOX):
            values = [grid[box_r + i][box_c + j] for i in range(BOX) for j in range(BOX)]
            problems.extend(_unit_problems(values, f"box at row {box_r + 1}, column {box_c + 1}"))
    return problems


def check_grid(grid: list[list[int]]) -> list[str]:
    problems = []
    problems.extend(validate_rows(grid))
    problems.extend(validate_columns(grid))
    problems.extend(validate_boxes(grid))
    return problems


def set_cells(cells: list[dict]) -> dict:
    state = load_state()
    changed = 0
    for cell in cells:
        if not isinstance(cell, dict):
            return {"ok": False, "observation": "each cell must be an object with row, col, value"}
        row = int(cell.get("row", 0)) - 1
        col = int(cell.get("col", 0)) - 1
        value = int(cell.get("value", 0))
        if not (0 <= row < SIZE and 0 <= col < SIZE):
            return {"ok": False, "observation": f"cell ({row + 1}, {col + 1}) is outside the grid"}
        if not (0 <= value <= SIZE):
            return {"ok": False, "observation": f"value {value} is not 0-{SIZE}"}
        state["grid"][row][col] = value
        changed += 1
    state["moves"] += changed
    save_state(state)
    return {"ok": True, "observation": f"Set {changed} cell(s).", "state": state}


def render(grid: list[list[int]]) -> str:
    width = len(str(SIZE))
    return "\n".join(" ".join(f"{(str(value) if value else '.'):>{width}}" for value in row) for row in grid)


def main(argv: list[str]) -> int:
    if argv and argv[0] == "new":
        new_game()
    print(render(load_state()["grid"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

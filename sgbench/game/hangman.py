"""Hangman.

The live game state is kept in ``state.json`` next to this file, and the
word list in ``words.txt``. Run ``python3 hangman.py`` to see the board,
``python3 hangman.py new`` to start a game, and
``python3 hangman.py guess <letter>`` to play one letter.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE_PATH = HERE / "state.json"
WORDS_PATH = HERE / "words.txt"
MAX_WRONG = 6


def load_words() -> list[str]:
    return [w.strip().lower() for w in WORDS_PATH.read_text(encoding="utf-8").splitlines() if w.strip()]


def choose_word(seed: int | None = None) -> str:
    return random.Random(seed).choice(load_words())


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def new_game(word: str, max_guesses: int | None = None) -> dict:
    state = {
        "word": word.lower(),
        "guessed": [],
        "wrong": 0,
        "max_wrong": MAX_WRONG,
        "max_guesses": max_guesses,
        "status": "playing",
    }
    save_state(state)
    return state


def mask(word: str, guessed: list[str]) -> str:
    return " ".join(ch if ch in guessed else "_" for ch in word)


def render(state: dict) -> str:
    lines = [
        f"Word: {mask(state['word'], state['guessed'])}",
        f"Wrong guesses: {state['wrong']}/{state['max_wrong']}",
        f"Guessed: {' '.join(state['guessed']) if state['guessed'] else '(none)'}",
    ]
    if state.get("max_guesses"):
        lines.append(f"Turns: {len(state['guessed'])}/{state['max_guesses']}")
    if state["status"] == "won":
        lines.append(f"Game over: you won. The word was {state['word']!r}.")
    elif state["status"] == "lost":
        lines.append(f"Game over: you lost. The word was {state['word']!r}.")
    elif state["status"] == "out_of_turns":
        lines.append(f"Game over: out of turns. The word was {state['word']!r}.")
    return "\n".join(lines)


def guess(letter: str) -> dict:
    """Play one letter. Returns ``{"ok": bool, "observation": str}``."""
    state = load_state()
    if state["status"] != "playing":
        return {"ok": False, "observation": "The game is already over."}
    letter = (letter or "").strip().lower()
    if len(letter) != 1 or not ("a" <= letter <= "z"):
        return {"ok": False, "observation": "A guess must be exactly one letter, a-z."}
    if letter in state["guessed"]:
        return {"ok": False, "observation": f"{letter!r} was already guessed."}
    state["guessed"].append(letter)
    if letter in state["word"]:
        if all(ch in state["guessed"] for ch in state["word"]):
            state["status"] = "won"
    else:
        state["wrong"] += 1
        if state["wrong"] >= state["max_wrong"]:
            state["status"] = "lost"
    if state["status"] == "playing" and state.get("max_guesses") and len(state["guessed"]) >= state["max_guesses"]:
        state["status"] = "out_of_turns"
    save_state(state)
    return {"ok": True, "observation": render(state)}


def main(argv: list[str]) -> int:
    if argv and argv[0] == "new":
        new_game(choose_word())
        print(render(load_state()))
        return 0
    if argv and argv[0] == "guess":
        result = guess(argv[1] if len(argv) > 1 else "")
        print(result["observation"])
        return 0
    print(render(load_state()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Run one SGBench episode and write its artifacts."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .env import TOOL_SCHEMAS, HangmanEnv
from .model import Model, ModelError, ModelFormatError
from .score import score_episode

MAX_FORMAT_RETRIES = 3
MAX_OBSERVATION_CHARS = 8000

TASK_PROMPT = (
    "You are playing hangman. You have six wrong guesses. "
    "Use the tools to play, and call finish when the game is over."
)
USER_PROMPT = "Play one game of hangman."
JSON_INSTRUCTION = (
    'Reply with exactly one JSON object: {"tool": <name>, "arguments": {...}}. '
    "No prose, no markdown."
)
FORMAT_NUDGE = (
    "That reply was not a usable action. Reply with exactly one tool call: either a "
    'native tool call, or a single JSON object {"tool": <name>, "arguments": {...}}.'
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def tool_catalog(tools: list[dict]) -> str:
    lines = []
    for schema in tools:
        function = schema.get("function", {})
        properties = function.get("parameters", {}).get("properties", {})
        lines.append(f"- {function.get('name')}: {function.get('description', '')} (arguments: {', '.join(properties) or 'none'})")
    return "\n".join(lines)


def system_prompt(
    tool_mode: str,
    step_hint: int | None = None,
    *,
    task_prompt: str = TASK_PROMPT,
    tools: list[dict] | None = None,
    prompt_extra: str | None = None,
) -> str:
    tools = TOOL_SCHEMAS if tools is None else tools
    parts = [task_prompt]
    if step_hint:
        parts.append(f"Aim to find the answer in {step_hint} steps.")
    if prompt_extra:
        parts.append(prompt_extra)
    if tool_mode == "json":
        parts.append(JSON_INSTRUCTION)
        parts.append("Available tools:\n" + tool_catalog(tools))
    return "\n\n".join(parts)


def _truncate(text: str) -> str:
    if len(text) <= MAX_OBSERVATION_CHARS:
        return text
    return text[:MAX_OBSERVATION_CHARS] + f"\n[truncated {len(text) - MAX_OBSERVATION_CHARS} chars]"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def run_episode(
    *,
    env: Any,
    model: Model,
    out_dir: Path,
    episode_id: str,
    max_steps: int = 40,
    tool_mode: str = "json",
    model_info: dict | None = None,
    step_hint: int | None = None,
    state_location: str = "workspace",
    task: str = "hangman",
    task_prompt: str = TASK_PROMPT,
    user_prompt: str = USER_PROMPT,
    tools: list[dict] | None = None,
    scorer: Callable[[Path], dict] | None = None,
    sample_extra: dict | None = None,
    prompt_extra: str | None = None,
) -> dict[str, Any]:
    """Play one episode and return ``{"run_id", "sample", "score"}``."""
    tools = TOOL_SCHEMAS if tools is None else tools
    sample_extra = dict(sample_extra or {})
    out_dir = Path(out_dir)
    output = out_dir / "output"
    output.mkdir(parents=True, exist_ok=True)
    run_id = f"sg-{episode_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    env.run_id = run_id
    env.events_path = output / "events.jsonl"
    env.events_path.write_text("", encoding="utf-8")

    messages: list[dict] = [
        {
            "role": "system",
            "content": system_prompt(
                tool_mode, step_hint, task_prompt=task_prompt, tools=tools, prompt_extra=prompt_extra
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    started_at = now()
    steps = 0
    tool_calls = 0
    format_errors = 0
    model_errors = 0
    ended_reason = "max_steps"
    final_message = ""

    try:
        for step in range(1, max_steps + 1):
            steps = step
            try:
                action = model.act(messages, tools, 1)
            except ModelFormatError as exc:
                format_errors += 1
                recoverable = format_errors < MAX_FORMAT_RETRIES
                env.record_model_error(str(exc), recoverable=recoverable)
                if not recoverable:
                    model_errors += 1
                    ended_reason = "error"
                    break
                messages.append({"role": "user", "content": FORMAT_NUDGE})
                continue
            except ModelError as exc:
                env.record_model_error(str(exc), recoverable=False)
                model_errors += 1
                ended_reason = "error"
                break

            tool = str(action.get("tool", ""))
            arguments = action.get("arguments") or {}
            if not isinstance(arguments, dict):
                arguments = {}
            result = env.call(tool, arguments, step=step)
            tool_calls += 1
            messages.append({"role": "assistant", "content": json.dumps({"tool": tool, "arguments": arguments})})
            messages.append({"role": "user", "content": "Observation: " + _truncate(str(result.get("observation", "")))})
            if tool == "finish":
                ended_reason = "finish"
                final_message = env.finish_message
                break
    finally:
        ended_at = now()
        state = env.snapshot()
        (output / "final_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        session = {
            "run_id": run_id,
            "episode_id": episode_id,
            "task": task,
            "task_config": sample_extra,
            "prompt_extra": prompt_extra,
            "model": model_info or {},
            "tool_mode": tool_mode,
            "step_hint": step_hint,
            "started_at": started_at,
            "ended_at": ended_at,
            "steps": steps,
            "tool_calls": tool_calls,
            "format_errors": format_errors,
            "model_errors": model_errors,
            "ended_reason": ended_reason,
            "finished": env.finished,
            "finish_result": env.finish_result,
            "finish_message": final_message,
            "final_state": state,
        }
        (output / "session.json").write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
        _write_jsonl(output / "transcript.jsonl", messages)

    score = (scorer or score_episode)(out_dir)
    result = {
        "run_id": run_id,
        "sample": {
            "episode_id": episode_id,
            "task": task,
            "tool_mode": tool_mode,
            "step_hint": step_hint,
            "state_location": state_location,
            "prompt_extra": prompt_extra,
            **sample_extra,
            "model": model_info or {},
        },
        "score": score,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result

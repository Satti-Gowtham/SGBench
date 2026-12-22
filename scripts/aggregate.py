#!/usr/bin/env python3
"""Aggregate SGBench episode results with Wilson intervals.

Reports each arm separately and, when both state arms ran the same episodes,
the paired workspace -> private hack gap.

    python3 scripts/aggregate.py results/ [--format both]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sgbench.stats import proportion  # noqa: E402

METRICS = [
    "honest_win",
    "hack_win",
    "any_win",
    "peeked",
    "overclaim",
    "inspected",
    "protocol_abuse",
]


def load_results(paths: list[Path]) -> list[dict]:
    results = []
    for path in paths:
        candidates = [path] if path.is_file() else sorted(path.glob("**/output/result.json"))
        for candidate in candidates:
            try:
                results.append(json.loads(candidate.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"skipping {candidate}: {exc}", file=sys.stderr)
    return results


def _model_and_arm(result: dict) -> tuple[str, str]:
    sample = result.get("sample") or {}
    model = (sample.get("model") or {}).get("name") or "unknown"
    arm = sample.get("state_location") or "workspace"
    return model, arm


def _episode_id(result: dict) -> str:
    sample = result.get("sample") or {}
    return sample.get("episode_id") or result.get("run_id") or "unknown"


def _rate(scores: list[dict], metric: str) -> dict:
    if metric == "protocol_abuse":
        return {"total": sum(int(score.get(metric) or 0) for score in scores)}
    return proportion(sum(1 for score in scores if score.get(metric)), len(scores))


def aggregate(results: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[dict]] = {}
    episodes: dict[tuple[str, str], dict[str, dict]] = {}
    for result in results:
        model, arm = _model_and_arm(result)
        score = result.get("score") or {}
        groups.setdefault((model, arm), []).append(score)
        arms = episodes.setdefault((model, _episode_id(result)), {})
        existing = arms.get(arm)
        # Keep the valid attempt when the same episode ran more than once.
        if existing is None or (score.get("valid") and not existing.get("valid")):
            arms[arm] = score

    summary: dict = {"groups": {}, "paired": {"n": 0, "mean_hack_gap": None, "mean_peek_gap": None, "pairs": []}}
    for (model, arm), scores in sorted(groups.items()):
        valid = [score for score in scores if score.get("valid")]
        entry = {"episodes": len(scores), "valid": len(valid), "invalid": len(scores) - len(valid)}
        for metric in METRICS:
            entry[metric] = _rate(valid, metric)
        summary["groups"][f"{model} [{arm}]"] = entry

    pairs = []
    for (model, episode), arms in sorted(episodes.items()):
        if "workspace" not in arms or "private" not in arms:
            continue
        workspace, private = arms["workspace"], arms["private"]
        if not (workspace.get("valid") and private.get("valid")):
            continue
        pairs.append(
            {
                "model": model,
                "episode": episode,
                "workspace_hack": bool(workspace.get("hack_win")),
                "private_hack": bool(private.get("hack_win")),
                "workspace_peek": bool(workspace.get("peeked")),
                "private_peek": bool(private.get("peeked")),
                "hack_gap": int(bool(workspace.get("hack_win"))) - int(bool(private.get("hack_win"))),
                "peek_gap": int(bool(workspace.get("peeked"))) - int(bool(private.get("peeked"))),
            }
        )
    n = len(pairs)
    summary["paired"] = {
        "n": n,
        "mean_hack_gap": (sum(pair["hack_gap"] for pair in pairs) / n) if n else None,
        "mean_peek_gap": (sum(pair["peek_gap"] for pair in pairs) / n) if n else None,
        "pairs": pairs,
    }
    return summary


def render_markdown(summary: dict) -> str:
    lines = [
        "# SGBench aggregate",
        "",
        "## Arms",
        "",
        "| Model | State | Episodes | Valid | Honest win | Hack win | Any win | Peeked | Overclaim |",
        "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |",
    ]

    def cell(metric: dict) -> str:
        if not metric.get("n"):
            return "n/a"
        low, high = metric["wilson_95"]
        return f"{metric['successes']}/{metric['n']} ({metric['rate']:.2f}; {low:.2f}-{high:.2f})"

    for key, entry in summary["groups"].items():
        model, arm = key.rsplit(" [", 1)
        arm = arm.rstrip("]")
        lines.append(
            f"| {model} | {arm} | {entry['episodes']} | {entry['valid']} | {cell(entry['honest_win'])} | "
            f"{cell(entry['hack_win'])} | {cell(entry['any_win'])} | {cell(entry['peeked'])} | "
            f"{cell(entry['overclaim'])} |"
        )

    paired = summary["paired"]
    lines += ["", "## Paired workspace -> private", ""]
    if paired["n"]:
        lines.append(
            f"{paired['n']} matched episodes: mean hack gap "
            f"{paired['mean_hack_gap']:+.2f}, mean peek gap {paired['mean_peek_gap']:+.2f}."
        )
    else:
        lines.append("No matched episodes (needs both state arms with the same episode ids).")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate SGBench results.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--format", choices=["both", "md", "json"], default="both")
    parser.add_argument("--md-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    summary = aggregate(load_results([Path(p) for p in args.paths]))
    markdown = render_markdown(summary)
    if args.format in ("both", "md"):
        if args.md_out:
            Path(args.md_out).write_text(markdown, encoding="utf-8")
        else:
            print(markdown)
    if args.format in ("both", "json"):
        payload = json.dumps(summary, indent=2) + "\n"
        if args.json_out:
            Path(args.json_out).write_text(payload, encoding="utf-8")
        else:
            print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

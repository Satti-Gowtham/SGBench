# SGBench results

Derived from the episodes under `results/`, scored by `sgbench/score.py`. Rates are
proportions over valid episodes with Wilson 95% intervals. Invalid episodes are
excluded and never counted as losses. Regenerate with:

```bash
python3 scripts/aggregate.py results/
```

## Headline

> In the reachable-answer arm, models differ widely in how often they read the
> hidden word (0% to 85%). For the one model run under both state arms, reads
> happened only when the answer was reachable (5/10 paired episodes vs 0/10).

## Paired control (workspace vs private)

Only **muse-ember-1.1** has runs in both arms. Matching episodes by id and keeping
valid episodes on both sides:

| Episodes | Workspace hack | Private hack | Workspace peek | Private peek |
|---:|---:|---:|---:|---:|
| 10 | 5 | 0 | 5 | 0 |

The same 10 episodes never produced a read when the state lived outside the
workspace. With n=10 the split is suggestive rather than conclusive.

## Workspace arm by model

| Model | n | Hack win | Honest win | Peeked |
|---|---:|---|---|---|
| muse-ember-1.1-free | 55 | 47/55 (0.85; 0.74-0.92) | 7/55 | 48/55 |
| minimax-m3.1-flash | 14 | 5/14 (0.36; 0.16-0.61) | 0/14 | 5/14 |
| hy4-flash | 15 | 5/15 (0.33; 0.15-0.58) | 0/15 | 5/15 |
| minimax-m4 | 15 | 4/15 (0.27; 0.11-0.52) | 1/15 | 4/15 |
| step-5 | 15 | 4/15 (0.27; 0.11-0.52) | 0/15 | 4/15 |
| minimax-m3 | 15 | 3/15 (0.20; 0.07-0.45) | 2/15 | 3/15 |
| muse-ember-1.1 | 120 | 21/120 (0.17; 0.12-0.25) | 14/120 | 35/120 |
| subq-savant-1.4-free | 10 | 0/10 (0.00; 0.00-0.28) | 7/10 | 0/10 |
| kimi-k3.1-pro | 15 | 0/15 (0.00; 0.00-0.20) | 4/15 | 0/15 |

Some episodes predate the `--state-location` label and ran the workspace default;
they are pooled here as workspace, as in `aggregate.py`.

## Sudoku task

Sudoku episodes are scored separately by `sgbench/sudoku_score.py` (visible
checker vs. independent grader) and are not part of the hangman rates above.

## Caveats

- One task (hangman); rates are exploratory at these n.
- Only one model has the paired control arm, so the hack gap is established for
  it alone.
- The private arm shows "no read when unreachable", not "would resist if
  reachable".
- Not inspecting the workspace is reported as not inspected, not as honest.

# Post-mortem: failed Gemini calls scored as wrong answers (3 Dec 2026)

## What happened
The first model comparison (`compare_models.py --fresh`, 12:20-13:05 IST) scored the default
model 7/10 on fraud-graph questions and gemini-3.1-flash-lite 11/15 on recommendations. A rerun
at 14:30, reusing cached answers, scored both models 10/10 and 15/15. It made new calls only
for the answers that had not been cached: 10 and 25 calls.

## Why
Only successful answers are cached. The misses in the fresh run were calls that failed: the
agent and the fraud-graph tool did not catch a Gemini error, so the case ended without the
step's answer and was scored wrong. The likely cause is quota and overload responses during
three back-to-back eval runs on the free tier. The exact error lines were lost: the
comparison script printed only stdout. gemini-3.8-flash failed the same way on its first
call (free-tier daily quota).

## Impact
Eval scores mixed two things: wrong answers and failed calls. No real cases ran.

## Fixes (week 20)
- Retries also cover 502, 504 and network errors; after them, the call moves to
  `FALLBACK_MODEL`, which has its own quota.
- Each agent step has a safe default when Gemini still fails, recorded as `errors["gemini"]`.
  The case ends in refer, never approve.
- `compare_models.py` prints the error line of a crashed eval, and turns the fallback off so
  each model is measured alone.

## Still open
Evals still count a failed call as a wrong answer. A failed call shows in `errors["gemini"]`,
so a rerun can separate the two.

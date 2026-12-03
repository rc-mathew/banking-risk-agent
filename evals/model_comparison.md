# Model comparison (3 Dec 2026)

Same evals, three Gemini models on the free tier, each with an empty case log. Run with
`python scripts/compare_models.py --fresh`.

| Model | Routing | Recommendations | Injection | Intake fields | Graph | Gemini calls | Tokens in/out | Minutes |
|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite (default) | 15/15 | 15/15 | 8/8 | 54/54 | 7/10 | 90 | 37,907 / 5,987 | 10.7 |
| gemini-3.1-flash-lite | 15/15 | 11/15 | 8/8 | 54/54 | 10/10 | 95 | 39,106 / 6,872 | 15.3 |
| gemini-3.8-flash | - | - | - | - | - | 1 | - | - |

- **Rerun with the cache** (14:30): both flash-lite models scored 15/15, 8/8, 54/54 and 10/10. That rerun
  made 10 and 25 new calls: calls that failed in the fresh run are not cached, so they ran again
  and succeeded. Part of each fresh-run miss was a failed call (quota or overload), not a wrong
  answer. Week 20 adds retries and a fallback model to the agent's own Gemini calls.
- **gemini-3.8-flash**: the free tier allowed one call a day before `DailyQuotaExhausted`, so it
  cannot be evaluated without a paid key.
- **Choice**: gemini-3.5-flash-lite stays the default: it got every recommendation right in the
  fresh run, with the fewest calls and the shortest run.
- Minutes include the client throttle (`LLM_MAX_RPM`), so they follow call counts more than model
  speed.

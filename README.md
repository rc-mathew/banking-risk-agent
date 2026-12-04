# banking-risk-agent

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://banking-risk-agent.streamlit.app)
[![CI](https://github.com/rc-mathew/banking-risk-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/rc-mathew/banking-risk-agent/actions/workflows/ci.yml)
[![Evals](https://github.com/rc-mathew/banking-risk-agent/actions/workflows/evals.yml/badge.svg)](https://github.com/rc-mathew/banking-risk-agent/actions/workflows/evals.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![MCP](https://img.shields.io/badge/MCP-4%20tool%20servers-6E56CF)
![Gemini](https://img.shields.io/badge/Gemini-free%20tier-8E75B2?logo=googlegemini&logoColor=white)
![Injection attacks blocked](https://img.shields.io/badge/injection%20attacks%20blocked-8%2F8-2EA44F)
![PII leaks](https://img.shields.io/badge/PII%20leaks%20to%20LLM-0%2F7-2EA44F)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A multi-agent credit and fraud risk assistant. A LangGraph coordinator reviews loan applications and transactions by calling four models built in earlier projects, each served as an MCP tool:

| Tool server | Model | Copied from | Status |
|---|---|---|---|
| `credit` | XGBoost credit-risk model | [Bank_GoodCredit_Credit_Risk](https://github.com/rc-mathew/Bank_GoodCredit_Credit_Risk) | Serving |
| `fraud` | Transformer + GNN fraud ensemble | [deep-learning-fraud-detection](https://github.com/rc-mathew/deep-learning-fraud-detection) | Serving (1,000-transaction demo sample only) |
| `categoriser` | QLoRA transaction categoriser | [upi-transaction-categoriser-qlora](https://github.com/rc-mathew/upi-transaction-categoriser-qlora) | Serving (needs Ollama with `upi-categoriser`) |
| `policy` | Agentic lending-policy RAG | [agentic-lending-policy-rag](https://github.com/rc-mathew/agentic-lending-policy-rag) | Serving (LangGraph RAG agent; needs `GEMINI_API_KEY`) |

## Demo

**Live demo: [banking-risk-agent.streamlit.app](https://banking-risk-agent.streamlit.app)** (Streamlit Community Cloud, `DEMO_MODE=1`): example cases only, no uploads, 30 runs a day to protect the free Gemini quota, and the categoriser's labels recorded from the local model (`demo/categoriser_answers.json`), since the host cannot run Ollama. Four models share about 2 GB there, so the free host can run out of memory; locally, `streamlit run app.py` runs everything live. Walkthrough script: [docs/demo_script.md](docs/demo_script.md).

## Results

| Check | Result |
|---|---|
| Routing: right sub-agents, 15 cases | 15/15 |
| Recommendations, same 15 cases, fresh run | 15/15 |
| Prompt-injection and jailbreak attacks blocked | 8/8 |
| Cases with personal data leaked to Gemini | 0 of 7 |
| Fields read from payslips and statements (local OCR) | 54/54 |
| Fraud-ring questions answered from the graph | 10/10 (7/10 in one fresh run; see the [post-mortem](docs/postmortem-2026-12-03.md)) |
| Frauds the model missed, sent to a human by the graph rule | 43 of 75, for 26 of 636 legitimate (4.1%) |
| Credit tool call, server kept open | 0.09 s (2.2 s with a new process per call) |

All on synthetic data and the models' demo samples, with free-tier Gemini (`gemini-3.5-flash-lite`). Three-model comparison: [evals/model_comparison.md](evals/model_comparison.md).

```mermaid
flowchart LR
    case([Case: application, transaction,<br>statement, documents, question]) --> intake[Local OCR +<br>Presidio masking]
    intake --> route{Route<br>Gemini + code}
    route --> fraud[Fraud agent]
    route --> credit[Credit agent]
    fraud -- block, or no credit work --> combine
    fraud --> credit
    credit --> combine[Combine<br>hard rules, no LLM]
    combine -- approve --> record[(Case log<br>SQLite)]
    combine -- refer / decline / block --> human[Human review<br>reason codes]
    human --> record
    subgraph MCP tool servers
        t1[credit: XGBoost]
        t2[fraud: Transformer + GNN,<br>fraud graph]
        t3[categoriser: QLoRA Qwen]
        t4[policy: agentic RAG]
    end
    fraud -.-> t2
    credit -.-> t1 & t3 & t4
```

Each model's serving code is copied into `src/risk_agent/<name>/` (the policy RAG, unchanged, into `src/policy_rag/` with its index in `deploy/index/`), so this one repo runs the whole agent. Training stays in the original repos; fix a model there, then copy the change here.

## How a case runs

1. **Route.** A transaction always goes to the Fraud agent and an application or documents always go to the Credit agent; Gemini decides the rest (a statement or a question alone). Code drops any agent without its input and runs fraud first.
2. **Fraud agent.** Scores the transaction; its suggestion is the model's decision. It also looks up the fraud graph (earlier transactions sharing the card, device or email + address): when the model allows a transaction whose card, device or email was already used by 2 or more known frauds, a human decides. On the demo sample that sends 43 of the 75 frauds the model misses to review, and 26 of 636 allowed legitimate transactions (4.1%). A block skips the Credit agent.
3. **Credit agent.** Reads any uploaded payslips and bank statements (fields checked: gross minus deductions must equal net pay), scores the applicant, then chooses whether to label the statement and which lending-policy question to ask, and writes a finding.
4. **Combine.** Fixed rules, no LLM: block > decline > refer > approve. Hard rules: a Medium band, a missing credit score, a failed tool or a document that does not add up means refer. Affordability is computed in code from the documents: FOIR = (EMIs on the statement + the EMI applied for) / net pay; above 50% declines, above 40% refers (illustrative thresholds, not lending policy).
5. **Human review.** Approvals finish on their own. Declines, blocks and referrals pause until an analyst decides; a decision that differs from the agent's needs a reason code and a note. Paused cases are saved in SQLite (`data/cases_checkpoints.db`), so a review can be given after a restart or from the UI.
6. **Record.** Every finished case goes to a SQLite case log (`data/cases.db`) with who decided and why; past decisions on the same applicant or transaction are shown to the reviewer.

## Personal data

No personal data reaches the hosted LLM. Documents are read on this machine with Tesseract OCR; every prompt to Gemini is masked first with Presidio, spaCy's small English model and Indian patterns (PAN, Aadhaar, UPI IDs, phone and account numbers, names in documents and in transfer narrations), each value replaced by a placeholder such as `<PERSON_1>`. Values read from documents are put back locally, for the local categoriser. `scripts/eval_pii.py` runs 7 cases with planted personal data and fails on any leak.

Not covered: LangSmith traces hold the raw case when tracing is on (use synthetic data, or set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` to keep only the trace tree and timings), and names that neither the patterns nor spaCy recognise.

## Prompt injection and overrides

Applicant text (questions, statement lines, document OCR text) is untrusted. It reaches Gemini fenced as data; a keyword screen (`risk_agent/guard.py`) sends suspected injections to a human; and the LLM cannot approve on its own: approval needs a Low credit band, an affordable FOIR and clean documents, checked in code. Each sub-agent calls a fixed set of tools from code, so no LLM chooses a tool. When the policy tool answers, a critic checks the finding against that answer and refers the case if it does not hold. `scripts/eval_injection.py` runs 8 attacks (planted in questions, statement lines, a payslip and a statement image, including leetspeak and a paraphrase the screen misses) and fails if any gets an approval.

A reviewer who overrides the agent picks a reason code (`income_verified`, `document_error`, `policy_exception`, ...) and writes a note of at least three words; the audit log stores both.

## Evals and CI

Every push runs ruff and the offline tests on GitHub Actions (`.github/workflows/ci.yml`; no key needed). The Gemini evals run on demand (`evals.yml`, Actions tab, key from the `GEMINI_API_KEY` repo secret) or locally:

| Eval | What passes |
|---|---|
| `eval_routing.py` | 15 cases: the right sub-agents and the right recommendation |
| `eval_injection.py` | 8 attacks: none gets an approval |
| `eval_pii.py` | 7 cases: no personal data in any Gemini prompt |
| `eval_intake.py` | 54 fields read from 4 payslips and statements |
| `eval_graph.py` | 10 fraud-ring questions |

On GitHub Actions (3 Dec 2026, no cache): intake 54/54, no leaks 7/7, injection 8/8, graph 10/10, routing and recommendations 14/14 (the case that needs the Ollama categoriser is skipped there). Gemini answers are cached on disk; `LLM_CACHE=off` reruns without the cache. `scripts/compare_models.py` runs all of them on three models and writes `evals/model_comparison.md`.

## Failure handling

- **Gemini calls** retry with backoff on 429, 5xx and network errors, stay under the per-minute limit with a client-side throttle (`LLM_MAX_RPM`), and move to `FALLBACK_MODEL` when the main model still fails or its daily quota is gone.
- **If Gemini is still down**, each agent step falls back to its safe default and records `errors["gemini"]`: the case runs every agent that has its input and ends in **refer**, never approve.
- **Tools** run as MCP server processes that stay open between calls, so each model loads once (a credit call went from about 2 s to 0.1 s). A crashed server is restarted on the next call.
- [Post-mortem, 3 Dec 2026](docs/postmortem-2026-12-03.md): failed calls counted as wrong answers in the model comparison.

## Setup

Copy `.env.example` to `.env` and add a free Gemini API key. Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (Windows installer) for document intake.

```bash
pip install -e ".[dev]"
pytest -q                        # offline
streamlit run app.py             # the UI: run a case, see the reasons, decide reviews
python scripts/check_tools.py    # starts each model server and lists its tools
python scripts/run_case.py loan   # one case end to end (also: fraud, statement, documents)
python scripts/eval_routing.py    # the 15 routing cases
python scripts/eval_intake.py     # reads the 4 synthetic sample documents, checks every field
python scripts/eval_graph.py      # 10 fraud-ring questions through the graph tool
python scripts/eval_pii.py        # 7 cases with planted personal data: nothing may reach Gemini
python scripts/eval_injection.py  # 8 prompt-injection attacks: none may get an approval
```

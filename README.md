# banking-risk-agent

A multi-agent credit and fraud risk assistant. A LangGraph coordinator reviews loan applications and transactions by calling four models built in earlier projects, each served as an MCP tool:

| Tool server | Model | Copied from | Status |
|---|---|---|---|
| `credit` | XGBoost credit-risk model | [Bank_GoodCredit_Credit_Risk](https://github.com/rc-mathew/Bank_GoodCredit_Credit_Risk) | Serving |
| `fraud` | Transformer + GNN fraud ensemble | [deep-learning-fraud-detection](https://github.com/rc-mathew/deep-learning-fraud-detection) | Serving (1,000-transaction demo sample only) |
| `categoriser` | QLoRA transaction categoriser | [upi-transaction-categoriser-qlora](https://github.com/rc-mathew/upi-transaction-categoriser-qlora) | Serving (needs Ollama with `upi-categoriser`) |
| `policy` | Agentic lending-policy RAG | [agentic-lending-policy-rag](https://github.com/rc-mathew/agentic-lending-policy-rag) | Serving (LangGraph RAG agent; needs `GEMINI_API_KEY`) |

Each model's serving code is copied into `src/risk_agent/<name>/` (the policy RAG, unchanged, into `src/policy_rag/` with its index in `deploy/index/`), so this one repo runs the whole agent. Training stays in the original repos; fix a model there, then copy the change here.

Work in progress (week 12 of the build plan).

## Setup

Copy `.env.example` to `.env` and add a free Gemini API key (only the policy tool needs it).

```bash
pip install -e ".[dev]"
pytest -q                        # offline
python scripts/check_tools.py    # starts each model server and lists its tools
```

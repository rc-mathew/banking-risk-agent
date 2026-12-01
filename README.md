# banking-risk-agent

A multi-agent credit and fraud risk assistant. A LangGraph coordinator reviews loan applications and transactions by calling four models built in earlier projects, each served as an MCP tool:

| Tool server | Model | Repo | Status |
|---|---|---|---|
| `credit` | XGBoost credit-risk model | [Bank_GoodCredit_Credit_Risk](https://github.com/rc-mathew/Bank_GoodCredit_Credit_Risk) | Serving |
| `fraud` | Transformer + GNN fraud ensemble | [deep-learning-fraud-detection](https://github.com/rc-mathew/deep-learning-fraud-detection) | Not yet an MCP server |
| `categoriser` | QLoRA transaction categoriser | [upi-transaction-categoriser-qlora](https://github.com/rc-mathew/upi-transaction-categoriser-qlora) | Not yet an MCP server |
| `policy` | Agentic lending-policy RAG | [agentic-lending-policy-rag](https://github.com/rc-mathew/agentic-lending-policy-rag) | Not yet an MCP server |

Work in progress (week 12 of the build plan).

## Setup

Clone the four model repos next to this one, each with its own `.venv`. The agent starts each model's server with that repo's Python, so their dependencies never share an environment.

```bash
pip install -e ".[dev]"
pytest -q                        # offline
python scripts/check_tools.py    # starts each model server and lists its tools
```

Set `RISK_AGENT_REPOS` if the model repos are not in the folder above this one.

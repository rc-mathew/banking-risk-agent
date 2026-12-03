"""Risk Agent UI: run a case, see why the agent recommends what it does, and decide reviews.

Run:  streamlit run app.py   (from the repo root, with .env set up as for the scripts)
"""

import json
import tempfile
from pathlib import Path

import streamlit as st

from risk_agent import coordinator as co
from risk_agent.examples import CASES

st.set_page_config(page_title="Risk Agent", layout="wide")
st.title("Banking Risk Agent")
st.caption("Fraud and credit sub-agents over MCP tools. Hard rules have the last word; "
           "declines, blocks and referrals wait for a human.")

COLOURS = {"approve": "green", "refer": "orange", "decline": "red", "block": "red"}


def show(out: dict) -> None:
    rec = out.get("recommendation", "-")
    st.subheader(f":{COLOURS.get(rec, 'gray')}[{rec.upper()}]")
    st.write(f"Agents run: {', '.join(out.get('ran', [])) or 'none'} · "
             f"Gemini calls: {out.get('llm_calls', 0)}")
    for reason in out.get("reasons", []):
        st.markdown(f"- {reason}")
    if out.get("errors"):
        st.warning("Errors: " + "; ".join(f"{k}: {v}" for k, v in out["errors"].items()))
    with st.expander("Tool results"):
        st.json(out.get("results", {}))
    if out.get("history"):
        with st.expander("Past decisions on this applicant or transaction"):
            st.json(out["history"])


def review_form(packet: dict, key: str) -> None:
    """Ask for the analyst's decision on a paused case."""
    with st.form(key):
        if packet.get("error"):
            st.error(packet["error"])
        decision = st.radio("Decision", packet["options"], horizontal=True,
                            index=packet["options"].index(packet["recommendation"])
                            if packet["recommendation"] in packet["options"] else 0)
        reviewer = st.text_input("Your name")
        code = st.selectbox("Reason code (needed if you differ from the agent)",
                            [""] + packet["reason_codes"])
        note = st.text_input("What you checked (3+ words if you differ)")
        if st.form_submit_button("Submit decision"):
            out = co.review(packet["case_id"], decision, reviewer, note, code)
            if "review_packet" in out:
                st.error(out["review_packet"]["error"])
            else:
                st.success(f"Recorded: {out['audit']['decision']} by {out['audit']['reviewer']}")
                st.session_state.pop("last", None)


run_tab, queue_tab = st.tabs(["Run a case", f"Review queue ({len(co.pending())})"])

with run_tab:
    name = st.selectbox("Example case", list(CASES))
    case = dict(CASES[name])
    case.pop("case_id", None)  # a fresh id per run
    text = st.text_area("Case (JSON; edit freely)", json.dumps(case, indent=2), height=260)
    uploads = st.file_uploader("Add payslips or statements (PNG, JPG or PDF)",
                               type=["png", "jpg", "jpeg", "pdf"], accept_multiple_files=True)
    if st.button("Run case", type="primary"):
        try:
            case = json.loads(text)
        except json.JSONDecodeError as e:
            st.error(f"The case is not valid JSON: {e}")
            st.stop()
        if uploads:
            folder = Path(tempfile.mkdtemp())
            for f in uploads:  # OCR and masking run on this machine; only masked text leaves it
                (folder / f.name).write_bytes(f.getvalue())
            case["documents"] = case.get("documents", []) + [str(folder / f.name) for f in uploads]
        with st.spinner("Agents at work (tools, then Gemini)..."):
            st.session_state["last"] = co.run(case)
    if out := st.session_state.get("last"):
        show(out)
        if "review_packet" in out:
            st.info("This case waits for a reviewer: decide here or in the Review queue.")
            review_form(out["review_packet"], "review-last")

with queue_tab:
    packets = co.pending()
    if not packets:
        st.write("No cases are waiting for a reviewer.")
    for packet in packets:
        with st.expander(f"Case {packet['case_id']}: agent says {packet['recommendation']}"):
            show(packet)
            review_form(packet, f"review-{packet['case_id']}")

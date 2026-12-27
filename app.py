"""FinBase Customer Support Assistant - Streamlit chat interface (public demo).

Run locally: streamlit run app.py
"""
import os
import sys

# Streamlit Cloud ships an old sqlite3; ChromaDB needs >= 3.35.
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import streamlit as st

try:  # Streamlit Cloud secrets -> environment (locally the .env file is used)
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from rag.pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="FinBase Support Assistant", page_icon="🏦", layout="wide")

SUGGESTIONS = {
    "Fixed Deposits": ["What is the minimum amount to open an FD?", "What FD rate do senior citizens get for 1 year?"],
    "UPI & Payments": ["My UPI payment failed but money was debited. When will I get it back?",
                       "How much can I send by UPI after resetting my PIN?"],
    "Credit Cards": ["What are the fees and cashback on the Neo credit card?", "How is the minimum amount due calculated?"],
    "Savings": ["Is the savings account zero balance?", "How many free ATM withdrawals do I get?"],
    "Personal Loans": ["What is the foreclosure charge if I close my loan in 18 months?", "What is the loan processing fee?"],
    "KYC & Security": ["Which documents are accepted for KYC?", "What do I need for Video KYC?"],
}


@st.cache_resource(show_spinner="Loading the FinBase knowledge base (first start builds the index, ~1 min)...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


if not os.getenv("GROQ_API_KEY"):
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv())
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Add it to Streamlit Secrets or a local .env file.")
    st.stop()

rag = load_pipeline()
st.session_state.setdefault("history", [])     # [{"question", "answer", "result"}]

with st.sidebar:
    st.header("🏦 FinBase Support")
    st.caption("Answers come only from FinBase's six official policy documents, with sources.")
    st.markdown("**Try a question**")
    for cat, qs in SUGGESTIONS.items():
        with st.expander(cat):
            for q in qs:
                if st.button(q, key=q, use_container_width=True):
                    st.session_state.pending = q
    st.divider()
    show_debug = st.toggle("Show retrieved chunks and scores", value=False)
    if st.button("🔄 New conversation", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption(f"Index: {len(rag.chunks)} chunks · all-MiniLM-L6-v2 + BM25 hybrid · ChromaDB · Groq LLM")

st.title("FinBase Customer Support Assistant")
st.caption("Ask about fixed deposits, UPI and refunds, credit cards, savings accounts, personal loans, or KYC and security.")


def render_result(res: dict):
    st.markdown(res["answer"])
    if res["grounded"] and res["sources"]:
        st.markdown("**Sources**")
        for s in res["sources"]:
            clause = f" · clauses {s['clauses']}" if s["clauses"] else ""
            sub = f" › {s['subsection']}" if s["subsection"] and not s["subsection"].startswith("FAQ") else ""
            faq = f" › {s['subsection']}" if s["subsection"].startswith("FAQ") else ""
            st.caption(f"📄 {s['document']} ({s['category']}) · {s['section']}{sub}{faq} · page {s['page']}{clause}")
        st.caption(f"Retrieval confidence: {res['confidence']:.0%}")
    else:
        st.info("No supporting information was found in the knowledge base, so no answer was generated.")
    if res["standalone_question"] != res["question"]:
        st.caption(f"Follow-up understood as: *{res['standalone_question']}*")
    if show_debug:
        with st.expander("Retrieved chunks"):
            for r in res["retrieved"]:
                d = f"distance {r['distance']}" if r["distance"] is not None else "keyword match"
                st.markdown(f"**#{r['rank']} · {r['document']} · {r['section']} · {d}**")
                st.text(r["text"][:700])


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_result(turn["result"])

question = st.chat_input("Ask your question...") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching FinBase policies..."):
            try:
                past = [{"question": t["question"], "answer": t["answer"]} for t in st.session_state.history]
                result = rag.ask(question, past)
            except Exception as e:
                st.error(f"Sorry, the assistant is unavailable right now ({type(e).__name__}). Please try again.")
                st.stop()
        render_result(result)
    st.session_state.history.append({"question": question, "answer": result["answer"], "result": result})

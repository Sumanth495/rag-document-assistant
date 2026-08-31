"""Streamlit UI: upload documents, select which docs to chat with, see cited
answers, and keep chat history across restarts (persisted server-side via
the FastAPI backend + SQLite — see app/storage/db.py).
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Hybrid RAG Research Assistant", page_icon="📄", layout="wide")
st.title("📄 Hybrid RAG Research Assistant")
st.caption("Hybrid retrieval (dense + BM25 + cross-encoder re-ranking) over your own research papers.")


def _get(path, **kwargs):
    return requests.get(f"{API_URL}{path}", timeout=kwargs.pop("timeout", 10), **kwargs)


def _post(path, **kwargs):
    return requests.post(f"{API_URL}{path}", **kwargs)


# ---------------- Sidebar: upload + document selection ----------------
with st.sidebar:
    st.header("Documents")

    uploaded_file = st.file_uploader("Upload a paper (PDF, DOCX, MD, TXT)", type=["pdf", "docx", "md", "txt"])
    if uploaded_file and st.button("Index document", use_container_width=True):
        with st.spinner("Parsing, chunking, and indexing..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            resp = _post("/documents/upload", files=files)
        if resp.ok:
            data = resp.json()
            st.success(f"Indexed {data['chunks']} chunks from {data['pages']} pages.")
            st.rerun()
        else:
            st.error(f"Upload failed: {resp.text}")

    st.divider()

    try:
        documents = _get("/documents").json()
    except requests.exceptions.RequestException:
        documents = []
        st.warning("Backend not reachable — start the FastAPI server first.")

    if documents:
        st.subheader(f"{len(documents)} document(s) indexed")
        doc_names = [d["filename"] for d in documents]
        selected_docs = st.multiselect(
            "Chat across (leave empty = all documents)",
            options=doc_names,
            default=[],
            help="Scope your questions to specific papers, or leave empty to search everything indexed.",
        )
        for d in documents:
            st.caption(f"📄 {d['filename']} — {d['pages']} pages, {d['chunks']} chunks")
    else:
        selected_docs = []
        st.info("No documents indexed yet — upload one above.")

    st.divider()
    if st.button("Clear chat history", use_container_width=True):
        _post_result = requests.delete(f"{API_URL}/chat/history")
        st.session_state.messages = []
        st.rerun()

    try:
        health = _get("/health").json()
        st.metric("Chunks indexed", health.get("indexed_chunks", 0))
    except requests.exceptions.RequestException:
        pass


# ---------------- Load persisted chat history on first render ----------------
if "messages" not in st.session_state:
    try:
        history = _get("/chat/history").json()
        st.session_state.messages = [
            {"role": m["role"], "content": m["content"], "sources": m.get("sources")} for m in history
        ]
    except requests.exceptions.RequestException:
        st.session_state.messages = []


def _render_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander("Sources"):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"**[{i}]** {src.get('source')} (page {src.get('page')}) "
                f"— relevance: {src.get('rerank_score', 0):.2f}"
            )
            st.caption((src.get("text_preview") or "") + "...")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        _render_sources(msg.get("sources"))


# ---------------- Chat input ----------------
if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question, "sources": None})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            resp = _post(
                "/query",
                json={
                    "question": question,
                    "top_k": 5,
                    "sources": selected_docs or None,
                },
            )
        if resp.ok:
            data = resp.json()
            st.markdown(data["answer"])
            _render_sources(data.get("sources"))
            st.session_state.messages.append(
                {"role": "assistant", "content": data["answer"], "sources": data.get("sources")}
            )
        else:
            st.error(f"Query failed: {resp.text}")

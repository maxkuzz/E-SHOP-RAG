"""Web chat for the RAG.  Run:  streamlit run src/app.py   (Ollama must be running)

Streamlit re-runs this whole script after every user action, so the chat history
is kept in st.session_state. The models are loaded only once (rag.components() is cached).
"""
import httpx
import streamlit as st

import rag

st.title("E-shop Assistant")
st.markdown('<p class="subtitle">Answers from 10 PDF documents and the shop ontology</p>', unsafe_allow_html=True)

# Design (colours are in .streamlit/config.toml). Streamlit has no option to align chat
# messages, so CSS: user bubble blue on the right, bot bubble white on the left, no avatars.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap');
p, li, h1, textarea { font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif !important; }
[data-testid="stHeader"], [data-testid="stBottom"] > div { background: transparent; }
.block-container { padding-top: 3rem; max-width: 760px; }
h1 { text-align: center; font-size: 1.6rem !important; font-weight: 600 !important; letter-spacing: -0.02em; }
.subtitle { text-align: center; color: #86868b; margin-top: -0.8rem; margin-bottom: 2rem; }
[data-testid^="stChatMessageAvatar"] { display: none; }
.stChatMessage { border-radius: 20px; padding: 0.8rem 1.1rem; }
.stChatMessage:has([data-testid="stChatMessageAvatarUser"]) {
    background: #0071e3; width: fit-content; max-width: 75%; margin-left: auto;
}
.stChatMessage:has([data-testid="stChatMessageAvatarUser"]) p { color: #ffffff; }
.stChatMessage:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: #ffffff; max-width: 85%; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
}
[data-testid="stChatInput"] { border-radius: 24px; background: #ffffff; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08); }
</style>
""", unsafe_allow_html=True)

# Without Ollama the embeddings and the LLM wait forever, so check it first and stop with a clear message
try:
    httpx.get("http://localhost:11434/api/version", timeout=2)
except httpx.HTTPError:
    st.error("Ollama is not running. Start the Ollama app and refresh the page (F5).")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# show the history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])

if question := st.chat_input("Ask about products, orders, returns, consumer rights..."):
    st.chat_message("user").markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            hits = rag.retrieve(question)  # BM25 + FAISS + RRF + reranker
        answer = st.write_stream(rag.answer_stream(question, hits))  # LLM answer, printed while generated
        sources = "\n".join(f"- [{i}] {rag.source_label(doc)}" for i, (_, doc) in enumerate(hits, 1))
        if sources:
            st.markdown("**Sources:**\n" + sources)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": f"{answer}\n\n**Sources:**\n{sources}" if sources else answer})

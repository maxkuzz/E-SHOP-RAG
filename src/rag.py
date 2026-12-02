"""RAG pipeline:  question -> BM25 + FAISS -> RRF fusion -> cross-encoder reranker -> prompt -> qwen3.5 (Ollama).

Used by the web chat (app.py) and the evaluation (run_eval.py).
Needs a running Ollama and the index built with build_index.py.
"""
import json
import re
import time
from functools import lru_cache
from types import SimpleNamespace

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config as cfg

SYSTEM_PROMPT = """You are the customer assistant of E-Shop Demo, an online shop selling electronics and clothing.
Answer the question using ONLY the numbered context passages below.
- After every claim, cite the passage it comes from, for example [1] or [2][3].
- If the context does not contain the answer, say that you don't know based on the available documents. Do not guess.
- Answer in the same language as the question. Be concise.
- Only if the question is about laws or consumer rights, add one sentence that this is general information, not legal advice."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

NO_CONTEXT_ANSWER = "I don't know: the knowledge base contains no relevant documents for this question."


def tokenize(text: str) -> list[str]:
    """BM25 tokenizer: lowercase words without punctuation ('MacBook Pro 16?' -> ['macbook', 'pro', '16'])."""
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def components() -> SimpleNamespace:
    """Loads everything once: BM25 (rebuilt from chunks.jsonl), FAISS, RRF ensemble, reranker, LLM."""
    with cfg.CHUNKS_FILE.open(encoding="utf-8") as f:
        docs = [Document(page_content=r["text"], metadata=r["metadata"]) for r in map(json.loads, f)]
    bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenize, k=cfg.K_BM25)
    # FAISS stores the texts in a pickle file; loading it is safe because build_index.py created it.
    store = FAISS.load_local(str(cfg.INDEX_DIR), OllamaEmbeddings(model=cfg.EMBED_MODEL),
                             allow_dangerous_deserialization=True)
    dense = store.as_retriever(search_kwargs={"k": cfg.K_DENSE})
    # EnsembleRetriever merges the two ranked lists with Reciprocal Rank Fusion:
    # score(doc) = sum over lists of  weight / (60 + rank of doc in that list)
    hybrid = EnsembleRetriever(retrievers=[bm25, dense], weights=cfg.RRF_WEIGHTS)
    reranker = HuggingFaceCrossEncoder(model_name=cfg.RERANK_MODEL)
    llm = ChatOllama(model=cfg.LLM_MODEL, temperature=cfg.TEMPERATURE, num_ctx=cfg.NUM_CTX,
                     reasoning=False)  # reasoning=False: no "thinking" tokens, much faster on CPU
    return SimpleNamespace(hybrid=hybrid, reranker=reranker, llm=llm)


def source_label(doc: Document) -> str:
    m = doc.metadata
    return f"ontology: {m['entity']}" if m["source"] == "ontology" else f"{m['source']}, page {m['page']}"


def retrieve(question: str) -> list[tuple[float, Document]]:
    """BM25 + FAISS -> RRF -> reranker. Returns up to TOP_N (rerank score, document) pairs above the threshold."""
    c = components()
    fused = c.hybrid.invoke(question)  # BM25 top-10 + FAISS top-10, merged by RRF
    scores = c.reranker.score([(question, d.page_content) for d in fused])  # relevance 0..1 per pair
    ranked = sorted(zip(scores, fused), key=lambda pair: pair[0], reverse=True)
    return [(float(s), d) for s, d in ranked[:cfg.TOP_N] if s >= cfg.MIN_RERANK_SCORE]


def build_context(hits: list[tuple[float, Document]]) -> str:
    return "\n\n".join(f"[{i}] ({source_label(d)})\n{d.page_content}" for i, (_, d) in enumerate(hits, 1))


def answer_stream(question: str, hits: list[tuple[float, Document]]):
    """Yields the answer piece by piece (the web chat shows it while it is being generated)."""
    if not hits:
        yield NO_CONTEXT_ANSWER  # nothing relevant found -> do not let the LLM guess
        return
    for chunk in (PROMPT | components().llm).stream({"context": build_context(hits), "question": question}):
        yield chunk.content


def answer(question: str) -> dict:
    """One call for other code (the evaluation): answer text + sources + time."""
    start = time.time()
    hits = retrieve(question)
    text = "".join(answer_stream(question, hits))
    return {"answer": text, "sources": [source_label(d) for _, d in hits], "seconds": round(time.time() - start, 1)}


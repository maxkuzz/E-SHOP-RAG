"""Builds the index once: ontology cards + PDF chunks -> embeddings (bge-m3 in Ollama) -> FAISS on disk.

The same documents are also saved to chunks.jsonl, because BM25 is an in-memory index that rag.py
rebuilds from this file at start-up (it takes well under a second).
Run:  python src/build_index.py   (Ollama must be running)
"""
import json
import time

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

from config import CHUNKS_FILE, EMBED_MODEL, INDEX_DIR
from ingest_ontology import load_ontology_docs
from ingest_pdf import load_pdf_chunks

BATCH = 64


def main() -> None:
    docs = load_ontology_docs() + load_pdf_chunks()
    print(f"Embedding {len(docs)} documents with {EMBED_MODEL} ...")
    start = time.time()
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    # batches: one request with all documents makes the Ollama server drop the connection
    store = FAISS.from_documents(docs[:BATCH], embeddings)
    for i in range(BATCH, len(docs), BATCH):
        store.add_documents(docs[i:i + BATCH])
        print(f"  {min(i + BATCH, len(docs))}/{len(docs)}")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(INDEX_DIR))
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d.page_content, "metadata": d.metadata}, ensure_ascii=False) + "\n")
    print(f"Done in {time.time() - start:.0f} s -> {INDEX_DIR}")


if __name__ == "__main__":
    main()

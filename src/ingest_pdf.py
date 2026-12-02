"""PDF files -> text chunks with metadata {source: file name, page: page number}.

Run alone to see how many chunks every PDF gives:  python src/ingest_pdf.py
"""
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, PDF_DIR


def load_pdf_chunks() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        pages = PyPDFLoader(str(pdf)).load()
        for p in pages:
            p.page_content = " ".join(p.page_content.split())  # PDF text breaks lines mid-sentence
            p.metadata = {"source": pdf.name, "page": p.metadata.get("page", 0) + 1}
        file_chunks = [c for c in splitter.split_documents(pages) if len(c.page_content) > 100]
        print(f"{pdf.name}: {len(pages)} pages -> {len(file_chunks)} chunks")
        chunks += file_chunks
    return chunks


if __name__ == "__main__":
    chunks = load_pdf_chunks()
    print(f"Total: {len(chunks)} chunks\nExample:\n{chunks[0].metadata}\n{chunks[0].page_content[:500]}")

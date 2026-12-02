"""All settings in one place. To compare models, change LLM_MODEL and rerun rag.py."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "raw" / "pdfs"
ONTOLOGY_FILE = ROOT / "data" / "raw" / "ontology" / "eshop-ontology.owl"
INDEX_DIR = ROOT / "data" / "index"
CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"

# Models (LLM and embeddings run in Ollama, the reranker runs in Python via sentence-transformers)
LLM_MODEL = "qwen3.5:4b"            # "qwen3.5:9b" for the quality comparison
EMBED_MODEL = "bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# Chunking
CHUNK_SIZE = 1500                   # characters, roughly 350 tokens
CHUNK_OVERLAP = 200

# Retrieval
K_BM25 = 10                         # candidates from keyword search
K_DENSE = 10                        # candidates from vector search
RRF_WEIGHTS = [0.5, 0.5]            # BM25, dense
TOP_N = 3                           # chunks passed to the LLM after reranking
# measured: off-topic questions <= 0.002, weakest real one (Slovak question) 0.0196
MIN_RERANK_SCORE = 0.01           # below this a chunk is treated as irrelevant (score is 0..1)

# Generation
NUM_CTX = 8192                      # Ollama context window; the default is too small for RAG prompts
TEMPERATURE = 0.1

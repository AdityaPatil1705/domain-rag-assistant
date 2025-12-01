import os
from pathlib import Path

# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "db" / "chroma"

# CSV file path
RAW_DATA_PATH = DATA_DIR / "domain_rag_synthetic_50k.csv"

# Make sure DB directory exists
os.makedirs(DB_DIR, exist_ok=True)

# ---- Embedding model ----
# This is a strong, free English embedding model
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# ---- Vector DB / Chroma ----
COLLECTION_NAME = "domain_rag_collection"

# ---- Chunking parameters (we can tune later) ----
# These are in *characters* for now. Later we can upgrade to token-based chunking.
CHUNK_SIZE_CHARS = 800        # how big each chunk is
CHUNK_OVERLAP_CHARS = 150     # overlap between chunks to preserve context

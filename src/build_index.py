import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import chromadb
from src.chunking import advanced_chunk


from src.config import (
    RAW_DATA_PATH,
    DB_DIR,
    EMBEDDING_MODEL_NAME,
    COLLECTION_NAME,
    CHUNK_SIZE_CHARS,
    CHUNK_OVERLAP_CHARS,
)


def simple_chunk(text: str, chunk_size: int, overlap: int):
    """
    Simple character-based chunker with overlap.
    We'll replace this later with a better token-based chunker,
    but this is enough for a first working index.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        # move window with overlap
        start = end - overlap

    return chunks


def _flush_batch(collection, embedder, texts, metas, ids):
    """
    Embed a batch of texts and add them to the Chroma collection.
    """
    print(f"Embedding batch of {len(texts)}...")
    vectors = embedder.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).tolist()

    collection.add(
        documents=texts,
        metadatas=metas,
        ids=ids,
        embeddings=vectors,
    )


def build_index(batch_size: int = 512):
    """
    Build the Chroma index from the CSV:
    - Load rows
    - Build chunks
    - Embed chunks
    - Insert into Chroma
    """
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"CSV not found at {RAW_DATA_PATH}")

    print(f"Loading dataset from {RAW_DATA_PATH} ...")
    df = pd.read_csv(RAW_DATA_PATH)

    print(f"Total rows in CSV: {len(df)}")

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} ...")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print(f"Initializing ChromaDB at: {DB_DIR}")
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # We'll pass embeddings manually, so no embedding_function here
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # we can experiment with this later
    )

    texts = []
    metas = []
    ids = []

    chunk_count = 0

    # Iterate over rows and create chunks
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Indexing rows"):
        doc_id = str(row["id"])
        domain = row["domain"]
        title = row["title"]
        content = row["content"]
        created_at = row["created_at"]

        full_text = f"{title}\n\n{content}"

        # Advanced, token-aware, sentence-based chunking
        chunks = advanced_chunk(
            full_text,
            max_tokens=256,
            overlap_tokens=40,
        )


        for i, ch in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            chunk_count += 1

            texts.append(ch)
            metas.append(
                {
                    "doc_id": doc_id,
                    "domain": domain,
                    "title": title,
                    "created_at": created_at,
                    "chunk_index": i,
                }
            )
            ids.append(chunk_id)

            if len(texts) >= batch_size:
                _flush_batch(collection, embedder, texts, metas, ids)
                texts, metas, ids = [], [], []

    # Flush whatever is left
    if texts:
        _flush_batch(collection, embedder, texts, metas, ids)

    print("✅ Indexing complete.")
    print(f"Total chunks stored: {chunk_count}")


if __name__ == "__main__":
    build_index()

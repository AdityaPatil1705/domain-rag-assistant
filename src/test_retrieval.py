import chromadb
from sentence_transformers import SentenceTransformer

from src.config import DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME


def test_query(query: str, top_k: int = 5):
    print(f"\n=== TEST QUERY ===")
    print(f"Query: {query}\n")

    # 1. Load the embedding model
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # 2. Connect to Chroma
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    # 3. Embed the query
    query_embedding = embedder.encode([query], convert_to_numpy=True).tolist()

    # 4. Query the vector DB
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results.get("distances", [[None] * len(docs)])[0]

    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        print("--------------------------------------------------")
        print(f"Result #{i}")
        print(f"Domain:   {meta.get('domain')}")
        print(f"Title:    {meta.get('title')}")
        print(f"Dist/Sim: {dist}")
        print("Preview: ", doc[:220].replace("\n", " "), "...")
    print("--------------------------------------------------\n")


if __name__ == "__main__":
    # Try a finance query
    test_query("How can I create a monthly budget as a student?", top_k=5)

    # Try a university query
    test_query("What are credit requirements for graduation?", top_k=5)

    # Try a tech support query
    test_query("How do I fix common Wi-Fi issues at home?", top_k=5)

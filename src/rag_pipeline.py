import textwrap
from typing import List, Dict, Optional

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
)
from src.llm_client import generate_answer, generate_open_answer


# ---- Global objects reused across calls ----
_embedder: SentenceTransformer = SentenceTransformer(EMBEDDING_MODEL_NAME)
_client = chromadb.PersistentClient(path=str(DB_DIR))
_collection = _client.get_collection(COLLECTION_NAME)


def retrieve_chunks(
    query: str,
    top_k: int = 5,
    domain_filter: Optional[str] = None,
) -> List[Dict]:
    """
    Retrieve top-k chunks from Chroma for a given query.
    Optionally filter by domain.
    """
    query_embedding = _embedder.encode([query], convert_to_numpy=True).tolist()
    where_clause = {"domain": domain_filter} if domain_filter else None

    results = _collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_clause,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results.get("distances", [[None] * len(docs)])[0]

    out = []
    for doc, meta, dist in zip(docs, metas, dists):
        out.append(
            {
                "text": doc,
                "metadata": meta,
                "distance": dist,
            }
        )
    return out


def build_context(retrieved_chunks: List[Dict], max_chars: int = 2500) -> str:
    """
    Concatenate retrieved chunks into a single context string,
    truncated to max_chars.
    """
    pieces = []
    total_len = 0
    for item in retrieved_chunks:
        text = item["text"].strip().replace("\n\n", "\n")
        if total_len + len(text) > max_chars:
            break
        pieces.append(text)
        total_len += len(text)

    return "\n\n---\n\n".join(pieces)


def build_user_prompt(question: str, context: str) -> str:
    return f"""
You are a domain-specific assistant with STRICT RULES:

- You must answer ONLY using the provided context.
- If the context does not contain enough information to answer the question,
  you MUST reply with exactly:
  "I don't know based on the given data."
- Do NOT add generic advice.
- Do NOT invent steps, examples, or knowledge not present in the context.
- Do NOT explain why you don't know. Just return that one sentence.

### CONTEXT:
{context}

### QUESTION:
{question}

### ANSWER (STRICTLY GROUNDED IN CONTEXT):
""".strip()


def answer_question(
    question: str,
    top_k: int = 5,
    domain_filter: Optional[str] = None,
    max_context_chars: int = 2500,
) -> Dict:
    """
    End-to-end RAG with fallback:
    1. Retrieve chunks
    2. Build context
    3. Call local LLM with strict grounding
    4. If LLM says "I don't know based on the given data.", fall back to open LLM answer
    """
    # Step 1: retrieve
    retrieved = retrieve_chunks(
        query=question,
        top_k=top_k,
        domain_filter=domain_filter,
    )

    # If retrieval returns nothing at all -> direct open-LLM fallback
    if not retrieved:
        open_answer = generate_open_answer(question)
        return {
            "answer": open_answer,
            "chunks": [],
            "question": question,
            "domain_filter": domain_filter,
            "mode": "fallback_no_retrieval",
        }

    # Step 2: context
    context = build_context(retrieved, max_chars=max_context_chars)

    # Step 3: prompts for strict RAG
    system_prompt = (
        "You are a helpful, precise domain-specific assistant. "
        "You must stay strictly grounded in the provided context."
    )
    user_prompt = build_user_prompt(question, context)

    # Step 4: local LLM (grounded)
    grounded_answer = generate_answer(system_prompt, user_prompt)

    # Normalize to check strict 'don't know' condition
    cleaned = grounded_answer.strip().lower()

    if cleaned == "i don't know based on the given data." or cleaned == "i don't know based on the given data":
        # Fall back to general-purpose LLM answer
        open_answer = generate_open_answer(question)
        return {
            "answer": open_answer,
            "chunks": retrieved,
            "question": question,
            "domain_filter": domain_filter,
            "mode": "fallback_open_llm",
        }

    # Otherwise, we use the grounded RAG answer
    return {
        "answer": grounded_answer,
        "chunks": retrieved,
        "question": question,
        "domain_filter": domain_filter,
        "mode": "rag_grounded",
    }

from typing import List
import re

from transformers import AutoTokenizer
from src.config import EMBEDDING_MODEL_NAME


# Load tokenizer once and reuse
_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)


def _split_into_sentences(text: str) -> List[str]:
    """
    Lightweight sentence splitter using punctuation.
    Not perfect, but good enough for our synthetic corpus.
    """
    text = text.strip()
    if not text:
        return []

    # Normalize spaces
    text = re.sub(r"\s+", " ", text)

    # Split on ., !, ? followed by space
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def _count_tokens(text: str) -> int:
    """
    Count tokens using the embedding model's tokenizer.
    """
    if not text:
        return 0
    tokens = _tokenizer.encode(text, add_special_tokens=False)
    return len(tokens)


def advanced_chunk(
    text: str,
    max_tokens: int = 256,
    overlap_tokens: int = 40,
) -> List[str]:
    """
    Advanced chunking:
    - Split into sentences
    - Pack sentences into chunks up to max_tokens
    - Add token-based overlap between consecutive chunks

    This is more "top-notch" than simple char-based splitting and tends to
    produce semantically coherent chunks with controlled length.
    """
    text = text.strip()
    if not text:
        return []

    sentences = _split_into_sentences(text)
    if not sentences:
        return []

    chunks: List[str] = []
    current_sentences: List[str] = []
    current_tokens = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        sent_tokens = _count_tokens(sent)

        # If a single sentence is longer than max_tokens, we still keep it as a single chunk.
        if sent_tokens > max_tokens:
            # Flush current chunk if non-empty
            if current_sentences:
                chunks.append(" ".join(current_sentences).strip())
                current_sentences = []
                current_tokens = 0

            chunks.append(sent)
            continue

        # If adding this sentence would exceed max_tokens -> finalize current chunk
        if current_tokens + sent_tokens > max_tokens and current_sentences:
            chunk_text = " ".join(current_sentences).strip()
            if chunk_text:
                chunks.append(chunk_text)

            # Build overlap: keep tail of previous chunk up to overlap_tokens
            overlap_sentences: List[str] = []
            overlap_token_count = 0
            # walk backwards through sentences in current chunk
            for prev_sent in reversed(current_sentences):
                prev_tokens = _count_tokens(prev_sent)
                if overlap_token_count + prev_tokens > overlap_tokens:
                    break
                overlap_sentences.insert(0, prev_sent)
                overlap_token_count += prev_tokens

            # Start new chunk with overlap part
            current_sentences = overlap_sentences.copy()
            current_tokens = sum(_count_tokens(s) for s in current_sentences)

        # Add current sentence
        current_sentences.append(sent)
        current_tokens += sent_tokens

    # Flush last chunk
    if current_sentences:
        chunk_text = " ".join(current_sentences).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks

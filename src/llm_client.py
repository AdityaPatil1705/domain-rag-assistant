import ollama

# Default local LLM model
DEFAULT_MODEL = "mistral"  # or "llama3" if you've pulled that model


def generate_answer(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> str:
    """
    Grounded LLM generation used in RAG.
    Uses both system prompt + user prompt.
    """
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response["message"]["content"]


def generate_open_answer(question: str, model: str = DEFAULT_MODEL) -> str:
    """
    Fallback mode: general-purpose LLM answer.
    This is used ONLY when RAG says:
        "I don't know based on the given data."
    """
    system_prompt = (
        "You are a helpful general-purpose assistant. "
        "Answer the user's question using your general knowledge "
        "in a clear, simple, and helpful way."
    )
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )
    return response["message"]["content"]

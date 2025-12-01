import os
import sys

# Add project root (one level up from /app) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from src.rag_pipeline import answer_question


st.set_page_config(
    page_title="Domain RAG Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Domain RAG Assistant")
st.write(
    "Ask questions across domains like university, personal finance, health & wellness, "
    "tech support, and travel planning."
)

# ---- Sidebar controls ----
st.sidebar.header("Settings")

domain_filter = st.sidebar.selectbox(
    "Filter by domain (optional):",
    options=["(all)", "university", "personal_finance", "health_wellness", "tech_support", "travel_planning"],
    index=0,
)

if domain_filter == "(all)":
    domain_filter = None  # no filter

top_k = st.sidebar.slider(
    "Number of chunks to retrieve (top_k):",
    min_value=3,
    max_value=10,
    value=5,
    step=1,
)

max_context_chars = st.sidebar.slider(
    "Max context length (characters):",
    min_value=1000,
    max_value=6000,
    value=2500,
    step=500,
)

show_sources = st.sidebar.checkbox("Show sources / retrieved chunks", value=True)

# ---- Chat state ----
if "messages" not in st.session_state:
    st.session_state["messages"] = []  # list of {"role": "user"/"assistant", "content": str}

# ---- Display chat history ----
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---- Chat input ----
user_input = st.chat_input("Ask your question here...")

if user_input:
    # Save and display user message
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get answer from RAG pipeline
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = answer_question(
                question=user_input,
                top_k=top_k,
                domain_filter=domain_filter,
                max_context_chars=max_context_chars,
            )

            answer_text = result["answer"]
            st.markdown(answer_text)

            # Show which mode was used (rag_grounded / fallback_open_llm / fallback_no_retrieval)
            mode = result.get("mode", "unknown")
            st.caption(f"Mode: {mode}")

            # Show unique sources
            if show_sources and result["chunks"]:
                with st.expander("🔍 Sources (retrieved chunks)"):
                    seen = set()
                    unique_sources = []

                    for item in result["chunks"]:
                        meta = item["metadata"]
                        key = (meta.get("id"), meta.get("chunk_index"))
                        if key not in seen:
                            seen.add(key)
                            unique_sources.append(item)

                    for i, item in enumerate(unique_sources, start=1):
                        meta = item["metadata"]
                        st.markdown(f"**Source #{i}**")
                        st.markdown(f"- **Domain:** {meta.get('domain')}")
                        st.markdown(f"- **Title:** {meta.get('title')}")
                        st.markdown(f"- **Chunk index:** {meta.get('chunk_index')}")
                        preview = item["text"][:300].replace("\n", " ")
                        st.markdown(f"- **Preview:** {preview} ...")
                        st.markdown("---")

    # Save assistant response to history
    st.session_state["messages"].append({"role": "assistant", "content": answer_text})

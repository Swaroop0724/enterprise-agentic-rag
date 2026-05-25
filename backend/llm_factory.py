import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# ================================
# ALL GROQ MODELS (FREE)
# ================================

GROQ_MODELS = {
    "large":  "llama-3.1-70b-versatile",   # Best quality
    "fast":   "llama-3.1-8b-instant",       # Fastest
    "vision": "llama-3.2-11b-vision-preview", # Vision tasks
    "medium": "llama-3.1-8b-instant",       # Balanced
}


def get_llm(model_type: str = "fast", temperature: float = 0.0) -> ChatGroq:
    """
    Returns Groq LLM. Completely free.
    model_type: large | fast | vision | medium
    """
    model_name = GROQ_MODELS.get(model_type, GROQ_MODELS["fast"])
    return ChatGroq(
        model_name=model_name,
        temperature=temperature,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=4096
    )


def get_vision_llm() -> ChatGroq:
    """Returns Groq vision LLM. Free."""
    return ChatGroq(
        model_name=GROQ_MODELS["vision"],
        temperature=0.0,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )


def get_embeddings():
    """
    Returns free HuggingFace BGE embeddings.
    BGE-large outperforms OpenAI ada-002 on MTEB benchmark.
    Runs locally — no API key needed.
    """
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def get_reranker():
    """
    Returns free cross-encoder reranker.
    Runs locally — no API key needed.
    """
    from sentence_transformers import CrossEncoder
    return CrossEncoder(
        os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

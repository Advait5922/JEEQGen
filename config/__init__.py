"""Configuration package — LLM client, vectorstore mappings, embedding model."""

from config.llm import openai_client, LLM_PROVIDER, LLM_REASONING, LLM_FAST, LLM_VISION, chat
from config.embedding import get_embedding_model, encode_topics_safe, EMBEDDING_DIM
from config.vectorstores import (
    BASE_DB_PATH,
    SUBJECT_FOLDERS,
    CHEMISTRY_SUBFOLDERS,
    VECTORSTORES,
    TOPIC_TO_VECTORSTORE,
)

__all__ = [
    "openai_client", "LLM_PROVIDER", "LLM_REASONING", "LLM_FAST", "LLM_VISION",
    "get_embedding_model", "encode_topics_safe", "EMBEDDING_DIM",
    "BASE_DB_PATH", "SUBJECT_FOLDERS", "CHEMISTRY_SUBFOLDERS",
    "VECTORSTORES", "TOPIC_TO_VECTORSTORE",
]

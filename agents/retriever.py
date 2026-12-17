"""
Retriever agent — RAG retrieval from ChromaDB vectorstores.

retrieve_best_chunks(state) → state
  Queries subject-specific ChromaDB collections for the most relevant
  text chunks given the topics in the workflow state.
"""

import os
import copy
from datetime import datetime

from config.embedding import encode_topics_safe
from config.vectorstores import (
    BASE_DB_PATH,
    SUBJECT_FOLDERS,
    CHEMISTRY_SUBFOLDERS,
    VECTORSTORES,
    TOPIC_TO_VECTORSTORE,
)


def retrieve_best_chunks(state: dict) -> dict:
    new_state = copy.deepcopy(state)
    goal                  = new_state["goal"]
    subject               = new_state["subject"]
    chemistry_subsubject  = new_state.get("chemistry_subsubject", "")
    topics                = new_state["topics"]
    debug_info            = new_state["debug_info"]

    debug_info.append(f"START: retrieve_best_chunks at {datetime.utcnow().isoformat()}Z")

    if os.getenv("JEEQGEN_DISABLE_RAG", "").strip().lower() in {"1", "true", "yes"}:
        debug_info.append("RAG retrieval disabled by JEEQGEN_DISABLE_RAG.")
        new_state["chunks"] = []
        return new_state

    # Resolve folder path and vectorstore list
    if subject == "Chemistry":
        folder_name   = CHEMISTRY_SUBFOLDERS.get(chemistry_subsubject, "")
        folder_path   = os.path.join(BASE_DB_PATH, SUBJECT_FOLDERS[subject], folder_name)
        vectorstores  = VECTORSTORES.get(chemistry_subsubject, [])
        topic_map     = TOPIC_TO_VECTORSTORE.get(chemistry_subsubject, {})
    else:
        folder_path   = os.path.join(BASE_DB_PATH, SUBJECT_FOLDERS[subject])
        vectorstores  = VECTORSTORES.get(subject, [])
        topic_map     = TOPIC_TO_VECTORSTORE.get(subject, {})

    debug_info.append(f"Accessing folder: {folder_path}")
    if not os.path.exists(folder_path):
        debug_info.append(f"Folder {folder_path} does not exist.")
        new_state["chunks"] = []
        return new_state

    # Filter vectorstores by topic keywords
    relevant_vectorstores: set = set()
    for topic in topics:
        topic_lower = topic.lower()
        for key, vstores in topic_map.items():
            if key in topic_lower:
                relevant_vectorstores.update(vstores)
    if not relevant_vectorstores:
        relevant_vectorstores = set(vectorstores)
    debug_info.append(f"Relevant vectorstores: {list(relevant_vectorstores)}")

    # Encode topics
    try:
        topic_embeddings = encode_topics_safe(topics, debug_info)
        debug_info.append(f"Encoded {len(topics)} topics: {topics}")
    except Exception as e:
        debug_info.append(f"Error encoding topics: {str(e)}")
        new_state["chunks"] = []
        return new_state

    # Retrieve chunks from each relevant collection
    import chromadb

    chunks = []
    for vectorstore in relevant_vectorstores:
        if vectorstore not in vectorstores:
            debug_info.append(f"Vectorstore {vectorstore} not in available list — skipping.")
            continue
        collection_path = os.path.join(folder_path, vectorstore)
        debug_info.append(f"Checking: {collection_path}")
        if not os.path.exists(collection_path):
            debug_info.append(f"  → path does not exist.")
            continue
        try:
            client     = chromadb.PersistentClient(path=collection_path)
            collection = client.get_collection(name=vectorstore)
            for i, topic_emb in enumerate(topic_embeddings):
                result = collection.query(
                    query_embeddings=[topic_emb],
                    n_results=3,
                    include=["documents", "metadatas", "distances"],
                )
                if result["documents"] and result["documents"][0]:
                    for doc, meta, dist in zip(
                        result["documents"][0],
                        result["metadatas"][0],
                        result["distances"][0],
                    ):
                        chunks.append({
                            "text":        doc,
                            "metadata":    meta,
                            "distance":    dist,
                            "topic":       topics[i],
                            "vectorstore": vectorstore,
                        })
        except Exception as e:
            debug_info.append(f"Error querying {vectorstore}: {e}")

    chunks = sorted(chunks, key=lambda x: x["distance"])[:10]
    debug_info.append(f"Total chunks retrieved: {len(chunks)}")
    if chunks:
        debug_info.append(f"Sample chunk: {chunks[0]['text'][:100]}...")

    new_state["chunks"] = chunks
    debug_info.append(f"END: retrieve_best_chunks at {datetime.utcnow().isoformat()}Z")
    return new_state


# rag/vector_store.py

import hashlib
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from rag.document_loader import load_knowledge_base
from rag.chunking import split_documents


BASE_DIR = Path(__file__).resolve().parent.parent

CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "software_engineering_knowledge"


def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


def create_vector_store():

    documents = load_knowledge_base()

    chunks = split_documents(documents)

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    # Generate stable IDs to avoid duplicate chunks
    ids = []

    for index, chunk in enumerate(chunks):

        source = chunk.metadata["source"]

        chunk_hash = hashlib.sha256(
            chunk.page_content.encode("utf-8")
        ).hexdigest()[:12]

        chunk_id = f"{source}_{index}_{chunk_hash}"

        ids.append(chunk_id)

    # Add or update chunks in ChromaDB
    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print("\nVECTOR DATABASE CREATED")
    print("Stored chunks:", vector_store._collection.count())
    print("Database location:", CHROMA_DIR)

    return vector_store


if __name__ == "__main__":

    create_vector_store()


# rag/retrieval.py

from rag.vector_store import (
    get_embedding_model,
    CHROMA_DIR,
    COLLECTION_NAME
)

from langchain_chroma import Chroma


def get_retriever():

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    return vector_store


def retrieve_documents(query, k=4, category=None):

    vector_store = get_retriever()

    search_filter = None

    if category:
        search_filter = {
            "category": category
        }

    results = vector_store.similarity_search_with_score(
        query,
        k=k,
        filter=search_filter
    )

    print("\nRETRIEVED DOCUMENTS")
    print("=" * 50)

    retrieved_documents = []

    for index, (document, distance) in enumerate(results):

        print(f"\nResult {index + 1}")
        print("Title:", document.metadata["title"])
        print("Category:", document.metadata["category"])
        print("Source:", document.metadata["source"])
        print("Distance:", round(distance, 4))
        print("Content:", document.page_content[:250])

        retrieved_documents.append(document)

    return retrieved_documents


if __name__ == "__main__":

    question = "What are the main components of Apache Spark?"

    retrieve_documents(question, k=4)

from rag.retrieval import get_retriever


def display_results(results, title):
    print(f"\n{'=' * 70}")
    print(title)
    print("=" * 70)

    if not results:
        print("No results found.")
        return

    for rank, (document, score) in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Source: {document.metadata.get('source', 'Unknown')}")
        print(f"Category: {document.metadata.get('category', 'Unknown')}")
        print(f"Title: {document.metadata.get('title', 'Unknown')}")
        print(f"Distance score: {score:.4f}")
        print(f"Content: {document.page_content[:200]}...")


def main():
    query = "How can data be stored, processed, and analyzed?"

    vector_store = get_retriever()

    # Search across the entire knowledge base
    unfiltered_results = vector_store.similarity_search_with_score(
        query,
        k=4
    )

    # Search only within the Big Data category
    filtered_results = vector_store.similarity_search_with_score(
        query,
        k=4,
        filter={"category": "Big Data"}
    )

    print(f"\nQuery: {query}")

    display_results(
        unfiltered_results,
        "SEARCH WITHOUT METADATA FILTERING"
    )

    display_results(
        filtered_results,
        "SEARCH WITH METADATA FILTERING (Big Data)"
    )


if __name__ == "__main__":
    main()

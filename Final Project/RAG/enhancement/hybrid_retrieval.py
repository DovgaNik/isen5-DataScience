
import re

from rank_bm25 import BM25Okapi

from rag.document_loader import load_knowledge_base
from rag.chunking import split_documents
from rag.retrieval import get_retriever


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def get_document_key(document):
    """Create a key to identify duplicate chunks."""
    return (
        document.metadata.get("source", ""),
        document.metadata.get("start_index", -1),
        document.page_content
    )


def reciprocal_rank_fusion(
    ranked_lists,
    k=4,
    rrf_constant=60
):
    """Combine ranked document lists using Reciprocal Rank Fusion."""

    scores = {}
    documents = {}

    for ranked_documents in ranked_lists:

        for rank, document in enumerate(ranked_documents, start=1):

            key = get_document_key(document)

            scores[key] = scores.get(key, 0) + (
                1 / (rrf_constant + rank)
            )

            documents[key] = document

    sorted_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True
    )

    return [
        documents[key]
        for key in sorted_keys[:k]
    ]


def diversify_results(ranked_documents, k=4, max_per_source=1):
    """Diversify results by limiting the number of chunks per source."""

    diversified_results = []
    source_counts = {}

    for document in ranked_documents:

        source = document.metadata.get("source", "unknown")

        if source_counts.get(source, 0) < max_per_source:
            diversified_results.append(document)

            source_counts[source] = (
                source_counts.get(source, 0) + 1
            )

        if len(diversified_results) == k:
            break

    return diversified_results


def retrieve_hybrid_documents(
    query,
    k=4,
    category=None,
    candidate_k=12
):
    """Retrieve documents using semantic search and BM25."""

    # 1. Load and split the knowledge base
    documents = load_knowledge_base()
    chunks = split_documents(documents)

    # 2. Apply metadata filtering for BM25
    if category:
        chunks = [
            chunk for chunk in chunks
            if chunk.metadata.get("category") == category
        ]

    if not chunks:
        print("No documents found for this category.")
        return []

    # 3. Build the BM25 index
    tokenized_corpus = [
        tokenize(chunk.page_content)
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    # 4. Retrieve documents using BM25
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_ranked_indices = sorted(
        range(len(chunks)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )[:candidate_k]

    bm25_results = [
        chunks[index]
        for index in bm25_ranked_indices
    ]

    # 5. Retrieve documents using ChromaDB
    vector_store = get_retriever()

    search_filter = None

    if category:
        search_filter = {"category": category}

    semantic_results = vector_store.similarity_search(
        query,
        k=candidate_k,
        filter=search_filter
    )

    
    # 6. Merge the two ranked lists using RRF
    fused_results = reciprocal_rank_fusion(
        [semantic_results, bm25_results],
        k=candidate_k
    )

    # 7. Diversify results by source
    hybrid_results = diversify_results(
        fused_results,
        k=k,
        max_per_source=1
    )


    # 8. Display results
    print("\nHYBRID SEARCH RESULTS")
    print("=" * 50)

    for index, document in enumerate(hybrid_results, start=1):
        print(f"\nResult {index}")
        print("Title:", document.metadata.get("title"))
        print("Category:", document.metadata.get("category"))
        print("Source:", document.metadata.get("source"))
        print("Content:", document.page_content[:250])

    return hybrid_results


if __name__ == "__main__":

    question = "What does HDFS stand for?"

    retrieve_hybrid_documents(question, k=4)

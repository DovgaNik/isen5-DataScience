
from rag.retrieval import retrieve_documents
from enhancement.hybrid_retrieval import retrieve_hybrid_documents


# Evaluation dataset
TEST_QUESTIONS = [
    {
        "question": "What are the main components of Apache Spark?",
        "relevant_sources": ["apache_spark.txt"]
    },
    {
        "question": "What does HDFS stand for?",
        "relevant_sources": ["apache_hadoop.txt"]
    },
    {
        "question": "What are the four principles of OOP?",
        "relevant_sources": ["object_oriented_programming.txt"]
    },
    {
        "question": "What is the difference between SQL and NoSQL?",
        "relevant_sources": [
            "sql_relational_databases.txt",
            "nosql_databases.txt"
        ]
    },
    {
        "question": "How does Retrieval-Augmented Generation work?",
        "relevant_sources": ["retrieval_augmented_generation.txt"]
    }
]


def calculate_metrics(results, relevant_sources, k=4):

    # Consider only the first k retrieved chunks
    top_results = results[:k]

    # Keep each source only once, preserving its ranking
    retrieved_sources = []

    for document in top_results:
        source = document.metadata.get("source")

        if source and source not in retrieved_sources:
            retrieved_sources.append(source)

    # Count relevant unique sources
    relevant_count = sum(
        1 for source in retrieved_sources
        if source in relevant_sources
    )

    # Source-level Precision@K
    # The denominator remains k, so duplicate chunks are penalized.
    precision = relevant_count / k

    # Hit Rate@K
    hit_rate = 1 if relevant_count > 0 else 0

    # Reciprocal Rank (based on unique source ranking)
    reciprocal_rank = 0

    for rank, source in enumerate(retrieved_sources, start=1):
        if source in relevant_sources:
            reciprocal_rank = 1 / rank
            break

    return precision, hit_rate, reciprocal_rank, retrieved_sources


def evaluate_method(method_name, retrieval_function, k=4):

    total_precision = 0
    total_hit_rate = 0
    total_mrr = 0

    print("\n" + "=" * 60)
    print(f"EVALUATING: {method_name}")
    print("=" * 60)

    for index, test in enumerate(TEST_QUESTIONS, start=1):

        question = test["question"]
        relevant_sources = test["relevant_sources"]

        print(f"\nQuestion {index}: {question}")

        results = retrieval_function(question, k=k)

        precision, hit_rate, reciprocal_rank, unique_sources = (
            calculate_metrics(results, relevant_sources, k)
        )

        total_precision += precision
        total_hit_rate += hit_rate
        total_mrr += reciprocal_rank

        print("Relevant sources:", relevant_sources)

        print("Retrieved chunks:", [
            document.metadata.get("source")
            for document in results[:k]
        ])

        print("Retrieved unique sources:", unique_sources)

        print(f"Precision@{k}: {precision:.2f}")
        print(f"Hit Rate@{k}: {hit_rate:.2f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.2f}")

    number_of_questions = len(TEST_QUESTIONS)

    return {
        "method": method_name,
        "precision": total_precision / number_of_questions,
        "hit_rate": total_hit_rate / number_of_questions,
        "mrr": total_mrr / number_of_questions
    }


def main():

    k = 4

    semantic_results = evaluate_method(
        "Semantic Search",
        retrieve_documents,
        k
    )

    hybrid_results = evaluate_method(
        "Hybrid Search",
        retrieve_hybrid_documents,
        k
    )

    print("\n\nFINAL COMPARISON")
    print("=" * 60)

    print(
        f"{'Metric':<20}"
        f"{'Semantic':<15}"
        f"{'Hybrid':<15}"
    )

    print("-" * 50)

    for metric, key in [
        (f"Precision@{k}", "precision"),
        (f"Hit Rate@{k}", "hit_rate"),
        ("MRR", "mrr")
    ]:

        print(
            f"{metric:<20}"
            f"{semantic_results[key]:<15.3f}"
            f"{hybrid_results[key]:<15.3f}"
        )


if __name__ == "__main__":
    main()
